// SPDX-License-Identifier: GPL-3.0-only
//! Cross-arch parity tests, adversarial edge-case tests, and paired `--release`
//! microbenchmarks for `cabaret_core::scene` and `cabaret_core::audio`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use cabaret_core::audio::{
    AudioFilter, AudioFilterEntry, AudioMeters, AudioMixer, AudioStrip, Biquad, ChannelLayout,
    ExpanderPreset, MonitorMode, PttPtmState, R128Meter, StripId, SyncDelayLine,
    MAX_SYNC_OFFSET_MS, MIN_SYNC_OFFSET_MS,
};
use cabaret_core::compositor::{
    BlendMode, BoundsMode, Compositor, CompositorLayer, CropRect, FrameBuffer, LinearRgba,
    MixColorSpace, Scaler, Transform2D,
};
use cabaret_core::filters::{
    process_filter_chain, AiMatteInput, FilterChain, FilterContext, FilterEntry, VideoFilter,
};
use cabaret_core::scene::{
    render_studio_frame, LoopMode, PhoneProtocol, RescalePolicy, SceneCollection, SceneError,
    SceneItem, SourceDef, SourceId, SourceKind, Studio, StudioId, StudioLayoutMode, TextOutline,
    TextShadow, UndoCommand, UndoStack, UvcPixelFormat, MAX_GROUP_DIM,
};
use cabaret_core::transitions::{TransitionKind, TransitionSpec, WipeDirection, WipePattern};

// =========================================================================
// Verbatim `origin/master` Baseline Reference Implementations
// =========================================================================

mod baseline {
    use super::*;
    use core::f64::consts::PI as PI64;

    #[inline]
    fn absf(x: f32) -> f32 {
        libm::fabsf(x)
    }
    #[inline]
    fn db_to_linear(db: f32) -> f32 {
        libm::powf(10.0, db * 0.05)
    }
    #[inline]
    fn linear_to_db(lin: f32) -> f32 {
        20.0 * libm::log10f(absf(lin).max(1e-12))
    }

    // ---- Scene Baseline (origin/master) ----

    pub fn validate_acyclic(col: &SceneCollection) -> Result<(), SceneError> {
        for (_sid, src) in &col.sources {
            if let SourceKind::Group { width, height, .. } = &src.kind {
                if *width == 0
                    || *height == 0
                    || *width > MAX_GROUP_DIM
                    || *height > MAX_GROUP_DIM
                {
                    return Err(SceneError::GroupSizeOutOfRange {
                        width: *width,
                        height: *height,
                    });
                }
            }
        }
        let mut visiting = BTreeSet::new();
        let mut visited = BTreeSet::new();
        for studio in &col.studios {
            dfs_studio(col, studio.id, &mut visiting, &mut visited)?;
        }
        Ok(())
    }

    fn dfs_studio(
        col: &SceneCollection,
        studio_id: StudioId,
        visiting: &mut BTreeSet<StudioId>,
        visited: &mut BTreeSet<StudioId>,
    ) -> Result<(), SceneError> {
        if visited.contains(&studio_id) {
            return Ok(());
        }
        visiting.insert(studio_id);
        if let Some(studio) = col.studios.iter().find(|s| s.id == studio_id) {
            dfs_items(col, studio_id, &studio.items, visiting, visited)?;
        }
        visiting.remove(&studio_id);
        visited.insert(studio_id);
        Ok(())
    }

    fn dfs_items(
        col: &SceneCollection,
        owner: StudioId,
        items: &[SceneItem],
        visiting: &mut BTreeSet<StudioId>,
        visited: &mut BTreeSet<StudioId>,
    ) -> Result<(), SceneError> {
        for item in items {
            if let Some(src) = col.sources.get(&item.source_id) {
                match &src.kind {
                    SourceKind::NestedStudio { studio_id: target } => {
                        if visiting.contains(target) {
                            return Err(SceneError::CycleDetected {
                                from: owner,
                                to: *target,
                            });
                        }
                        dfs_studio(col, *target, visiting, visited)?;
                    }
                    SourceKind::Group { items: sub, .. } => {
                        dfs_items(col, owner, sub, visiting, visited)?;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    pub fn add_item_baseline(
        col: &mut SceneCollection,
        studio_id: StudioId,
        source_id: SourceId,
        name: impl Into<String>,
    ) -> Result<cabaret_core::scene::ItemId, SceneError> {
        if !col.sources.contains_key(&source_id) {
            return Err(SceneError::SourceNotFound(source_id));
        }
        let item_id = cabaret_core::scene::ItemId(col.alloc_id());
        let item = SceneItem::new(item_id, source_id, name);
        let studio = col
            .studios
            .iter_mut()
            .find(|s| s.id == studio_id)
            .ok_or(SceneError::StudioNotFound(studio_id))?;
        studio.items.push(item);
        if let Err(err) = validate_acyclic(col) {
            if let Some(st) = col.studios.iter_mut().find(|s| s.id == studio_id) {
                st.items.pop();
            }
            return Err(err);
        }
        Ok(item_id)
    }

    pub fn render_studio_frame(
        collection: &SceneCollection,
        studio_id: StudioId,
        width: u32,
        height: u32,
        raw_sources: &BTreeMap<SourceId, FrameBuffer>,
        filter_contexts: &mut BTreeMap<SourceId, FilterContext>,
        ai_inputs: &BTreeMap<SourceId, Vec<f32>>,
    ) -> Result<FrameBuffer, SceneError> {
        validate_acyclic(collection)?;
        render_studio_recursive(
            collection,
            studio_id,
            width,
            height,
            raw_sources,
            filter_contexts,
            ai_inputs,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_studio_recursive(
        collection: &SceneCollection,
        studio_id: StudioId,
        width: u32,
        height: u32,
        raw_sources: &BTreeMap<SourceId, FrameBuffer>,
        filter_contexts: &mut BTreeMap<SourceId, FilterContext>,
        ai_inputs: &BTreeMap<SourceId, Vec<f32>>,
        depth: usize,
    ) -> Result<FrameBuffer, SceneError> {
        if depth > 32 {
            return Err(SceneError::CycleDetected {
                from: studio_id,
                to: studio_id,
            });
        }
        let studio = collection
            .studios
            .iter()
            .find(|s| s.id == studio_id)
            .ok_or(SceneError::StudioNotFound(studio_id))?;
        render_items_onto_canvas(
            collection,
            &studio.items,
            width,
            height,
            raw_sources,
            filter_contexts,
            ai_inputs,
            depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_items_onto_canvas(
        collection: &SceneCollection,
        items: &[SceneItem],
        width: u32,
        height: u32,
        raw_sources: &BTreeMap<SourceId, FrameBuffer>,
        filter_contexts: &mut BTreeMap<SourceId, FilterContext>,
        ai_inputs: &BTreeMap<SourceId, Vec<f32>>,
        depth: usize,
    ) -> Result<FrameBuffer, SceneError> {
        let mut canvas =
            FrameBuffer::new(width, height).map_err(|_| SceneError::InvalidDimensions {
                width,
                height,
            })?;
        let compositor = Compositor::new([0.0, 0.0, 0.0, 0.0]);
        for item in items {
            if !item.visible || item.opacity <= 0.0 {
                continue;
            }
            let Some(src) = collection.sources.get(&item.source_id) else {
                continue;
            };
            let base_frame = match &src.kind {
                SourceKind::ColorSolid { rgba } => FrameBuffer::filled(width, height, *rgba)
                    .map_err(|_| SceneError::InvalidDimensions { width, height })?,
                SourceKind::NestedStudio { studio_id: child } => render_studio_recursive(
                    collection,
                    *child,
                    width,
                    height,
                    raw_sources,
                    filter_contexts,
                    ai_inputs,
                    depth + 1,
                )?,
                SourceKind::Group {
                    width: gw,
                    height: gh,
                    items: sub_items,
                    ..
                } => render_items_onto_canvas(
                    collection,
                    sub_items,
                    *gw,
                    *gh,
                    raw_sources,
                    filter_contexts,
                    ai_inputs,
                    depth + 1,
                )?,
                _ => match raw_sources.get(&src.id) {
                    Some(fb) => fb.clone(),
                    None => continue,
                },
            };
            let filtered = if src.filters.is_empty() {
                base_frame
            } else {
                let ctx = filter_contexts
                    .entry(src.id)
                    .or_insert_with(FilterContext::new);
                let ai_in = match ai_inputs.get(&src.id) {
                    Some(mask) => AiMatteInput::Success(mask.as_slice()),
                    None => AiMatteInput::Unavailable,
                };
                process_filter_chain(&src.filters, &base_frame, ctx, ai_in, Some(&canvas))
                    .unwrap_or(base_frame)
            };
            compositor.draw_layer(
                &mut canvas,
                &CompositorLayer {
                    frame: &filtered,
                    transform: item.transform,
                    blend_mode: item.blend_mode,
                    opacity: item.opacity,
                    mix_space: item.opacity_space,
                    scaler: item.scaler,
                    visible: item.visible,
                },
            );
        }
        Ok(canvas)
    }

    fn quote_str(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn fmt_f32(v: f32) -> String {
        if v.is_finite() {
            format!("{v:?}")
        } else {
            String::from("0.0")
        }
    }

    fn fmt_rgba(c: LinearRgba) -> String {
        format!(
            "[{}, {}, {}, {}]",
            fmt_f32(c[0]),
            fmt_f32(c[1]),
            fmt_f32(c[2]),
            fmt_f32(c[3])
        )
    }

    fn serialize_str_list(items: &[String]) -> String {
        let mut out = String::from("[");
        for (i, s) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&quote_str(s));
        }
        out.push(']');
        out
    }

    fn serialize_transition(tr: &TransitionSpec) -> String {
        let kind_str = match &tr.kind {
            TransitionKind::Cut => String::from("Cut"),
            TransitionKind::Fade => String::from("Fade"),
            TransitionKind::FadeThroughColor { .. } => String::from("FadeThroughColor"),
            TransitionKind::Swipe { .. } => String::from("Swipe"),
            TransitionKind::Slide { .. } => String::from("Slide"),
            TransitionKind::Cover { .. } => String::from("Cover"),
            TransitionKind::Uncover { .. } => String::from("Uncover"),
            TransitionKind::Wipe29 { pattern, .. } => format!("Wipe:{pattern:?}"),
            TransitionKind::Stinger { .. } => String::from("Stinger"),
        };
        format!("{}|{}|{}", quote_str(&tr.name), kind_str, tr.duration_ms)
    }

    fn serialize_item(item: &SceneItem, out: &mut String) {
        out.push_str(&format!("id = {}\n", item.id.0));
        out.push_str(&format!("source_id = {}\n", item.source_id.0));
        out.push_str(&format!("name = {}\n", quote_str(&item.name)));
        out.push_str(&format!("visible = {}\n", item.visible));
        out.push_str(&format!("locked = {}\n", item.locked));
        out.push_str(&format!(
            "pos = [{}, {}]\n",
            fmt_f32(item.transform.pos[0]),
            fmt_f32(item.transform.pos[1])
        ));
        out.push_str(&format!(
            "scale = [{}, {}]\n",
            fmt_f32(item.transform.scale[0]),
            fmt_f32(item.transform.scale[1])
        ));
        out.push_str(&format!("rot_deg = {}\n", fmt_f32(item.transform.rot_deg)));
        out.push_str(&format!(
            "crop = [{}, {}, {}, {}]\n",
            fmt_f32(item.transform.crop.top),
            fmt_f32(item.transform.crop.right),
            fmt_f32(item.transform.crop.bottom),
            fmt_f32(item.transform.crop.left),
        ));
        out.push_str(&format!("flip_h = {}\n", item.transform.flip_h));
        out.push_str(&format!("flip_v = {}\n", item.transform.flip_v));
        out.push_str(&format!("bounds_mode = {:?}\n", item.transform.bounds_mode));
        out.push_str(&format!(
            "bounds = [{}, {}]\n",
            fmt_f32(item.transform.bounds[0]),
            fmt_f32(item.transform.bounds[1])
        ));
        out.push_str(&format!("blend_mode = {:?}\n", item.blend_mode));
        out.push_str(&format!("opacity = {}\n", fmt_f32(item.opacity)));
        out.push_str(&format!("opacity_space = {:?}\n", item.opacity_space));
        out.push_str(&format!("scaler = {:?}\n", item.scaler));
    }

    pub fn to_text_baseline(col: &SceneCollection, next_id: u64) -> String {
        let mut out = String::new();
        out.push_str("[collection]\n");
        out.push_str(&format!("name = {}\n", quote_str(&col.name)));
        out.push_str(&format!("base_width = {}\n", col.base_width));
        out.push_str(&format!("base_height = {}\n", col.base_height));
        out.push_str(&format!("next_id = {}\n\n", next_id));
        for (sid, src) in &col.sources {
            out.push_str("[[source]]\n");
            out.push_str(&format!("id = {}\n", sid.0));
            out.push_str(&format!("name = {}\n", quote_str(&src.name)));
            out.push_str(&format!("filter_count = {}\n", src.filters.len()));
            match &src.kind {
                SourceKind::Display {
                    display_id,
                    show_cursor,
                } => {
                    out.push_str("kind = \"Display\"\n");
                    out.push_str(&format!("display_id = {display_id}\n"));
                    out.push_str(&format!("show_cursor = {show_cursor}\n"));
                }
                SourceKind::SilkWindow {
                    frame_id,
                    follow_focused,
                    hide_self,
                } => {
                    out.push_str("kind = \"SilkWindow\"\n");
                    out.push_str(&format!("frame_id = {frame_id}\n"));
                    out.push_str(&format!("follow_focused = {follow_focused}\n"));
                    out.push_str(&format!("hide_self = {hide_self}\n"));
                }
                SourceKind::DisplayRegion { x, y, w, h } => {
                    out.push_str("kind = \"DisplayRegion\"\n");
                    out.push_str(&format!("x = {x}\ny = {y}\nw = {w}\nh = {h}\n"));
                }
                SourceKind::UvcCamera {
                    device_id,
                    pixel_fmt,
                    range_auto,
                } => {
                    out.push_str("kind = \"UvcCamera\"\n");
                    out.push_str(&format!("device_id = {}\n", quote_str(device_id)));
                    out.push_str(&format!("pixel_fmt = {:?}\n", pixel_fmt));
                    out.push_str(&format!("range_auto = {range_auto}\n"));
                }
                SourceKind::PhoneStream {
                    protocol,
                    port,
                    passphrase_or_key,
                    hookup_device,
                } => {
                    out.push_str("kind = \"PhoneStream\"\n");
                    out.push_str(&format!("protocol = {:?}\n", protocol));
                    out.push_str(&format!("port = {port}\n"));
                    out.push_str(&format!(
                        "passphrase_or_key = {}\n",
                        quote_str(passphrase_or_key)
                    ));
                    out.push_str(&format!("hookup_device = {}\n", quote_str(hookup_device)));
                }
                SourceKind::MediaFile {
                    path,
                    speed_025_to_4x,
                    pitch_preserve,
                    loop_mode,
                    alpha,
                } => {
                    out.push_str("kind = \"MediaFile\"\n");
                    out.push_str(&format!("path = {}\n", quote_str(path)));
                    out.push_str(&format!("speed_025_to_4x = {}\n", fmt_f32(*speed_025_to_4x)));
                    out.push_str(&format!("pitch_preserve = {pitch_preserve}\n"));
                    out.push_str(&format!("loop_mode = {:?}\n", loop_mode));
                    out.push_str(&format!("alpha = {alpha}\n"));
                }
                SourceKind::Browser {
                    url,
                    width,
                    height,
                    custom_css,
                    shutdown_when_hidden,
                    private_audio,
                } => {
                    out.push_str("kind = \"Browser\"\n");
                    out.push_str(&format!("url = {}\n", quote_str(url)));
                    out.push_str(&format!("width = {width}\nheight = {height}\n"));
                    out.push_str(&format!("custom_css = {}\n", quote_str(custom_css)));
                    out.push_str(&format!("shutdown_when_hidden = {shutdown_when_hidden}\n"));
                    out.push_str(&format!("private_audio = {private_audio}\n"));
                }
                SourceKind::PresentationDeck {
                    path,
                    slide_idx,
                    build_step,
                } => {
                    out.push_str("kind = \"PresentationDeck\"\n");
                    out.push_str(&format!("path = {}\n", quote_str(path)));
                    out.push_str(&format!("slide_idx = {slide_idx}\nbuild_step = {build_step}\n"));
                }
                SourceKind::ImageSlideshow {
                    paths,
                    interval_ms,
                    shuffle,
                } => {
                    out.push_str("kind = \"ImageSlideshow\"\n");
                    out.push_str(&format!("paths = {}\n", serialize_str_list(paths)));
                    out.push_str(&format!("interval_ms = {interval_ms}\nshuffle = {shuffle}\n"));
                }
                SourceKind::RichText {
                    content,
                    font_px,
                    color,
                    outline,
                    shadow,
                    tail_lines,
                } => {
                    out.push_str("kind = \"RichText\"\n");
                    out.push_str(&format!("content = {}\n", quote_str(content)));
                    out.push_str(&format!("font_px = {}\n", fmt_f32(*font_px)));
                    out.push_str(&format!("color = {}\n", fmt_rgba(*color)));
                    if let Some(ol) = outline {
                        out.push_str(&format!(
                            "outline = {}|{}\n",
                            fmt_f32(ol.width_px),
                            fmt_rgba(ol.color)
                        ));
                    }
                    if let Some(sh) = shadow {
                        out.push_str(&format!(
                            "shadow = {}|{}|{}|{}\n",
                            fmt_f32(sh.offset_x),
                            fmt_f32(sh.offset_y),
                            fmt_f32(sh.blur_px),
                            fmt_rgba(sh.color)
                        ));
                    }
                    if let Some(tl) = tail_lines {
                        out.push_str(&format!("tail_lines = {tl}\n"));
                    }
                }
                SourceKind::ColorSolid { rgba } => {
                    out.push_str("kind = \"ColorSolid\"\n");
                    out.push_str(&format!("rgba = {}\n", fmt_rgba(*rgba)));
                }
                SourceKind::NestedStudio { studio_id } => {
                    out.push_str("kind = \"NestedStudio\"\n");
                    out.push_str(&format!("target_studio_id = {}\n", studio_id.0));
                }
                SourceKind::Group {
                    width,
                    height,
                    collapsed,
                    ..
                } => {
                    out.push_str("kind = \"Group\"\n");
                    out.push_str(&format!(
                        "width = {width}\nheight = {height}\ncollapsed = {collapsed}\n"
                    ));
                }
            }
            out.push('\n');
            if let SourceKind::Group { items, .. } = &src.kind {
                for item in items {
                    out.push_str("[[source.group_item]]\n");
                    out.push_str(&format!("group_source_id = {}\n", sid.0));
                    serialize_item(item, &mut out);
                    out.push('\n');
                }
            }
        }
        for studio in &col.studios {
            out.push_str("[[studio]]\n");
            out.push_str(&format!("id = {}\n", studio.id.0));
            out.push_str(&format!("name = {}\n", quote_str(&studio.name)));
            match studio.layout {
                StudioLayoutMode::List => out.push_str("layout = \"List\"\n"),
                StudioLayoutMode::Grid { columns } => {
                    out.push_str(&format!("layout = \"Grid:{columns}\"\n"))
                }
            }
            if let Some(tr) = &studio.override_transition {
                out.push_str(&format!("override_transition = {}\n", serialize_transition(tr)));
            }
            out.push('\n');
            for item in &studio.items {
                out.push_str("[[studio.item]]\n");
                out.push_str(&format!("studio_id = {}\n", studio.id.0));
                serialize_item(item, &mut out);
                out.push('\n');
            }
        }
        out
    }

    pub fn from_text_baseline(text: &str) -> Result<SceneCollection, SceneError> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            None,
            Collection,
            Source,
            GroupItem,
            Studio,
            StudioItem,
        }
        fn parse_kv(line: &str) -> Option<(&str, &str)> {
            let idx = line.find('=')?;
            Some((line[..idx].trim(), line[idx + 1..].trim()))
        }
        fn unquote(s: &str, line: usize) -> Result<String, SceneError> {
            let s = s.trim();
            if !(s.starts_with('"') && s.ends_with('"') && s.len() >= 2) {
                return Err(SceneError::ParseError {
                    line,
                    message: String::from("expected quoted string"),
                });
            }
            let inner = &s[1..s.len() - 1];
            let mut out = String::with_capacity(inner.len());
            let mut chars = inner.chars();
            while let Some(c) = chars.next() {
                if c == '\\' {
                    match chars.next() {
                        Some('\\') => out.push('\\'),
                        Some('"') => out.push('"'),
                        Some('n') => out.push('\n'),
                        Some('r') => out.push('\r'),
                        Some('t') => out.push('\t'),
                        Some(other) => out.push(other),
                        None => {
                            return Err(SceneError::ParseError {
                                line,
                                message: String::from("dangling escape"),
                            })
                        }
                    }
                } else {
                    out.push(c);
                }
            }
            Ok(out)
        }
        fn parse_rgba(s: &str, line: usize) -> Result<LinearRgba, SceneError> {
            let trimmed = s.trim().trim_start_matches('[').trim_end_matches(']');
            let parts: Vec<&str> = trimmed.split(',').collect();
            if parts.len() != 4 {
                return Err(SceneError::ParseError {
                    line,
                    message: format!("rgba: {s}"),
                });
            }
            Ok([
                parts[0].trim().parse().unwrap(),
                parts[1].trim().parse().unwrap(),
                parts[2].trim().parse().unwrap(),
                parts[3].trim().parse().unwrap(),
            ])
        }
        fn parse_pair(s: &str, line: usize) -> Result<[f32; 2], SceneError> {
            let trimmed = s.trim().trim_start_matches('[').trim_end_matches(']');
            let parts: Vec<&str> = trimmed.split(',').collect();
            if parts.len() != 2 {
                return Err(SceneError::ParseError {
                    line,
                    message: format!("pair: {s}"),
                });
            }
            Ok([parts[0].trim().parse().unwrap(), parts[1].trim().parse().unwrap()])
        }
        fn parse_item(map: &BTreeMap<String, String>, line: usize) -> Result<SceneItem, SceneError> {
            let get = |k: &str| map.get(k).map(|s| s.as_str()).unwrap();
            let mut item = SceneItem::new(
                cabaret_core::scene::ItemId(get("id").parse().unwrap()),
                SourceId(get("source_id").parse().unwrap()),
                unquote(get("name"), line)?,
            );
            item.visible = get("visible") == "true";
            item.locked = get("locked") == "true";
            if let Some(p) = map.get("pos") {
                item.transform.pos = parse_pair(p, line)?;
            }
            if let Some(sc) = map.get("scale") {
                item.transform.scale = parse_pair(sc, line)?;
            }
            if let Some(r) = map.get("rot_deg") {
                item.transform.rot_deg = r.parse().unwrap();
            }
            if let Some(c) = map.get("crop") {
                let cr = parse_rgba(c, line)?;
                item.transform.crop = CropRect {
                    top: cr[0],
                    right: cr[1],
                    bottom: cr[2],
                    left: cr[3],
                };
            }
            if let Some(fh) = map.get("flip_h") {
                item.transform.flip_h = fh == "true";
            }
            if let Some(fv) = map.get("flip_v") {
                item.transform.flip_v = fv == "true";
            }
            if let Some(bm) = map.get("bounds_mode") {
                item.transform.bounds_mode = match bm.as_str() {
                    "Stretch" => BoundsMode::Stretch,
                    "Fit" => BoundsMode::Fit,
                    "Fill" => BoundsMode::Fill,
                    "Cover" => BoundsMode::Cover,
                    "ScaleToWidth" => BoundsMode::ScaleToWidth,
                    "ScaleToHeight" => BoundsMode::ScaleToHeight,
                    "MaxOnly" => BoundsMode::MaxOnly,
                    _ => BoundsMode::None,
                };
            }
            if let Some(b) = map.get("bounds") {
                item.transform.bounds = parse_pair(b, line)?;
            }
            if let Some(bm) = map.get("blend_mode") {
                item.blend_mode = match bm.as_str() {
                    "Additive" => BlendMode::Additive,
                    "Subtract" => BlendMode::Subtract,
                    "Screen" => BlendMode::Screen,
                    "Multiply" => BlendMode::Multiply,
                    "Lighten" => BlendMode::Lighten,
                    "Darken" => BlendMode::Darken,
                    "LinearBurn" => BlendMode::LinearBurn,
                    "Overlay" => BlendMode::Overlay,
                    _ => BlendMode::Normal,
                };
            }
            if let Some(op) = map.get("opacity") {
                item.opacity = op.parse().unwrap();
            }
            if let Some(sp) = map.get("opacity_space") {
                item.opacity_space = if sp == "Srgb" {
                    MixColorSpace::Srgb
                } else {
                    MixColorSpace::Linear
                };
            }
            if let Some(sc) = map.get("scaler") {
                item.scaler = match sc.as_str() {
                    "Point" => Scaler::Point,
                    "Bilinear" => Scaler::Bilinear,
                    "Bicubic" => Scaler::Bicubic,
                    "Lanczos3" => Scaler::Lanczos3,
                    "Area" => Scaler::Area,
                    _ => Scaler::Auto,
                };
            }
            Ok(item)
        }

        let mut col = SceneCollection::new("Untitled", 1920, 1080);
        let mut sec = Section::None;
        let mut cur_source: Option<(u64, String, BTreeMap<String, String>)> = None;
        let mut cur_group_item: Option<(u64, BTreeMap<String, String>)> = None;
        let mut cur_studio: Option<Studio> = None;
        let mut cur_item: Option<(u64, BTreeMap<String, String>)> = None;

        let flush = |col: &mut SceneCollection,
                     cs: &mut Option<(u64, String, BTreeMap<String, String>)>,
                     cg: &mut Option<(u64, BTreeMap<String, String>)>,
                     cst: &mut Option<Studio>,
                     ci: &mut Option<(u64, BTreeMap<String, String>)>,
                     line: usize|
         -> Result<(), SceneError> {
            if let Some((id, name, map)) = cs.take() {
                let kind_name = unquote(map.get("kind").unwrap(), line)?;
                let kind = match kind_name.as_str() {
                    "ColorSolid" => SourceKind::ColorSolid {
                        rgba: parse_rgba(map.get("rgba").unwrap(), line)?,
                    },
                    "Display" => SourceKind::Display {
                        display_id: map.get("display_id").unwrap().parse().unwrap(),
                        show_cursor: map.get("show_cursor").unwrap() == "true",
                    },
                    "NestedStudio" => SourceKind::NestedStudio {
                        studio_id: StudioId(map.get("target_studio_id").unwrap().parse().unwrap()),
                    },
                    "Group" => SourceKind::Group {
                        width: map.get("width").unwrap().parse().unwrap(),
                        height: map.get("height").unwrap().parse().unwrap(),
                        collapsed: map.get("collapsed").unwrap() == "true",
                        items: Vec::new(),
                    },
                    _ => SourceKind::ColorSolid { rgba: [0.0; 4] },
                };
                col.sources.insert(
                    SourceId(id),
                    SourceDef {
                        id: SourceId(id),
                        name,
                        kind,
                        filters: FilterChain::new(),
                    },
                );
            }
            if let Some((gsid, map)) = cg.take() {
                let item = parse_item(&map, line)?;
                if let Some(src) = col.sources.get_mut(&SourceId(gsid)) {
                    if let SourceKind::Group { items, .. } = &mut src.kind {
                        items.push(item);
                    }
                }
            }
            if let Some(st) = cst.take() {
                col.studios.push(st);
            }
            if let Some((st_id, map)) = ci.take() {
                let item = parse_item(&map, line)?;
                let st = col
                    .studios
                    .iter_mut()
                    .find(|s| s.id == StudioId(st_id))
                    .ok_or(SceneError::StudioNotFound(StudioId(st_id)))?;
                st.items.push(item);
            }
            Ok(())
        };

        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            match line {
                "[collection]" => {
                    sec = Section::Collection;
                    continue;
                }
                "[[source]]" => {
                    flush(&mut col, &mut cur_source, &mut cur_group_item, &mut cur_studio, &mut cur_item, line_no)?;
                    sec = Section::Source;
                    cur_source = Some((0, String::new(), BTreeMap::new()));
                    continue;
                }
                "[[source.group_item]]" => {
                    flush(&mut col, &mut cur_source, &mut cur_group_item, &mut cur_studio, &mut cur_item, line_no)?;
                    sec = Section::GroupItem;
                    cur_group_item = Some((0, BTreeMap::new()));
                    continue;
                }
                "[[studio]]" => {
                    flush(&mut col, &mut cur_source, &mut cur_group_item, &mut cur_studio, &mut cur_item, line_no)?;
                    sec = Section::Studio;
                    cur_studio = Some(Studio::new(StudioId(0), ""));
                    continue;
                }
                "[[studio.item]]" => {
                    flush(&mut col, &mut cur_source, &mut cur_group_item, &mut cur_studio, &mut cur_item, line_no)?;
                    sec = Section::StudioItem;
                    cur_item = Some((0, BTreeMap::new()));
                    continue;
                }
                _ => {}
            }
            let (k, v) = parse_kv(line).unwrap();
            match sec {
                Section::Collection => match k {
                    "name" => col.name = unquote(v, line_no)?,
                    "base_width" => col.base_width = v.parse().unwrap(),
                    "base_height" => col.base_height = v.parse().unwrap(),
                    _ => {}
                },
                Section::Source => {
                    if let Some((ref mut id, ref mut name, ref mut map)) = cur_source {
                        match k {
                            "id" => *id = v.parse().unwrap(),
                            "name" => *name = unquote(v, line_no)?,
                            _ => {
                                map.insert(String::from(k), String::from(v));
                            }
                        }
                    }
                }
                Section::GroupItem => {
                    if let Some((ref mut gsid, ref mut map)) = cur_group_item {
                        if k == "group_source_id" {
                            *gsid = v.parse().unwrap();
                        } else {
                            map.insert(String::from(k), String::from(v));
                        }
                    }
                }
                Section::Studio => {
                    if let Some(ref mut st) = cur_studio {
                        match k {
                            "id" => st.id = StudioId(v.parse().unwrap()),
                            "name" => st.name = unquote(v, line_no)?,
                            "layout" => {
                                let lv = unquote(v, line_no)?;
                                if let Some(cols) = lv.strip_prefix("Grid:") {
                                    st.layout = StudioLayoutMode::Grid {
                                        columns: cols.parse().unwrap(),
                                    };
                                } else {
                                    st.layout = StudioLayoutMode::List;
                                }
                            }
                            "override_transition" => {
                                let parts: Vec<&str> = v.split('|').collect();
                                let name = unquote(parts[0], line_no)?;
                                let duration_ms: u32 = parts[2].parse().unwrap();
                                let kind = match parts[1] {
                                    "Cut" => TransitionKind::Cut,
                                    "Fade" => TransitionKind::Fade,
                                    "Swipe" => TransitionKind::Swipe {
                                        direction: WipeDirection::Left,
                                        slide_out: false,
                                    },
                                    _ => TransitionKind::Wipe29 {
                                        pattern: WipePattern::Linear,
                                        softness: 0.05,
                                        invert: false,
                                        angle_deg: 0.0,
                                    },
                                };
                                st.override_transition = Some(TransitionSpec {
                                    name,
                                    kind,
                                    duration_ms,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                Section::StudioItem => {
                    if let Some((ref mut st_id, ref mut map)) = cur_item {
                        if k == "studio_id" {
                            *st_id = v.parse().unwrap();
                        } else {
                            map.insert(String::from(k), String::from(v));
                        }
                    }
                }
                Section::None => {}
            }
        }
        let last_line = text.lines().count().max(1);
        flush(&mut col, &mut cur_source, &mut cur_group_item, &mut cur_studio, &mut cur_item, last_line)?;
        validate_acyclic(&col)?;
        Ok(col)
    }

    // ---- Audio Baseline (origin/master) ----

    const TRUE_PEAK_LANCZOS6_4X: [[f32; 12]; 4] = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            -0.0014354679,
            -0.005964536,
            0.01886881,
            -0.040323425,
            0.07839814,
            -0.16737191,
            0.89716655,
            0.29226214,
            -0.11128735,
            0.056319434,
            -0.02822333,
            0.011590847,
        ],
        [
            -0.0037159007,
            -0.0051899734,
            0.021181393,
            -0.047830198,
            0.093747206,
            -0.19063254,
            0.6279871,
            0.6279871,
            -0.19063254,
            0.093747206,
            -0.047830198,
            0.021181393,
        ],
        [
            -0.0036006267,
            -0.0016924222,
            0.011566606,
            -0.028164305,
            0.056201648,
            -0.1110546,
            0.2916509,
            0.8952902,
            -0.16702187,
            0.07823417,
            -0.040239092,
            0.018829346,
        ],
    ];

    #[derive(Clone, Copy, Default)]
    struct BaseBiquad {
        b0: f64,
        b1: f64,
        b2: f64,
        a1: f64,
        a2: f64,
        z1: f64,
        z2: f64,
    }

    impl BaseBiquad {
        const fn bypass() -> Self {
            Self {
                b0: 1.0,
                b1: 0.0,
                b2: 0.0,
                a1: 0.0,
                a2: 0.0,
                z1: 0.0,
                z2: 0.0,
            }
        }
        fn process(&mut self, x: f64) -> f64 {
            let y = self.b0 * x + self.z1;
            self.z1 = self.b1 * x - self.a1 * y + self.z2;
            self.z2 = self.b2 * x - self.a2 * y;
            y
        }
        fn low_shelf(sr: f64, freq_hz: f64, gain_db: f64, slope: f64) -> Self {
            let a = libm::pow(10.0, gain_db / 40.0);
            let w0 = 2.0 * PI64 * freq_hz.clamp(10.0, sr * 0.45) / sr;
            let cos_w0 = libm::cos(w0);
            let sin_w0 = libm::sin(w0);
            let alpha =
                (sin_w0 * 0.5) * libm::sqrt((a + 1.0 / a) * (1.0 / slope.max(0.1) - 1.0) + 2.0);
            let two_sqrt_a_alpha = 2.0 * libm::sqrt(a) * alpha;
            let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
            let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
            let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
            let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
            let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
            let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
            Self {
                b0: b0 / a0,
                b1: b1 / a0,
                b2: b2 / a0,
                a1: a1 / a0,
                a2: a2 / a0,
                z1: 0.0,
                z2: 0.0,
            }
        }
        fn high_shelf(sr: f64, freq_hz: f64, gain_db: f64, slope: f64) -> Self {
            let a = libm::pow(10.0, gain_db / 40.0);
            let w0 = 2.0 * PI64 * freq_hz.clamp(10.0, sr * 0.45) / sr;
            let cos_w0 = libm::cos(w0);
            let sin_w0 = libm::sin(w0);
            let alpha =
                (sin_w0 * 0.5) * libm::sqrt((a + 1.0 / a) * (1.0 / slope.max(0.1) - 1.0) + 2.0);
            let two_sqrt_a_alpha = 2.0 * libm::sqrt(a) * alpha;
            let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
            let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
            let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
            let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
            let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
            let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
            Self {
                b0: b0 / a0,
                b1: b1 / a0,
                b2: b2 / a0,
                a1: a1 / a0,
                a2: a2 / a0,
                z1: 0.0,
                z2: 0.0,
            }
        }
        fn peaking(sr: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
            let a = libm::pow(10.0, gain_db / 40.0);
            let w0 = 2.0 * PI64 * freq_hz.clamp(10.0, sr * 0.45) / sr;
            let cos_w0 = libm::cos(w0);
            let alpha = libm::sin(w0) / (2.0 * q.max(0.05));
            let b0 = 1.0 + alpha * a;
            let b1 = -2.0 * cos_w0;
            let b2 = 1.0 - alpha * a;
            let a0 = 1.0 + alpha / a;
            let a1 = -2.0 * cos_w0;
            let a2 = 1.0 - alpha / a;
            Self {
                b0: b0 / a0,
                b1: b1 / a0,
                b2: b2 / a0,
                a1: a1 / a0,
                a2: a2 / a0,
                z1: 0.0,
                z2: 0.0,
            }
        }
        fn bandpass(sr: f64, freq_hz: f64, q: f64) -> Self {
            let w0 = 2.0 * PI64 * freq_hz.clamp(10.0, sr * 0.45) / sr;
            let cos_w0 = libm::cos(w0);
            let alpha = libm::sin(w0) / (2.0 * q.max(0.05));
            let b0 = alpha;
            let b1 = 0.0;
            let b2 = -alpha;
            let a0 = 1.0 + alpha;
            let a1 = -2.0 * cos_w0;
            let a2 = 1.0 - alpha;
            Self {
                b0: b0 / a0,
                b1: b1 / a0,
                b2: b2 / a0,
                a1: a1 / a0,
                a2: a2 / a0,
                z1: 0.0,
                z2: 0.0,
            }
        }
        fn lowpass(sr: f64, freq_hz: f64, q: f64) -> Self {
            let w0 = 2.0 * PI64 * freq_hz.clamp(10.0, sr * 0.45) / sr;
            let cos_w0 = libm::cos(w0);
            let alpha = libm::sin(w0) / (2.0 * q.max(0.05));
            let b0 = (1.0 - cos_w0) * 0.5;
            let b1 = 1.0 - cos_w0;
            let b2 = b0;
            let a0 = 1.0 + alpha;
            let a1 = -2.0 * cos_w0;
            let a2 = 1.0 - alpha;
            Self {
                b0: b0 / a0,
                b1: b1 / a0,
                b2: b2 / a0,
                a1: a1 / a0,
                a2: a2 / a0,
                z1: 0.0,
                z2: 0.0,
            }
        }
        fn rlb_highpass(sr: f64) -> Self {
            let w0 = 2.0 * PI64 * 38.135_470_876_024_44 / sr;
            let cos_w0 = libm::cos(w0);
            let alpha = libm::sin(w0) / (2.0 * 0.500_327_037_323_877_3);
            let b0 = (1.0 + cos_w0) * 0.5;
            let b1 = -(1.0 + cos_w0);
            let b2 = b0;
            let a0 = 1.0 + alpha;
            let a1 = -2.0 * cos_w0;
            let a2 = 1.0 - alpha;
            Self {
                b0: b0 / a0,
                b1: b1 / a0,
                b2: b2 / a0,
                a1: a1 / a0,
                a2: a2 / a0,
                z1: 0.0,
                z2: 0.0,
            }
        }
    }

    #[derive(Clone)]
    struct BaseDelayLine {
        ring_l: Vec<f32>,
        ring_r: Vec<f32>,
        write_idx: usize,
        delay_samples: usize,
    }
    impl BaseDelayLine {
        fn new(max_delay: usize) -> Self {
            let cap = max_delay.max(1);
            Self {
                ring_l: vec![0.0; cap],
                ring_r: vec![0.0; cap],
                write_idx: 0,
                delay_samples: 0,
            }
        }
        fn set_delay_samples(&mut self, samples: usize) {
            if samples >= self.ring_l.len() {
                self.ring_l.resize(samples + 1, 0.0);
                self.ring_r.resize(samples + 1, 0.0);
            }
            self.delay_samples = samples;
        }
        fn process_with_feedback(&mut self, l: f32, r: f32, feedback: f32) -> [f32; 2] {
            if self.delay_samples == 0 {
                return [l, r];
            }
            let cap = self.ring_l.len();
            let read_idx = (self.write_idx + cap - self.delay_samples) % cap;
            let out = [self.ring_l[read_idx], self.ring_r[read_idx]];
            self.ring_l[self.write_idx] = l + out[0] * feedback;
            self.ring_r[self.write_idx] = r + out[1] * feedback;
            self.write_idx = (self.write_idx + 1) % cap;
            out
        }
    }

    fn energy_to_lufs(energy: f64) -> f32 {
        if energy <= 1e-12 {
            -120.0
        } else {
            (-0.691 + 10.0 * libm::log10(energy)) as f32
        }
    }

    fn lufs_to_energy(lufs: f64) -> f64 {
        libm::pow(10.0, (lufs + 0.691) / 10.0)
    }

    fn tp_eval_baseline(history: &[f32; 12], phase: usize) -> f32 {
        if phase == 0 {
            return history[6];
        }
        let coeffs = &TRUE_PEAK_LANCZOS6_4X[phase];
        let mut sum = 0.0_f32;
        let mut k = 0;
        while k < 12 {
            sum += history[k] * coeffs[k];
            k += 1;
        }
        sum
    }

    #[derive(Clone)]
    pub struct R128MeterBaseline {
        k_shelf_l: BaseBiquad,
        k_shelf_r: BaseBiquad,
        k_rlb_l: BaseBiquad,
        k_rlb_r: BaseBiquad,
        tp_hist_l: [f32; 12],
        tp_hist_r: [f32; 12],
        block_100ms_samples: usize,
        cur_block_samples: usize,
        cur_block_energy: f64,
        sub_blocks_100ms: VecDeque<f64>,
        gated_blocks_400ms: Vec<f64>,
    }

    impl R128MeterBaseline {
        pub fn new(sr_hz: u32) -> Self {
            let sr = sr_hz.max(8000) as f64;
            let k_shelf =
                BaseBiquad::high_shelf(sr, 1681.974_450_955_5, 3.999_843_853_973_3, 0.707_175_236_955);
            let k_rlb = BaseBiquad::rlb_highpass(sr);
            Self {
                k_shelf_l: k_shelf,
                k_shelf_r: k_shelf,
                k_rlb_l: k_rlb,
                k_rlb_r: k_rlb,
                tp_hist_l: [0.0; 12],
                tp_hist_r: [0.0; 12],
                block_100ms_samples: ((sr_hz.max(8000) as usize) / 10).max(1),
                cur_block_samples: 0,
                cur_block_energy: 0.0,
                sub_blocks_100ms: VecDeque::with_capacity(32),
                gated_blocks_400ms: Vec::new(),
            }
        }

        pub fn process_stereo_block(&mut self, stereo: &[[f32; 2]]) -> AudioMeters {
            let mut max_sample = 0.0_f32;
            let mut max_true_peak = 0.0_f32;
            for &[l, r] in stereo {
                max_sample = max_sample.max(absf(l)).max(absf(r));
                self.tp_hist_l.rotate_left(1);
                self.tp_hist_l[11] = l;
                self.tp_hist_r.rotate_left(1);
                self.tp_hist_r[11] = r;
                for phase in 0..4 {
                    let tpl = absf(tp_eval_baseline(&self.tp_hist_l, phase));
                    let tpr = absf(tp_eval_baseline(&self.tp_hist_r, phase));
                    max_true_peak = max_true_peak.max(tpl).max(tpr);
                }
                let kl = self.k_rlb_l.process(self.k_shelf_l.process(l as f64));
                let kr = self.k_rlb_r.process(self.k_shelf_r.process(r as f64));
                self.cur_block_energy += kl * kl + kr * kr;
                self.cur_block_samples += 1;
                if self.cur_block_samples >= self.block_100ms_samples {
                    let mean_e = self.cur_block_energy / self.cur_block_samples as f64;
                    self.sub_blocks_100ms.push_back(mean_e);
                    while self.sub_blocks_100ms.len() > 30 {
                        self.sub_blocks_100ms.pop_front();
                    }
                    if self.sub_blocks_100ms.len() >= 4 {
                        let n = self.sub_blocks_100ms.len();
                        let sum_400: f64 = self.sub_blocks_100ms.iter().skip(n - 4).sum();
                        self.gated_blocks_400ms.push(sum_400 * 0.25);
                        if self.gated_blocks_400ms.len() > 36_000 {
                            self.gated_blocks_400ms.remove(0);
                        }
                    }
                    self.cur_block_samples = 0;
                    self.cur_block_energy = 0.0;
                }
            }
            let momentary_lufs = if self.sub_blocks_100ms.len() >= 4 {
                let n = self.sub_blocks_100ms.len();
                energy_to_lufs(self.sub_blocks_100ms.iter().skip(n - 4).sum::<f64>() * 0.25)
            } else if self.cur_block_samples > 0 {
                energy_to_lufs(self.cur_block_energy / self.cur_block_samples as f64)
            } else {
                -120.0
            };
            let short_term_lufs = if !self.sub_blocks_100ms.is_empty() {
                energy_to_lufs(
                    self.sub_blocks_100ms.iter().sum::<f64>() / self.sub_blocks_100ms.len() as f64,
                )
            } else {
                momentary_lufs
            };
            let integrated_lufs = if self.gated_blocks_400ms.is_empty() {
                momentary_lufs
            } else {
                let abs_thresh = lufs_to_energy(-70.0);
                let mut sum_abs = 0.0;
                let mut cnt_abs = 0usize;
                for &e in &self.gated_blocks_400ms {
                    if e > abs_thresh {
                        sum_abs += e;
                        cnt_abs += 1;
                    }
                }
                if cnt_abs == 0 {
                    -120.0
                } else {
                    let gamma_a = energy_to_lufs(sum_abs / cnt_abs as f64);
                    let rel_thresh = lufs_to_energy((gamma_a - 10.0) as f64);
                    let mut sum_rel = 0.0;
                    let mut cnt_rel = 0usize;
                    for &e in &self.gated_blocks_400ms {
                        if e > abs_thresh && e > rel_thresh {
                            sum_rel += e;
                            cnt_rel += 1;
                        }
                    }
                    if cnt_rel == 0 {
                        gamma_a
                    } else {
                        energy_to_lufs(sum_rel / cnt_rel as f64)
                    }
                }
            };
            AudioMeters {
                sample_peak_db: if max_sample > 1e-6 {
                    linear_to_db(max_sample)
                } else {
                    -120.0
                },
                true_peak_dbtp: if max_true_peak > 1e-6 {
                    linear_to_db(max_true_peak)
                } else {
                    -120.0
                },
                momentary_lufs,
                short_term_lufs,
                integrated_lufs,
            }
        }
    }

    #[derive(Clone)]
    struct BaseFilterRuntime {
        env: f32,
        gate_open: bool,
        hold_samples: usize,
        biquads_l: [BaseBiquad; 4],
        biquads_r: [BaseBiquad; 4],
        delay_line: BaseDelayLine,
    }
    impl Default for BaseFilterRuntime {
        fn default() -> Self {
            Self {
                env: 0.0,
                gate_open: false,
                hold_samples: 0,
                biquads_l: [BaseBiquad::bypass(); 4],
                biquads_r: [BaseBiquad::bypass(); 4],
                delay_line: BaseDelayLine::new(4800),
            }
        }
    }

    #[derive(Clone)]
    pub struct BaseStrip {
        pub id: StripId,
        pub layout: ChannelLayout,
        pub sample_rate_hz: u32,
        pub fader_db: f32,
        pub muted: bool,
        pub solo: bool,
        pub pan: f32,
        pub mono_downmix: bool,
        pub sync_offset_ms: f32,
        pub monitor_mode: MonitorMode,
        pub captures_monitor_device_id: Option<String>,
        pub track_mask: u8,
        pub ptt_ptm: PttPtmState,
        pub filters: Vec<AudioFilterEntry>,
        runtimes: Vec<BaseFilterRuntime>,
        sync_delay: BaseDelayLine,
        meter: R128MeterBaseline,
        last_block_stereo: Vec<[f32; 2]>,
    }

    impl BaseStrip {
        pub fn from_strip(s: &AudioStrip) -> Self {
            let sr = s.sample_rate_hz.max(8000);
            Self {
                id: s.id,
                layout: s.layout,
                sample_rate_hz: sr,
                fader_db: s.fader_db,
                muted: s.muted,
                solo: s.solo,
                pan: s.pan,
                mono_downmix: s.mono_downmix,
                sync_offset_ms: s.sync_offset_ms,
                monitor_mode: s.monitor_mode,
                captures_monitor_device_id: s.captures_monitor_device_id.clone(),
                track_mask: s.track_mask,
                ptt_ptm: s.ptt_ptm,
                filters: s.filters.clone(),
                runtimes: vec![BaseFilterRuntime::default(); s.filters.len()],
                sync_delay: BaseDelayLine::new((sr as usize) * 3),
                meter: R128MeterBaseline::new(sr),
                last_block_stereo: Vec::new(),
            }
        }
    }

    #[derive(Clone)]
    pub struct AudioMixerBaseline {
        pub sample_rate_hz: u32,
        pub monitor_device_id: String,
        pub strips: Vec<BaseStrip>,
        pub lfe_downmix_gain: f32,
    }

    impl AudioMixerBaseline {
        pub fn from_mixer(m: &AudioMixer) -> Self {
            Self {
                sample_rate_hz: m.sample_rate_hz,
                monitor_device_id: m.monitor_device_id.clone(),
                strips: m.strips.iter().map(BaseStrip::from_strip).collect(),
                lfe_downmix_gain: m.lfe_downmix_gain,
            }
        }

        pub fn mix_block(
            &mut self,
            inputs: &BTreeMap<StripId, &[f32]>,
            frame_count: usize,
        ) -> cabaret_core::audio::MixedAudioOutput {
            let sr = self.sample_rate_hz as f32;
            let dt_ms = (frame_count as f32 / sr) * 1000.0;
            let any_solo = self.strips.iter().any(|s| s.solo);
            let max_advance_ms = self
                .strips
                .iter()
                .map(|s| (-s.sync_offset_ms).max(0.0))
                .fold(0.0_f32, f32::max);

            let mut key_buses: BTreeMap<StripId, Vec<[f32; 2]>> = BTreeMap::new();
            for strip in &self.strips {
                if !strip.last_block_stereo.is_empty() {
                    key_buses.insert(strip.id, strip.last_block_stereo.clone());
                }
            }

            let mut tracks: [Vec<[f32; 2]>; 6] =
                core::array::from_fn(|_| vec![[0.0, 0.0]; frame_count]);
            let mut monitor_bus = vec![[0.0_f32, 0.0_f32]; frame_count];
            let mut strip_meters = BTreeMap::new();
            let mut feedback_suppressed_strips = Vec::new();

            for strip in &mut self.strips {
                let ch = strip.layout.channels();
                let raw = inputs.get(&strip.id).copied().unwrap_or(&[]);
                let mut buf = vec![[0.0_f32, 0.0_f32]; frame_count];
                let eff_delay_ms = (max_advance_ms + strip.sync_offset_ms).max(0.0);
                let delay_samples = ((eff_delay_ms * sr / 1000.0) + 0.5) as usize;
                strip.sync_delay.set_delay_samples(delay_samples);

                for (i, slot) in buf.iter_mut().enumerate() {
                    let start = i * ch;
                    let frame_slice = if start + ch <= raw.len() {
                        &raw[start..start + ch]
                    } else {
                        &[]
                    };
                    let mut st = strip.layout.downmix_to_stereo(frame_slice, self.lfe_downmix_gain);
                    if strip.mono_downmix {
                        let m = 0.5 * (st[0] + st[1]);
                        st = [m, m];
                    }
                    *slot = strip.sync_delay.process_with_feedback(st[0], st[1], 0.0);
                }
                while strip.runtimes.len() < strip.filters.len() {
                    strip.runtimes.push(BaseFilterRuntime::default());
                }
                for (f_idx, entry) in strip.filters.iter().enumerate() {
                    if !entry.enabled {
                        continue;
                    }
                    apply_filter_baseline(
                        &entry.filter,
                        &mut buf,
                        &mut strip.runtimes[f_idx],
                        strip.sample_rate_hz as f64,
                        &key_buses,
                    );
                }
                let ptt_open = strip.ptt_ptm.advance(dt_ms);
                let active = !strip.muted && ptt_open && (!any_solo || strip.solo);
                let gain = if active {
                    db_to_linear(strip.fader_db)
                } else {
                    0.0
                };
                let pan_rad = ((strip.pan.clamp(-1.0, 1.0) + 1.0) * 0.25) * core::f32::consts::PI;
                let pan_l = libm::cosf(pan_rad) * core::f32::consts::SQRT_2;
                let pan_r = libm::sinf(pan_rad) * core::f32::consts::SQRT_2;
                for s in &mut buf {
                    s[0] *= gain * pan_l;
                    s[1] *= gain * pan_r;
                }
                strip.last_block_stereo = buf.clone();
                key_buses.insert(strip.id, buf.clone());
                let meters = strip.meter.process_stereo_block(&buf);
                strip_meters.insert(strip.id, meters);

                let is_loopback_hazard = strip.captures_monitor_device_id.as_deref()
                    == Some(self.monitor_device_id.as_str())
                    && !self.monitor_device_id.is_empty();
                let suppressed = is_loopback_hazard && strip.monitor_mode != MonitorMode::MonitorOff;
                if suppressed {
                    feedback_suppressed_strips.push(strip.id);
                }
                let route_to_output = strip.monitor_mode != MonitorMode::MonitorOnly;
                let route_to_monitor = strip.monitor_mode != MonitorMode::MonitorOff && !suppressed;
                if route_to_output {
                    for t in 0..6 {
                        if (strip.track_mask & (1 << t)) != 0 {
                            for (dst, &src) in tracks[t].iter_mut().zip(buf.iter()) {
                                dst[0] += src[0];
                                dst[1] += src[1];
                            }
                        }
                    }
                }
                if route_to_monitor {
                    for (dst, &src) in monitor_bus.iter_mut().zip(buf.iter()) {
                        dst[0] += src[0];
                        dst[1] += src[1];
                    }
                }
            }
            cabaret_core::audio::MixedAudioOutput {
                tracks,
                monitor_bus,
                strip_meters,
                feedback_suppressed_strips,
            }
        }
    }

    fn fft_baseline(re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = re.len();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
        let mut len = 2usize;
        while len <= n {
            let ang = sign * 2.0 * core::f32::consts::PI / len as f32;
            let wlen_r = libm::cosf(ang);
            let wlen_i = libm::sinf(ang);
            let half = len >> 1;
            for start in (0..n).step_by(len) {
                let mut wr = 1.0_f32;
                let mut wi = 0.0_f32;
                for k in 0..half {
                    let i0 = start + k;
                    let i1 = i0 + half;
                    let tr = re[i1] * wr - im[i1] * wi;
                    let ti = re[i1] * wi + im[i1] * wr;
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                    let next_wr = wr * wlen_r - wi * wlen_i;
                    wi = wr * wlen_i + wi * wlen_r;
                    wr = next_wr;
                }
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / n as f32;
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    fn apply_filter_baseline(
        filter: &AudioFilter,
        buf: &mut [[f32; 2]],
        rt: &mut BaseFilterRuntime,
        sr: f64,
        key_buses: &BTreeMap<StripId, Vec<[f32; 2]>>,
    ) {
        match filter {
            AudioFilter::Gain { gain_db } => {
                let g = db_to_linear(*gain_db);
                for s in buf {
                    s[0] *= g;
                    s[1] *= g;
                }
            }
            AudioFilter::PolarityInvert { invert } => {
                if *invert {
                    for s in buf {
                        s[0] = -s[0];
                        s[1] = -s[1];
                    }
                }
            }
            AudioFilter::NoiseGate {
                open_threshold_db,
                close_threshold_db,
                attack_ms,
                hold_ms,
                release_ms,
            } => {
                let atk = libm::exp(-1.0 / ((attack_ms.max(0.1) as f64 / 1000.0) * sr)) as f32;
                let rel = libm::exp(-1.0 / ((release_ms.max(1.0) as f64 / 1000.0) * sr)) as f32;
                let hold_cap = ((hold_ms.max(0.0) as f64 / 1000.0) * sr) as usize;
                let open_th = db_to_linear(*open_threshold_db);
                let close_th = db_to_linear((*close_threshold_db).min(*open_threshold_db));
                for s in buf {
                    let peak = absf(s[0]).max(absf(s[1]));
                    if peak >= open_th {
                        rt.gate_open = true;
                        rt.hold_samples = hold_cap;
                    } else if rt.hold_samples > 0 {
                        rt.hold_samples -= 1;
                    } else if peak < close_th {
                        rt.gate_open = false;
                    }
                    let target = if rt.gate_open { 1.0 } else { 0.0 };
                    let coeff = if target > rt.env { atk } else { rel };
                    rt.env = coeff * rt.env + (1.0 - coeff) * target;
                    s[0] *= rt.env;
                    s[1] *= rt.env;
                }
            }
            AudioFilter::VoiceDenoise { strength, floor_db } => {
                let str_k = strength.clamp(0.0, 1.0);
                let floor_lin = db_to_linear(*floor_db);
                let lp = BaseBiquad::lowpass(sr, 300.0, 0.707);
                for slot in [&mut rt.biquads_l[0], &mut rt.biquads_r[0]] {
                    slot.b0 = lp.b0;
                    slot.b1 = lp.b1;
                    slot.b2 = lp.b2;
                    slot.a1 = lp.a1;
                    slot.a2 = lp.a2;
                }
                for s in buf {
                    let low_l = rt.biquads_l[0].process(s[0] as f64) as f32;
                    let low_r = rt.biquads_r[0].process(s[1] as f64) as f32;
                    let hi_l = s[0] - low_l;
                    let hi_r = s[1] - low_r;
                    let energy = absf(s[0]).max(absf(s[1]));
                    rt.env = 0.995 * rt.env + 0.005 * energy;
                    let snr = (energy / floor_lin.max(1e-5)).max(0.0);
                    let wiener = (snr * snr) / (snr * snr + 1.0 + str_k * 2.0);
                    let gain = 1.0 - str_k * (1.0 - wiener);
                    s[0] = low_l * gain + hi_l * (0.5 + 0.5 * gain);
                    s[1] = low_r * gain + hi_r * (0.5 + 0.5 * gain);
                }
            }
            AudioFilter::SpectralSuppress {
                threshold_db,
                reduction_db,
            } => {
                const N: usize = 64;
                let thresh_mag = db_to_linear(*threshold_db) * (N as f32 * 0.5);
                let floor_gain = db_to_linear(-absf(*reduction_db));
                for chunk in buf.chunks_mut(N) {
                    let len = chunk.len();
                    let mut re_l = [0.0_f32; N];
                    let mut im_l = [0.0_f32; N];
                    let mut re_r = [0.0_f32; N];
                    let mut im_r = [0.0_f32; N];
                    for (i, s) in chunk.iter().enumerate() {
                        re_l[i] = s[0];
                        re_r[i] = s[1];
                    }
                    fft_baseline(&mut re_l, &mut im_l, false);
                    fft_baseline(&mut re_r, &mut im_r, false);
                    for k in 0..N {
                        let mag_l = libm::sqrtf(re_l[k] * re_l[k] + im_l[k] * im_l[k]);
                        let gl = if mag_l < thresh_mag { floor_gain } else { 1.0 };
                        re_l[k] *= gl;
                        im_l[k] *= gl;
                        let mag_r = libm::sqrtf(re_r[k] * re_r[k] + im_r[k] * im_r[k]);
                        let gr = if mag_r < thresh_mag { floor_gain } else { 1.0 };
                        re_r[k] *= gr;
                        im_r[k] *= gr;
                    }
                    fft_baseline(&mut re_l, &mut im_l, true);
                    fft_baseline(&mut re_r, &mut im_r, true);
                    for i in 0..len {
                        chunk[i][0] = re_l[i];
                        chunk[i][1] = re_r[i];
                    }
                }
            }
            AudioFilter::Compressor {
                ratio,
                threshold_db,
                attack_ms,
                release_ms,
                output_gain_db,
                sidechain_source,
            } => {
                let atk = libm::exp(-1.0 / ((attack_ms.max(0.1) as f64 / 1000.0) * sr)) as f32;
                let rel = libm::exp(-1.0 / ((release_ms.max(1.0) as f64 / 1000.0) * sr)) as f32;
                let makeup = db_to_linear(*output_gain_db);
                let r_val = ratio.max(1.0);
                let key_buf = sidechain_source.and_then(|id| key_buses.get(&id));
                for (i, s) in buf.iter_mut().enumerate() {
                    let det = if let Some(kb) = key_buf {
                        let ks = kb.get(i).copied().unwrap_or([0.0, 0.0]);
                        absf(ks[0]).max(absf(ks[1]))
                    } else {
                        absf(s[0]).max(absf(s[1]))
                    };
                    let coeff = if det > rt.env { atk } else { rel };
                    rt.env = coeff * rt.env + (1.0 - coeff) * det;
                    let env_db = linear_to_db(rt.env);
                    let gain_db = if env_db > *threshold_db {
                        (*threshold_db + (env_db - *threshold_db) / r_val) - env_db
                    } else {
                        0.0
                    };
                    let g = db_to_linear(gain_db) * makeup;
                    s[0] *= g;
                    s[1] *= g;
                }
            }
            AudioFilter::Limiter {
                threshold_db,
                release_ms,
            } => {
                let rel = libm::exp(-1.0 / ((release_ms.max(1.0) as f64 / 1000.0) * sr)) as f32;
                let ceil = db_to_linear(*threshold_db);
                for s in buf {
                    let peak = absf(s[0]).max(absf(s[1]));
                    let desired_gain = if peak > ceil && peak > 1e-9 {
                        ceil / peak
                    } else {
                        1.0
                    };
                    if rt.env == 0.0 {
                        rt.env = 1.0;
                    }
                    if desired_gain < rt.env {
                        rt.env = desired_gain;
                    } else {
                        rt.env = rel * rt.env + (1.0 - rel) * desired_gain;
                    }
                    s[0] = (s[0] * rt.env).clamp(-ceil, ceil);
                    s[1] = (s[1] * rt.env).clamp(-ceil, ceil);
                }
            }
            AudioFilter::Expander {
                ratio,
                threshold_db,
                attack_ms,
                release_ms,
                output_gain_db,
                preset,
            } => {
                let atk = libm::exp(-1.0 / ((attack_ms.max(0.1) as f64 / 1000.0) * sr)) as f32;
                let rel = libm::exp(-1.0 / ((release_ms.max(1.0) as f64 / 1000.0) * sr)) as f32;
                let makeup = db_to_linear(*output_gain_db);
                let r_val = match preset {
                    ExpanderPreset::Expander => ratio.max(1.0),
                    ExpanderPreset::Gate => ratio.max(10.0),
                };
                for s in buf {
                    let det = absf(s[0]).max(absf(s[1]));
                    let coeff = if det > rt.env { atk } else { rel };
                    rt.env = coeff * rt.env + (1.0 - coeff) * det;
                    let env_db = linear_to_db(rt.env);
                    let gain_db = if env_db < *threshold_db {
                        (env_db - *threshold_db) * (r_val - 1.0)
                    } else {
                        0.0
                    };
                    let g = db_to_linear(gain_db.max(-96.0)) * makeup;
                    s[0] *= g;
                    s[1] *= g;
                }
            }
            AudioFilter::UpwardCompressor {
                ratio,
                threshold_db,
                max_boost_db,
                attack_ms,
                release_ms,
            } => {
                let atk = libm::exp(-1.0 / ((attack_ms.max(0.1) as f64 / 1000.0) * sr)) as f32;
                let rel = libm::exp(-1.0 / ((release_ms.max(1.0) as f64 / 1000.0) * sr)) as f32;
                let r_val = ratio.max(1.0);
                for s in buf {
                    let det = absf(s[0]).max(absf(s[1]));
                    let coeff = if det > rt.env { atk } else { rel };
                    rt.env = coeff * rt.env + (1.0 - coeff) * det;
                    let env_db = linear_to_db(rt.env);
                    let boost_db = if env_db < *threshold_db && env_db > -80.0 {
                        let delta = *threshold_db - env_db;
                        (delta * (1.0 - 1.0 / r_val)).min(max_boost_db.max(0.0))
                    } else {
                        0.0
                    };
                    let g = db_to_linear(boost_db);
                    s[0] *= g;
                    s[1] *= g;
                }
            }
            AudioFilter::Eq3Band {
                low_db,
                low_hz,
                mid_db,
                mid_hz,
                mid_q,
                high_db,
                high_hz,
            } => {
                let upd = |slot: &mut BaseBiquad, t: BaseBiquad| {
                    slot.b0 = t.b0;
                    slot.b1 = t.b1;
                    slot.b2 = t.b2;
                    slot.a1 = t.a1;
                    slot.a2 = t.a2;
                };
                upd(&mut rt.biquads_l[0], BaseBiquad::low_shelf(sr, *low_hz as f64, *low_db as f64, 1.0));
                upd(&mut rt.biquads_l[1], BaseBiquad::peaking(sr, *mid_hz as f64, *mid_q as f64, *mid_db as f64));
                upd(&mut rt.biquads_l[2], BaseBiquad::high_shelf(sr, *high_hz as f64, *high_db as f64, 1.0));
                upd(&mut rt.biquads_r[0], BaseBiquad::low_shelf(sr, *low_hz as f64, *low_db as f64, 1.0));
                upd(&mut rt.biquads_r[1], BaseBiquad::peaking(sr, *mid_hz as f64, *mid_q as f64, *mid_db as f64));
                upd(&mut rt.biquads_r[2], BaseBiquad::high_shelf(sr, *high_hz as f64, *high_db as f64, 1.0));
                for s in buf {
                    let mut l = s[0] as f64;
                    let mut r = s[1] as f64;
                    for b in 0..3 {
                        l = rt.biquads_l[b].process(l);
                        r = rt.biquads_r[b].process(r);
                    }
                    s[0] = l as f32;
                    s[1] = r as f32;
                }
            }
            AudioFilter::DeEsser {
                freq_hz,
                bandwidth_q,
                threshold_db,
                ratio,
            } => {
                let bp = BaseBiquad::bandpass(sr, *freq_hz as f64, *bandwidth_q as f64);
                for slot in [&mut rt.biquads_l[0], &mut rt.biquads_r[0]] {
                    slot.b0 = bp.b0;
                    slot.b1 = bp.b1;
                    slot.b2 = bp.b2;
                    slot.a1 = bp.a1;
                    slot.a2 = bp.a2;
                }
                let r_val = ratio.max(1.0);
                for s in buf {
                    let sib_l = rt.biquads_l[0].process(s[0] as f64) as f32;
                    let sib_r = rt.biquads_r[0].process(s[1] as f64) as f32;
                    let det = absf(sib_l).max(absf(sib_r));
                    rt.env = 0.9 * rt.env + 0.1 * det;
                    let env_db = linear_to_db(rt.env);
                    let gr_db = if env_db > *threshold_db {
                        (*threshold_db + (env_db - *threshold_db) / r_val) - env_db
                    } else {
                        0.0
                    };
                    let g = db_to_linear(gr_db);
                    s[0] = (s[0] - sib_l) + sib_l * g;
                    s[1] = (s[1] - sib_r) + sib_r * g;
                }
            }
            AudioFilter::AudioDelay {
                delay_ms,
                feedback,
                wet_mix,
            } => {
                let delay_samples = ((delay_ms.clamp(1.0, 2000.0) as f64 / 1000.0) * sr) as usize;
                rt.delay_line.set_delay_samples(delay_samples);
                let fb = feedback.clamp(0.0, 0.95);
                let wet = wet_mix.clamp(0.0, 1.0);
                for s in buf {
                    let dry_l = s[0];
                    let dry_r = s[1];
                    let delayed = rt.delay_line.process_with_feedback(dry_l, dry_r, fb);
                    s[0] = dry_l * (1.0 - wet) + delayed[0] * wet;
                    s[1] = dry_r * (1.0 - wet) + delayed[1] * wet;
                }
            }
        }
    }
}

// =========================================================================
// Helpers
// =========================================================================

fn make_rich_frame(w: u32, h: u32, seed: u32) -> FrameBuffer {
    let mut fb = FrameBuffer::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            let r = (0.1 + 0.8 * fx + 0.08 * libm::sinf((x + seed) as f32 * 0.31)).clamp(0.0, 1.0);
            let g = (0.15 + 0.7 * fy + 0.08 * libm::cosf((y + seed) as f32 * 0.27)).clamp(0.0, 1.0);
            let b = ((x.wrapping_mul(37) ^ y.wrapping_mul(53) ^ seed) & 255) as f32 / 255.0;
            let a = 0.4 + 0.6 * ((x + y + seed) % 5) as f32 / 4.0;
            fb.set_pixel(x, y, [r, g, b, a]);
        }
    }
    fb
}

fn build_rich_mixer(sr: u32) -> AudioMixer {
    let mut mixer = AudioMixer::new(sr, "StudioMonitors");
    mixer.lfe_downmix_gain = 0.25;

    // Strip 1: Voice (Mono, negative sync offset, full vocal chain)
    let mut voice = AudioStrip::new(StripId(1), "Voice", ChannelLayout::Mono, sr);
    voice.set_sync_offset_ms(-5.0);
    voice.fader_db = -1.5;
    voice.pan = -0.15;
    voice.track_mask = 0b00_0011;
    voice.monitor_mode = MonitorMode::MonitorAndOutput;
    for (idx, f) in [
        AudioFilter::Gain { gain_db: 2.0 },
        AudioFilter::NoiseGate {
            open_threshold_db: -42.0,
            close_threshold_db: -48.0,
            attack_ms: 1.5,
            hold_ms: 15.0,
            release_ms: 45.0,
        },
        AudioFilter::VoiceDenoise {
            strength: 0.45,
            floor_db: -50.0,
        },
        AudioFilter::Eq3Band {
            low_db: -3.0,
            low_hz: 110.0,
            mid_db: 2.5,
            mid_hz: 2400.0,
            mid_q: 1.2,
            high_db: 1.5,
            high_hz: 8500.0,
        },
        AudioFilter::DeEsser {
            freq_hz: 6800.0,
            bandwidth_q: 2.4,
            threshold_db: -20.0,
            ratio: 3.5,
        },
        AudioFilter::UpwardCompressor {
            ratio: 2.2,
            threshold_db: -28.0,
            max_boost_db: 6.0,
            attack_ms: 3.0,
            release_ms: 60.0,
        },
        AudioFilter::Limiter {
            threshold_db: -1.0,
            release_ms: 40.0,
        },
    ]
    .into_iter()
    .enumerate()
    {
        voice
            .add_filter(AudioFilterEntry {
                id: idx as u64,
                name: format!("VF{idx}"),
                enabled: true,
                filter: f,
            })
            .unwrap();
    }

    // Strip 2: Surround 5.1 Music (forward sidechain from Voice + SpectralSuppress + Expander)
    let mut music = AudioStrip::new(StripId(2), "Music51", ChannelLayout::Surround5_1, sr);
    music.fader_db = -3.0;
    music.track_mask = 0b00_0101;
    music.monitor_mode = MonitorMode::MonitorAndOutput;
    music.captures_monitor_device_id = Some(String::from("StudioMonitors")); // loopback suppressed!
    for (idx, f) in [
        AudioFilter::Compressor {
            ratio: 6.0,
            threshold_db: -22.0,
            attack_ms: 2.0,
            release_ms: 55.0,
            output_gain_db: 1.0,
            sidechain_source: Some(StripId(1)),
        },
        AudioFilter::SpectralSuppress {
            threshold_db: -38.0,
            reduction_db: 14.0,
        },
        AudioFilter::Expander {
            ratio: 2.0,
            threshold_db: -36.0,
            attack_ms: 2.0,
            release_ms: 50.0,
            output_gain_db: 0.5,
            preset: ExpanderPreset::Expander,
        },
    ]
    .into_iter()
    .enumerate()
    {
        music
            .add_filter(AudioFilterEntry {
                id: 100 + idx as u64,
                name: format!("MF{idx}"),
                enabled: true,
                filter: f,
            })
            .unwrap();
    }

    // Strip 3: Surround 7.1 FX (PolarityInvert + AudioDelay + Gate Expander + backward sidechain from Strip 4)
    let mut fx = AudioStrip::new(StripId(3), "Game71", ChannelLayout::Surround7_1, sr);
    fx.set_sync_offset_ms(3.0);
    fx.mono_downmix = true;
    fx.pan = 0.25;
    fx.track_mask = 0b00_1001;
    fx.monitor_mode = MonitorMode::MonitorOnly;
    for (idx, f) in [
        AudioFilter::PolarityInvert { invert: true },
        AudioFilter::AudioDelay {
            delay_ms: 4.0,
            feedback: 0.35,
            wet_mix: 0.4,
        },
        AudioFilter::Expander {
            ratio: 1.5,
            threshold_db: -42.0,
            attack_ms: 1.0,
            release_ms: 35.0,
            output_gain_db: 0.0,
            preset: ExpanderPreset::Gate,
        },
        AudioFilter::Compressor {
            ratio: 4.0,
            threshold_db: -18.0,
            attack_ms: 2.5,
            release_ms: 40.0,
            output_gain_db: 0.0,
            sidechain_source: Some(StripId(4)), // later strip -> uses previous block!
        },
    ]
    .into_iter()
    .enumerate()
    {
        fx.add_filter(AudioFilterEntry {
            id: 200 + idx as u64,
            name: format!("FF{idx}"),
            enabled: true,
            filter: f,
        })
        .unwrap();
    }

    // Strip 4: Stereo Alerts (self-keyed Compressor + Eq3Band)
    let mut alerts = AudioStrip::new(StripId(4), "Alerts", ChannelLayout::Stereo, sr);
    alerts.track_mask = 0b01_0001;
    alerts
        .add_filter(AudioFilterEntry {
            id: 300,
            name: String::from("SelfComp"),
            enabled: true,
            filter: AudioFilter::Compressor {
                ratio: 3.0,
                threshold_db: -14.0,
                attack_ms: 1.0,
                release_ms: 30.0,
                output_gain_db: 1.5,
                sidechain_source: None,
            },
        })
        .unwrap();
    alerts
        .add_filter(AudioFilterEntry {
            id: 301,
            name: String::from("Eq"),
            enabled: true,
            filter: AudioFilter::Eq3Band {
                low_db: 1.5,
                low_hz: 120.0,
                mid_db: -1.5,
                mid_hz: 1200.0,
                mid_q: 0.9,
                high_db: 2.0,
                high_hz: 6000.0,
            },
        })
        .unwrap();

    mixer.add_strip(voice);
    mixer.add_strip(music);
    mixer.add_strip(fx);
    mixer.add_strip(alerts);
    mixer
}

fn synth_audio_inputs(frames: usize, block_idx: usize, sr: u32) -> BTreeMap<StripId, Vec<f32>> {
    let base = block_idx * frames;
    let sr_f = sr as f32;
    let two_pi = 2.0 * core::f32::consts::PI;

    let mut s1 = vec![0.0_f32; frames];
    let mut s2 = vec![0.0_f32; frames * 6];
    let mut s3 = vec![0.0_f32; frames * 8];
    let mut s4 = vec![0.0_f32; frames * 2];

    for i in 0..frames {
        let n = (base + i) as f32;
        let t = n / sr_f;
        let voice_env = if (block_idx % 3) == 2 { 0.01 } else { 0.65 };
        s1[i] = voice_env
            * (0.6 * libm::sinf(two_pi * 220.0 * t)
                + 0.3 * libm::sinf(two_pi * 6800.0 * t)
                + 0.1 * libm::cosf(two_pi * 1100.0 * t));

        let m_l = 0.4 * libm::sinf(two_pi * 440.0 * t) + 0.05 * libm::cosf(n * 0.7);
        let m_r = 0.35 * libm::cosf(two_pi * 554.37 * t) + 0.04 * libm::sinf(n * 0.9);
        let m_c = 0.25 * libm::sinf(two_pi * 330.0 * t);
        let m_lfe = 0.3 * libm::sinf(two_pi * 65.0 * t);
        let m_ls = 0.15 * libm::sinf(two_pi * 880.0 * t);
        let m_rs = 0.15 * libm::cosf(two_pi * 990.0 * t);
        s2[i * 6..i * 6 + 6].copy_from_slice(&[m_l, m_r, m_c, m_lfe, m_ls, m_rs]);

        let fx_v = 0.3 * libm::sinf(two_pi * 780.0 * t);
        s3[i * 8..i * 8 + 8].copy_from_slice(&[
            fx_v,
            -fx_v * 0.8,
            fx_v * 0.5,
            0.1 * fx_v,
            0.2 * fx_v,
            -0.2 * fx_v,
            0.15 * fx_v,
            0.1 * fx_v,
        ]);

        let al_env = if (block_idx % 2) == 0 { 0.7 } else { 0.1 };
        s4[i * 2] = al_env * libm::sinf(two_pi * 1000.0 * t);
        s4[i * 2 + 1] = al_env * libm::cosf(two_pi * 1400.0 * t);
    }

    let mut map = BTreeMap::new();
    map.insert(StripId(1), s1);
    map.insert(StripId(2), s2);
    map.insert(StripId(3), s3);
    map.insert(StripId(4), s4);
    map
}

// =========================================================================
// 1. Cross-Arch Parity Tests
// =========================================================================

#[test]
fn parity_scene_render_nested_groups_solids_and_raw_sources() {
    let mut col = SceneCollection::new("ParityShow", 48, 36);
    let bg_solid = col
        .add_source("Bg", SourceKind::ColorSolid { rgba: [0.15, 0.25, 0.35, 1.0] })
        .unwrap();
    let overlay_solid = col
        .add_source("Tint", SourceKind::ColorSolid { rgba: [0.85, 0.2, 0.1, 0.55] })
        .unwrap();
    let rot_solid = col
        .add_source("RotBar", SourceKind::ColorSolid { rgba: [0.1, 0.9, 0.4, 0.8] })
        .unwrap();
    let cam_raw_src = col
        .add_source(
            "CamUnfiltered",
            SourceKind::UvcCamera {
                device_id: String::from("uvc://0"),
                pixel_fmt: UvcPixelFormat::Rgba8,
                range_auto: true,
            },
        )
        .unwrap();
    let cam_disabled_flt = col
        .add_source("CamDisabledFlt", SourceKind::Display { display_id: 1, show_cursor: false })
        .unwrap();
    col.source_mut(cam_disabled_flt)
        .unwrap()
        .filters
        .add(FilterEntry {
            id: 1,
            name: String::from("OffSharpen"),
            enabled: false,
            filter: VideoFilter::Sharpen { amount: 0.7 },
        })
        .unwrap();
    let cam_filtered = col
        .add_source("CamFiltered", SourceKind::Display { display_id: 2, show_cursor: true })
        .unwrap();
    col.source_mut(cam_filtered)
        .unwrap()
        .filters
        .add(FilterEntry {
            id: 2,
            name: String::from("Key"),
            enabled: true,
            filter: VideoFilter::ChromaKey {
                key_color_rgb: [0.0, 0.9, 0.0],
                auto_backdrop_pick: false,
                similarity: 0.15,
                smoothness: 0.05,
                spill_suppression: 0.6,
            },
        })
        .unwrap();

    // Sub-studio with opaque solid + raw camera
    let st_sub = col.add_studio("SubStudio");
    col.add_item(st_sub, bg_solid, "SubBg").unwrap();
    let cam_item = col.add_item(st_sub, cam_raw_src, "SubCam").unwrap();
    if let Some(it) = col.studio_mut(st_sub).unwrap().items.iter_mut().find(|i| i.id == cam_item) {
        it.transform.pos = [4.0, 3.0];
        it.transform.scale = [0.6, 0.6];
        it.opacity = 0.85;
    }

    let nested_src = col
        .add_source("NestedSub", SourceKind::NestedStudio { studio_id: st_sub })
        .unwrap();

    // Group with solid + disabled-filter display
    let grp = col
        .add_source(
            "PipGroup",
            SourceKind::Group {
                width: 24,
                height: 18,
                collapsed: false,
                items: Vec::new(),
            },
        )
        .unwrap();
    col.add_item_to_group(grp, overlay_solid, "GrpSolid").unwrap();
    col.add_item_to_group(grp, cam_disabled_flt, "GrpCam").unwrap();

    let st_main = col.add_studio("Main");
    col.add_item(st_main, nested_src, "NestedBg").unwrap();

    let tint_id = col.add_item(st_main, overlay_solid, "SrgbTint").unwrap();
    if let Some(it) = col.studio_mut(st_main).unwrap().items.iter_mut().find(|i| i.id == tint_id) {
        it.transform.pos = [6.0, 4.0];
        it.transform.scale = [0.5, 0.5];
        it.transform.crop = CropRect {
            top: 2.0,
            right: 4.0,
            bottom: 2.0,
            left: 4.0,
        };
        it.blend_mode = BlendMode::Screen;
        it.opacity = 0.72;
        it.opacity_space = MixColorSpace::Srgb;
    }

    let rot_id = col.add_item(st_main, rot_solid, "RotatedSolid").unwrap();
    if let Some(it) = col.studio_mut(st_main).unwrap().items.iter_mut().find(|i| i.id == rot_id) {
        it.transform.pos = [24.0, 18.0];
        it.transform.rot_deg = 27.5;
        it.transform.scale = [0.35, 0.25];
        it.transform.bounds_mode = BoundsMode::Cover;
        it.transform.bounds = [20.0, 12.0];
        it.blend_mode = BlendMode::Overlay;
        it.opacity = 0.8;
    }

    let grp_item = col.add_item(st_main, grp, "GroupLayer").unwrap();
    if let Some(it) = col.studio_mut(st_main).unwrap().items.iter_mut().find(|i| i.id == grp_item) {
        it.transform.pos = [20.0, 14.0];
        it.opacity = 0.9;
    }

    col.add_item(st_main, cam_filtered, "KeyedLayer").unwrap();

    let mut raw_sources = BTreeMap::new();
    raw_sources.insert(cam_raw_src, make_rich_frame(32, 24, 7));
    raw_sources.insert(cam_disabled_flt, make_rich_frame(24, 18, 19));
    raw_sources.insert(cam_filtered, make_rich_frame(48, 36, 41));

    let mut ctx_opt = BTreeMap::new();
    let mut ctx_ref = BTreeMap::new();
    let ai = BTreeMap::new();

    let fb_opt = render_studio_frame(&col, st_main, 48, 36, &raw_sources, &mut ctx_opt, &ai).unwrap();
    let fb_ref =
        baseline::render_studio_frame(&col, st_main, 48, 36, &raw_sources, &mut ctx_ref, &ai)
            .unwrap();

    assert_eq!(fb_opt.width, fb_ref.width);
    assert_eq!(fb_opt.height, fb_ref.height);
    let mut max_err = 0.0_f32;
    for (a, b) in fb_opt.pixels.iter().zip(fb_ref.pixels.iter()) {
        for c in 0..4 {
            max_err = max_err.max((a[c] - b[c]).abs());
        }
    }
    assert!(
        max_err <= 1e-5,
        "render_studio_frame parity drift: max_err={max_err}"
    );
}

#[test]
fn parity_scene_text_serialization_byte_exact() {
    let mut col = SceneCollection::new("Main \"Show\"\nLive", 1920, 1080);
    let s1 = col
        .add_source("Disp", SourceKind::Display { display_id: 2, show_cursor: true })
        .unwrap();
    let s2 = col
        .add_source(
            "Win",
            SourceKind::SilkWindow {
                frame_id: 99,
                follow_focused: false,
                hide_self: true,
            },
        )
        .unwrap();
    let s3 = col
        .add_source("Reg", SourceKind::DisplayRegion { x: -10, y: 20, w: 800, h: 600 })
        .unwrap();
    let s4 = col
        .add_source(
            "Cam",
            SourceKind::UvcCamera {
                device_id: String::from("cam\\0"),
                pixel_fmt: UvcPixelFormat::Mjpeg,
                range_auto: false,
            },
        )
        .unwrap();
    let s5 = col
        .add_source(
            "Phone",
            SourceKind::PhoneStream {
                protocol: PhoneProtocol::WebRtc,
                port: 8443,
                passphrase_or_key: String::from("k\"e\ty"),
                hookup_device: String::from("iPhone"),
            },
        )
        .unwrap();
    let s6 = col
        .add_source(
            "Clip",
            SourceKind::MediaFile {
                path: String::from("/v/a.mp4"),
                speed_025_to_4x: 1.5,
                pitch_preserve: true,
                loop_mode: LoopMode::PingPong,
                alpha: false,
            },
        )
        .unwrap();
    let s7 = col
        .add_source(
            "Web",
            SourceKind::Browser {
                url: String::from("https://local/hud"),
                width: 1280,
                height: 720,
                custom_css: String::from("body{\ncolor:#fff;\n}"),
                shutdown_when_hidden: true,
                private_audio: false,
            },
        )
        .unwrap();
    let s8 = col
        .add_source(
            "Deck",
            SourceKind::PresentationDeck {
                path: String::from("/d.deck"),
                slide_idx: 4,
                build_step: 1,
            },
        )
        .unwrap();
    let s9 = col
        .add_source(
            "Slides",
            SourceKind::ImageSlideshow {
                paths: vec![String::from("1,a.png"), String::from("2\"b.png")],
                interval_ms: 3000,
                shuffle: true,
            },
        )
        .unwrap();
    let s10 = col
        .add_source(
            "Text",
            SourceKind::RichText {
                content: String::from("Hello\t\"World\""),
                font_px: 42.5,
                color: [1.0, 0.8, 0.2, 1.0],
                outline: Some(TextOutline {
                    width_px: 1.5,
                    color: [0.0, 0.0, 0.0, 1.0],
                }),
                shadow: Some(TextShadow {
                    offset_x: 2.0,
                    offset_y: 3.0,
                    blur_px: 4.0,
                    color: [0.0, 0.0, 0.0, 0.5],
                }),
                tail_lines: Some(3),
            },
        )
        .unwrap();
    let s11 = col
        .add_source("Solid", SourceKind::ColorSolid { rgba: [0.25, 0.5, 0.75, 1.0] })
        .unwrap();

    let st_sub = col.add_studio("Sub");
    col.add_item(st_sub, s11, "SubSolid").unwrap();
    let s12 = col
        .add_source("Nest", SourceKind::NestedStudio { studio_id: st_sub })
        .unwrap();
    let s13 = col
        .add_source(
            "Grp",
            SourceKind::Group {
                width: 1920,
                height: 1080,
                collapsed: true,
                items: Vec::new(),
            },
        )
        .unwrap();
    col.add_item_to_group(s13, s10, "InGrp").unwrap();

    let st_main = col.add_studio("Main");
    col.studio_mut(st_main).unwrap().layout = StudioLayoutMode::Grid { columns: 4 };
    col.studio_mut(st_main).unwrap().override_transition = Some(TransitionSpec::fade(300));
    for (idx, sid) in [s1, s2, s3, s4, s5, s6, s7, s8, s9, s12, s13].iter().enumerate() {
        let iid = col.add_item(st_main, *sid, format!("L{idx}")).unwrap();
        if idx == 0 {
            let it = col
                .studio_mut(st_main)
                .unwrap()
                .items
                .iter_mut()
                .find(|i| i.id == iid)
                .unwrap();
            it.transform.pos = [12.5, 34.25];
            it.transform.bounds_mode = BoundsMode::Fit;
            it.transform.bounds = [640.0, 360.0];
            it.blend_mode = BlendMode::Multiply;
            it.opacity_space = MixColorSpace::Srgb;
            it.scaler = Scaler::Lanczos3;
        }
    }

    let opt_text = col.to_text();
    // Extract next_id from opt_text so baseline serializes identical header.
    let next_id: u64 = opt_text
        .lines()
        .find_map(|l| l.strip_prefix("next_id = "))
        .unwrap()
        .parse()
        .unwrap();
    let ref_text = baseline::to_text_baseline(&col, next_id);
    assert_eq!(opt_text, ref_text, "to_text must be strictly byte-for-byte identical");

    let parsed = SceneCollection::from_text(&opt_text).unwrap();
    assert_eq!(parsed, col, "from_text roundtrip must match original SceneCollection");
}

#[test]
fn parity_audio_mixer_all_12_dsp_and_sidechain_surround() {
    let sr = 48_000_u32;
    let mut opt = build_rich_mixer(sr);
    let mut base = baseline::AudioMixerBaseline::from_mixer(&opt);

    let frames = 512_usize;
    let blocks = 8_usize;

    let mut max_track_err = 0.0_f32;
    let mut max_mon_err = 0.0_f32;
    let mut max_meter_err = 0.0_f32;

    for b in 0..blocks {
        let owned = synth_audio_inputs(frames, b, sr);
        let inputs: BTreeMap<StripId, &[f32]> =
            owned.iter().map(|(&id, v)| (id, v.as_slice())).collect();

        let out_opt = opt.mix_block(&inputs, frames).unwrap();
        let out_ref = base.mix_block(&inputs, frames);

        assert_eq!(
            out_opt.feedback_suppressed_strips,
            out_ref.feedback_suppressed_strips
        );

        for t in 0..6 {
            assert_eq!(out_opt.tracks[t].len(), out_ref.tracks[t].len());
            for (a, b_s) in out_opt.tracks[t].iter().zip(out_ref.tracks[t].iter()) {
                max_track_err = max_track_err
                    .max((a[0] - b_s[0]).abs())
                    .max((a[1] - b_s[1]).abs());
            }
        }
        for (a, b_s) in out_opt.monitor_bus.iter().zip(out_ref.monitor_bus.iter()) {
            max_mon_err = max_mon_err
                .max((a[0] - b_s[0]).abs())
                .max((a[1] - b_s[1]).abs());
        }
        for (&sid, mo) in &out_opt.strip_meters {
            let mr = out_ref.strip_meters[&sid];
            max_meter_err = max_meter_err
                .max((mo.sample_peak_db - mr.sample_peak_db).abs())
                .max((mo.true_peak_dbtp - mr.true_peak_dbtp).abs())
                .max((mo.momentary_lufs - mr.momentary_lufs).abs())
                .max((mo.short_term_lufs - mr.short_term_lufs).abs())
                .max((mo.integrated_lufs - mr.integrated_lufs).abs());
        }
    }

    assert!(
        max_track_err <= 5e-5,
        "AudioMixer track parity drift: {max_track_err}"
    );
    assert!(
        max_mon_err <= 5e-5,
        "AudioMixer monitor parity drift: {max_mon_err}"
    );
    assert!(
        max_meter_err <= 1e-3,
        "AudioMixer meter parity drift: {max_meter_err}"
    );
}

#[test]
fn parity_r128_meter_long_stream_and_intersample() {
    let sr = 48_000_u32;
    let mut opt = R128Meter::new(sr);
    let mut base = baseline::R128MeterBaseline::new(sr);

    // 1.5 seconds in 256-sample blocks (~281 blocks -> exercises 100ms sub-blocks,
    // 400ms gated integrated blocks, cached integrated LUFS, and Hölder quiet-window skips).
    let block_len = 256_usize;
    let num_blocks = if cfg!(debug_assertions) { 120 } else { 280 };
    let mut max_err = 0.0_f32;

    for b in 0..num_blocks {
        let mut stereo = Vec::with_capacity(block_len);
        for i in 0..block_len {
            let idx = b * block_len + i;
            let v = match b % 6 {
                // Loud 12 kHz intersample-peaking tone
                0 => {
                    let ph = core::f32::consts::FRAC_PI_4
                        + (idx as f32) * core::f32::consts::FRAC_PI_2;
                    0.9 * libm::sinf(ph)
                }
                // Quiet valley (exercises Hölder quiet-window skip!)
                1 | 2 => 0.002 * libm::sinf(idx as f32 * 0.13),
                // Silence
                3 => 0.0,
                // Moderate speech-like multi-sine
                _ => {
                    let t = idx as f32 / sr as f32;
                    0.25 * libm::sinf(2.0 * core::f32::consts::PI * 1000.0 * t)
                        + 0.1 * libm::cosf(2.0 * core::f32::consts::PI * 350.0 * t)
                }
            };
            stereo.push([v, v * 0.85]);
        }
        let mo = opt.process_stereo_block(&stereo);
        let mr = base.process_stereo_block(&stereo);
        max_err = max_err
            .max((mo.sample_peak_db - mr.sample_peak_db).abs())
            .max((mo.true_peak_dbtp - mr.true_peak_dbtp).abs())
            .max((mo.momentary_lufs - mr.momentary_lufs).abs())
            .max((mo.short_term_lufs - mr.short_term_lufs).abs())
            .max((mo.integrated_lufs - mr.integrated_lufs).abs());
    }

    assert!(max_err <= 1e-4, "R128Meter parity drift: max_err={max_err}");
}

// =========================================================================
// 2. Adversarial & Edge-Case Tests
// =========================================================================

#[test]
fn adversarial_scene_deep_nested_studios_cycles_and_16k_groups() {
    // (a) 128-deep acyclic nested studio chain -> validates cleanly, closing cycle rejected!
    let mut col = SceneCollection::new("DeepChain", 1920, 1080);
    let depth = 128_usize;
    let studios: Vec<StudioId> = (0..depth)
        .map(|i| col.add_studio(format!("S{i}")))
        .collect();
    let nested_refs: Vec<SourceId> = studios
        .iter()
        .enumerate()
        .map(|(i, &sid)| {
            col.add_source(format!("Ref{i}"), SourceKind::NestedStudio { studio_id: sid })
                .unwrap()
        })
        .collect();
    for i in 0..depth - 1 {
        col.add_item(studios[i], nested_refs[i + 1], format!("Edge{i}"))
            .unwrap();
    }
    col.validate_acyclic().unwrap();

    // Closing S127 -> S0 MUST be rejected and rolled back cleanly.
    let err = col.add_item(studios[depth - 1], nested_refs[0], "CloseLoop").unwrap_err();
    assert!(matches!(err, SceneError::CycleDetected { .. }));
    assert!(col.studio(studios[depth - 1]).unwrap().items.is_empty());

    // Rendering >32-deep chain fails cleanly with CycleDetected (no stack overflow).
    let raw = BTreeMap::new();
    let mut ctxs = BTreeMap::new();
    let ai = BTreeMap::new();
    let render_err =
        render_studio_frame(&col, studios[0], 8, 8, &raw, &mut ctxs, &ai).unwrap_err();
    assert!(matches!(render_err, SceneError::CycleDetected { .. }));

    // (b) Direct and indirect Group-to-Group cycles (unattached AND attached) MUST be rejected!
    let mut gcol = SceneCollection::new("GroupCycles", 64, 64);
    let g1 = gcol
        .add_source(
            "G1",
            SourceKind::Group {
                width: MAX_GROUP_DIM,
                height: MAX_GROUP_DIM,
                collapsed: false,
                items: Vec::new(),
            },
        )
        .unwrap();
    let g2 = gcol
        .add_source(
            "G2",
            SourceKind::Group {
                width: 1,
                height: 1,
                collapsed: true,
                items: Vec::new(),
            },
        )
        .unwrap();
    // Direct self-cycle G1 -> G1
    assert!(matches!(
        gcol.add_item_to_group(g1, g1, "SelfGroup"),
        Err(SceneError::CycleDetected { .. })
    ));
    // Indirect cycle G1 -> G2 -> G1 (even with NO studios!)
    gcol.add_item_to_group(g1, g2, "G1->G2").unwrap();
    assert!(matches!(
        gcol.add_item_to_group(g2, g1, "G2->G1"),
        Err(SceneError::CycleDetected { .. })
    ));

    // (c) Diamond Group DAG of depth 24 (2^24 = 16.7M paths!) validates in O(V + E) time.
    let mut dcol = SceneCollection::new("DiamondDag", 64, 64);
    let leaf = dcol
        .add_source("Leaf", SourceKind::ColorSolid { rgba: [1.0; 4] })
        .unwrap();
    let mut prev = leaf;
    for lvl in 0..24 {
        let g = dcol
            .add_source(
                format!("G{lvl}"),
                SourceKind::Group {
                    width: 16,
                    height: 16,
                    collapsed: false,
                    items: Vec::new(),
                },
            )
            .unwrap();
        dcol.add_item_to_group(g, prev, "L").unwrap();
        dcol.add_item_to_group(g, prev, "R").unwrap();
        prev = g;
    }
    let st = dcol.add_studio("Root");
    dcol.add_item(st, prev, "DiamondRoot").unwrap();
    dcol.validate_acyclic().unwrap();

    // (d) Group >32 depth renders with clean error instead of stack overflow.
    let mut deep_gcol = SceneCollection::new("DeepGroup", 8, 8);
    let mut cur = deep_gcol
        .add_source("Solid", SourceKind::ColorSolid { rgba: [1.0, 0.0, 0.0, 1.0] })
        .unwrap();
    for lvl in 0..40 {
        let g = deep_gcol
            .add_source(
                format!("DG{lvl}"),
                SourceKind::Group {
                    width: 8,
                    height: 8,
                    collapsed: false,
                    items: Vec::new(),
                },
            )
            .unwrap();
        deep_gcol.add_item_to_group(g, cur, "Child").unwrap();
        cur = g;
    }
    let st_dg = deep_gcol.add_studio("Main");
    deep_gcol.add_item(st_dg, cur, "DeepGrp").unwrap();
    assert!(matches!(
        render_studio_frame(&deep_gcol, st_dg, 8, 8, &raw, &mut ctxs, &ai),
        Err(SceneError::CycleDetected { .. })
    ));

    // (e) paste_duplicate into invalid studio MUST NOT leak a cloned SourceDef!
    let src_before = dcol.sources.len();
    let clip = dcol.copy_reference(st, dcol.studio(st).unwrap().items[0].id).unwrap();
    assert_eq!(
        dcol.paste_duplicate(StudioId(999_999), &clip).unwrap_err(),
        SceneError::StudioNotFound(StudioId(999_999))
    );
    assert_eq!(dcol.sources.len(), src_before, "failed paste_duplicate leaked SourceDef");

    // (f) NaN MediaFile speed sanitized to 1.0; NaN opacity skipped cleanly; 16k group bounds.
    let media_nan = dcol
        .add_source(
            "NanSpeed",
            SourceKind::MediaFile {
                path: String::from("/x.mp4"),
                speed_025_to_4x: f32::NAN,
                pitch_preserve: false,
                loop_mode: LoopMode::Once,
                alpha: false,
            },
        )
        .unwrap();
    assert!(matches!(
        dcol.source(media_nan).unwrap().kind,
        SourceKind::MediaFile { speed_025_to_4x, .. } if (speed_025_to_4x - 1.0).abs() < 1e-6
    ));
    let st_nan = dcol.add_studio("NanOpacity");
    let iid = dcol.add_item(st_nan, leaf, "NanLayer").unwrap();
    dcol.studio_mut(st_nan).unwrap().items[0].opacity = f32::NAN;
    let _ = iid;
    let fb_nan = render_studio_frame(&dcol, st_nan, 8, 8, &raw, &mut ctxs, &ai).unwrap();
    assert_eq!(fb_nan.get_pixel(0, 0).unwrap(), [0.0, 0.0, 0.0, 0.0]);

    // (g) UndoStack bounded VecDeque eviction + RescaleCanvas multi-item undo/redo.
    let mut ucol = SceneCollection::new("UndoMany", 1920, 1080);
    let ust = ucol.add_studio("Main");
    let usrc = ucol
        .add_source("Solid", SourceKind::ColorSolid { rgba: [1.0; 4] })
        .unwrap();
    let mut old_trs = Vec::new();
    for i in 0..40 {
        let id = ucol.add_item(ust, usrc, format!("I{i}")).unwrap();
        let tr = Transform2D {
            pos: [i as f32 * 10.0, i as f32 * 5.0],
            ..Transform2D::default()
        };
        ucol.studio_mut(ust).unwrap().items[i].transform = tr;
        old_trs.push((ust, id, tr));
    }
    let mut stack = UndoStack::new(4);
    for step in 0..10 {
        stack
            .execute(
                &mut ucol,
                UndoCommand::RenameStudio {
                    studio_id: ust,
                    old_name: format!("N{step}"),
                    new_name: format!("N{}", step + 1),
                },
            )
            .unwrap();
    }
    stack
        .execute(
            &mut ucol,
            UndoCommand::RescaleCanvas {
                old_w: 1920,
                old_h: 1080,
                new_w: 3840,
                new_h: 2160,
                policy: RescalePolicy::Stretch,
                old_transforms: old_trs.clone(),
            },
        )
        .unwrap();
    assert!((ucol.studio(ust).unwrap().items[39].transform.pos[0] - 780.0).abs() < 1e-4);
    assert!(stack.undo(&mut ucol).unwrap().is_some());
    assert!((ucol.studio(ust).unwrap().items[39].transform.pos[0] - 390.0).abs() < 1e-4);
    // Only 3 more undos remain (max_depth == 4)
    let mut remaining = 0;
    while stack.undo(&mut ucol).unwrap().is_some() {
        remaining += 1;
    }
    assert_eq!(remaining, 3);
}

#[test]
fn adversarial_audio_zero_nan_inf_denormal_and_extreme_params() {
    // (a) Extreme / degenerate Biquad constructors MUST NOT panic or emit NaN!
    for &sr in &[0.0_f64, -48_000.0, 1.0, 10.0, 20.0, f64::NAN, f64::INFINITY] {
        for bq in [
            Biquad::low_shelf(sr, 100.0, 1000.0, 0.0),
            Biquad::high_shelf(sr, f64::NAN, -1000.0, f64::NAN),
            Biquad::peaking(sr, 50_000.0, 0.0, f64::INFINITY),
            Biquad::bandpass(sr, -100.0, f64::NAN),
            Biquad::lowpass(sr, 20_000.0, -2.0),
        ] {
            let mut bq = bq;
            assert!(bq.b0.is_finite() && bq.a1.is_finite() && bq.a2.is_finite());
            let y1 = bq.process(f64::NAN);
            let y2 = bq.process(f64::INFINITY);
            let y3 = bq.process(0.5);
            assert!(y1.is_finite() && y2.is_finite() && y3.is_finite());
        }
    }

    // (b) SyncDelayLine NaN/Inf/denormal handling
    let mut dl = SyncDelayLine::new(4);
    dl.set_delay_samples(2);
    for &(l, r) in &[
        (f32::NAN, f32::INFINITY),
        (f32::NEG_INFINITY, f32::from_bits(1)),
        (0.5, -0.5),
        (0.25, -0.25),
    ] {
        let out = dl.process_with_feedback(l, r, f32::NAN);
        assert!(out[0].is_finite() && out[1].is_finite());
    }

    // (c) PttPtmState NaN / negative dt safety
    let mut ptt = PttPtmState {
        ptt_enabled: true,
        ptt_delay_ms: 50,
        ptt_pressed: true,
        ptt_hold_remaining_ms: f32::NAN,
        ..PttPtmState::default()
    };
    assert!(ptt.advance(f32::NAN));
    ptt.ptt_pressed = false;
    assert!(ptt.advance(-100.0));
    assert!(ptt.ptt_hold_remaining_ms.is_finite());

    // (d) Full AudioMixer with zero-length frames, missing/truncated inputs, NaN/Inf/denormal
    // samples, and extreme/NaN filter & strip parameters (including Limiter NaN threshold!).
    let mut mixer = build_rich_mixer(48_000);
    mixer.sample_rate_hz = 0; // direct field mutation test!
    mixer.lfe_downmix_gain = f32::NAN;

    // Add a 5th strip with extreme/NaN parameters across filters
    let mut extreme = AudioStrip::new(StripId(5), "Extreme", ChannelLayout::Surround7_1, 48_000);
    extreme.fader_db = 1e6;
    extreme.pan = f32::NAN;
    extreme.sync_offset_ms = 1e9; // must be safely clamped to MAX_SYNC_OFFSET_MS (no OOM!)
    for (idx, f) in [
        AudioFilter::Gain { gain_db: f32::NAN },
        AudioFilter::Limiter {
            threshold_db: f32::NAN,
            release_ms: f32::NAN,
        },
        AudioFilter::Compressor {
            ratio: f32::NAN,
            threshold_db: f32::NAN,
            attack_ms: -5.0,
            release_ms: f32::INFINITY,
            output_gain_db: 5000.0,
            sidechain_source: Some(StripId(1)),
        },
        AudioFilter::Expander {
            ratio: 1e6,
            threshold_db: -500.0,
            attack_ms: 0.0,
            release_ms: 0.0,
            output_gain_db: f32::NEG_INFINITY,
            preset: ExpanderPreset::Gate,
        },
        AudioFilter::UpwardCompressor {
            ratio: f32::INFINITY,
            threshold_db: 500.0,
            max_boost_db: f32::NAN,
            attack_ms: f32::NAN,
            release_ms: f32::NAN,
        },
        AudioFilter::Eq3Band {
            low_db: f32::NAN,
            low_hz: -10.0,
            mid_db: 500.0,
            mid_hz: f32::INFINITY,
            mid_q: 0.0,
            high_db: -500.0,
            high_hz: f32::NAN,
        },
        AudioFilter::DeEsser {
            freq_hz: f32::NAN,
            bandwidth_q: -1.0,
            threshold_db: f32::NAN,
            ratio: f32::NAN,
        },
        AudioFilter::AudioDelay {
            delay_ms: f32::NAN,
            feedback: 99.0,
            wet_mix: f32::NAN,
        },
        AudioFilter::SpectralSuppress {
            threshold_db: f32::NAN,
            reduction_db: f32::INFINITY,
        },
    ]
    .into_iter()
    .enumerate()
    {
        extreme
            .add_filter(AudioFilterEntry {
                id: 500 + idx as u64,
                name: format!("E{idx}"),
                enabled: true,
                filter: f,
            })
            .unwrap();
    }
    mixer.add_strip(extreme);

    // 1. Zero-length block & empty input map
    let empty_map: BTreeMap<StripId, &[f32]> = BTreeMap::new();
    let z = mixer.mix_block(&empty_map, 0).unwrap();
    assert!(z.monitor_bus.is_empty());
    assert!(z.tracks.iter().all(|t| t.is_empty()));

    // 2. Poisoned block: NaN, +Inf, -Inf, subnormals, truncated slices
    let poison_mono = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(1), 0.5];
    let poison_51 = vec![f32::NAN; 128 * 6];
    let mut poison_71 = vec![f32::from_bits(1); 128 * 8];
    poison_71[0] = f32::INFINITY;
    poison_71[1] = f32::NAN;
    let mut pmap: BTreeMap<StripId, &[f32]> = BTreeMap::new();
    pmap.insert(StripId(1), &poison_mono);
    pmap.insert(StripId(2), &poison_51);
    pmap.insert(StripId(3), &poison_71);
    pmap.insert(StripId(5), &poison_71);

    let out_poison = mixer.mix_block(&pmap, 128).unwrap();
    for track in &out_poison.tracks {
        for &[l, r] in track {
            assert!(l.is_finite() && r.is_finite(), "non-finite track output: [{l}, {r}]");
        }
    }
    for &[l, r] in &out_poison.monitor_bus {
        assert!(l.is_finite() && r.is_finite(), "non-finite monitor output");
    }
    for m in out_poison.strip_meters.values() {
        assert!(
            m.sample_peak_db.is_finite()
                && m.true_peak_dbtp.is_finite()
                && m.momentary_lufs.is_finite()
                && m.short_term_lufs.is_finite()
                && m.integrated_lufs.is_finite()
        );
    }

    // 3. Recovery check: clean block after poisoned block produces clean finite audio!
    mixer.sample_rate_hz = 48_000;
    mixer.lfe_downmix_gain = 0.0;
    let clean = synth_audio_inputs(256, 0, 48_000);
    let cmap: BTreeMap<StripId, &[f32]> =
        clean.iter().map(|(&id, v)| (id, v.as_slice())).collect();
    let out_clean = mixer.mix_block(&cmap, 256).unwrap();
    for track in &out_clean.tracks {
        for &[l, r] in track {
            assert!(l.is_finite() && r.is_finite());
        }
    }
    // Check sync offset clamping directly
    let mut s_clamp = AudioStrip::new(StripId(9), "C", ChannelLayout::Stereo, 48_000);
    s_clamp.set_sync_offset_ms(f32::NAN);
    assert_eq!(s_clamp.sync_offset_ms, 0.0);
    s_clamp.set_sync_offset_ms(-99999.0);
    assert_eq!(s_clamp.sync_offset_ms, MIN_SYNC_OFFSET_MS);
    s_clamp.set_sync_offset_ms(99999.0);
    assert_eq!(s_clamp.sync_offset_ms, MAX_SYNC_OFFSET_MS);
}

#[test]
fn adversarial_multi_bus_sidechain_ducking() {
    let sr = 48_000_u32;
    let mut mixer = AudioMixer::new(sr, "Out");

    // Strip 1: Voice key bus -> Track 1
    let mut voice = AudioStrip::new(StripId(1), "Voice", ChannelLayout::Stereo, sr);
    voice.track_mask = 0b00_0001;

    // Strip 2: Music ducked by Voice -> Track 2
    let mut music = AudioStrip::new(StripId(2), "Music", ChannelLayout::Stereo, sr);
    music.track_mask = 0b00_0010;
    music
        .add_filter(AudioFilterEntry {
            id: 1,
            name: String::from("DuckM"),
            enabled: true,
            filter: AudioFilter::Compressor {
                ratio: 10.0,
                threshold_db: -24.0,
                attack_ms: 1.0,
                release_ms: 40.0,
                output_gain_db: 0.0,
                sidechain_source: Some(StripId(1)),
            },
        })
        .unwrap();

    // Strip 3: Ambience also ducked by Voice -> Track 3
    let mut amb = AudioStrip::new(StripId(3), "Ambience", ChannelLayout::Surround5_1, sr);
    amb.track_mask = 0b00_0100;
    amb.add_filter(AudioFilterEntry {
        id: 2,
        name: String::from("DuckA"),
        enabled: true,
        filter: AudioFilter::Compressor {
            ratio: 8.0,
            threshold_db: -24.0,
            attack_ms: 1.0,
            release_ms: 40.0,
            output_gain_db: 0.0,
            sidechain_source: Some(StripId(1)),
        },
    })
    .unwrap();

    mixer.add_strip(voice);
    mixer.add_strip(music);
    mixer.add_strip(amb);

    let loud = vec![0.8_f32; 512 * 2];
    let steady_st = vec![0.5_f32; 512 * 2];
    let mut steady_51 = vec![0.0_f32; 512 * 6];
    for i in 0..512 {
        steady_51[i * 6] = 0.5;
        steady_51[i * 6 + 1] = 0.5;
    }

    let mut inputs = BTreeMap::new();
    inputs.insert(StripId(1), loud.as_slice());
    inputs.insert(StripId(2), steady_st.as_slice());
    inputs.insert(StripId(3), steady_51.as_slice());

    let out = mixer.mix_block(&inputs, 512).unwrap();
    assert!(out.tracks[1][500][0].abs() < 0.25, "music should duck");
    assert!(out.tracks[2][500][0].abs() < 0.25, "5.1 ambience should duck");
}

#[test]
fn parity_dynamic_delay_increase_and_solid_hdr_alpha_edge_cases() {
    // 1. Dynamic `sync_offset_ms` increase (5ms -> 10ms at 48 kHz) matches baseline bit-for-bit
    //    and produces zero mid-stream silence holes!
    let sr = 48_000_u32;
    let mut opt = AudioMixer::new(sr, "Out");
    let mut s = AudioStrip::new(StripId(1), "SyncTest", ChannelLayout::Stereo, sr);
    s.set_sync_offset_ms(5.0);
    opt.add_strip(s);
    let mut base = baseline::AudioMixerBaseline::from_mixer(&opt);

    let ones_300 = vec![1.0_f32; 300 * 2];
    let mut inp = BTreeMap::new();
    inp.insert(StripId(1), ones_300.as_slice());
    let out1_o = opt.mix_block(&inp, 300).unwrap();
    let out1_b = base.mix_block(&inp, 300);
    assert_eq!(out1_o.tracks[0], out1_b.tracks[0]);

    // Increase sync_offset_ms mid-stream to 10ms (480 samples).
    opt.strip_mut(StripId(1)).unwrap().set_sync_offset_ms(10.0);
    base.strips[0].sync_offset_ms = 10.0;
    let ones_600 = vec![1.0_f32; 600 * 2];
    let mut inp2 = BTreeMap::new();
    inp2.insert(StripId(1), ones_600.as_slice());
    let out2_o = opt.mix_block(&inp2, 600).unwrap();
    let out2_b = base.mix_block(&inp2, 600);
    assert_eq!(
        out2_o.tracks[0], out2_b.tracks[0],
        "dynamic sync_offset_ms increase must match baseline exactly"
    );
    // Verify strictly monotonic leading silence -> continuous 1.0 (no mid-stream silence hole).
    let mut seen_one = false;
    for (i, &[l, _]) in out2_o.tracks[0].iter().enumerate() {
        if l > 0.5 {
            seen_one = true;
        } else if seen_one {
            panic!("mid-stream silence hole detected at sample {i}");
        }
    }
    assert!(seen_one);

    // 2. Dynamic `AudioDelay::delay_ms` increase (5ms -> 10ms -> 150ms) parity + no mid-stream hole.
    let mut d_opt = AudioMixer::new(sr, "Out");
    let mut ds = AudioStrip::new(StripId(1), "DelayTest", ChannelLayout::Stereo, sr);
    ds.add_filter(AudioFilterEntry {
        id: 1,
        name: String::from("Delay"),
        enabled: true,
        filter: AudioFilter::AudioDelay {
            delay_ms: 5.0,
            feedback: 0.0,
            wet_mix: 1.0,
        },
    })
    .unwrap();
    d_opt.add_strip(ds);
    let mut d_base = baseline::AudioMixerBaseline::from_mixer(&d_opt);

    let o1 = d_opt.mix_block(&inp, 300).unwrap();
    let b1 = d_base.mix_block(&inp, 300);
    assert_eq!(o1.tracks[0], b1.tracks[0]);

    // Increase 5ms -> 10ms (within 4800-sample initial AudioDelay window -> exact parity!)
    d_opt.strip_mut(StripId(1)).unwrap().filters[0].filter = AudioFilter::AudioDelay {
        delay_ms: 10.0,
        feedback: 0.0,
        wet_mix: 1.0,
    };
    d_base.strips[0].filters[0].filter = AudioFilter::AudioDelay {
        delay_ms: 10.0,
        feedback: 0.0,
        wet_mix: 1.0,
    };
    let o2 = d_opt.mix_block(&inp2, 600).unwrap();
    let b2 = d_base.mix_block(&inp2, 600);
    assert_eq!(
        o2.tracks[0], b2.tracks[0],
        "dynamic AudioDelay 5ms->10ms must match baseline exactly"
    );

    // Direct SyncDelayLine dynamic growth beyond initial capacity (wrap-around active):
    let mut dl = SyncDelayLine::new(241);
    dl.set_delay_samples(240);
    for _ in 0..300 {
        let _ = dl.process_sample(1.0, 1.0);
    }
    dl.set_delay_samples(480);
    let mut saw_signal = false;
    for i in 0..700 {
        let [l, _] = dl.process_sample(1.0, 1.0);
        if l > 0.5 {
            saw_signal = true;
        } else if saw_signal {
            panic!("SyncDelayLine dynamic growth produced mid-stream silence hole at sample {i}");
        }
    }
    assert!(saw_signal);

    // 3. `ColorSolid` super-alpha (`rgba[3] = 2.0`, `opacity = 0.5`) under Point vs Bilinear
    //    AND HDR background (`10000.0`) with `opacity = 1.0 - 5e-7` exact parity!
    let mut col = SceneCollection::new("SolidEdgeParity", 8, 8);
    let hdr_bg = col
        .add_source("HdrBg", SourceKind::ColorSolid { rgba: [10_000.0, 0.0, 0.0, 1.0] })
        .unwrap();
    let near_opaque = col
        .add_source("NearOpaque", SourceKind::ColorSolid { rgba: [0.0, 1.0, 0.0, 1.0] })
        .unwrap();
    let super_alpha = col
        .add_source("SuperAlpha", SourceKind::ColorSolid { rgba: [0.2, 0.4, 0.8, 2.0] })
        .unwrap();

    // Case A: HDR background + opacity = 1.0 - 5e-7 (must NOT drop 0.005 linear red energy!)
    let st_hdr = col.add_studio("HdrCase");
    col.add_item(st_hdr, hdr_bg, "Bg").unwrap();
    let no_id = col.add_item(st_hdr, near_opaque, "Top").unwrap();
    col.studio_mut(st_hdr)
        .unwrap()
        .items
        .iter_mut()
        .find(|i| i.id == no_id)
        .unwrap()
        .opacity = 1.0 - 5e-7;

    // Case B: Super-alpha (`rgba[3] = 2.0`, `opacity = 0.5`) with Point (default 1:1 Auto)
    let st_pt = col.add_studio("SuperAlphaPoint");
    col.add_item(st_pt, hdr_bg, "Bg").unwrap();
    let pt_id = col.add_item(st_pt, super_alpha, "TopPt").unwrap();
    let pt_it = col
        .studio_mut(st_pt)
        .unwrap()
        .items
        .iter_mut()
        .find(|i| i.id == pt_id)
        .unwrap();
    pt_it.opacity = 0.5;
    pt_it.scaler = Scaler::Point;

    // Case C: Super-alpha (`rgba[3] = 2.0`, `opacity = 0.5`) with Bilinear
    let st_bi = col.add_studio("SuperAlphaBilinear");
    col.add_item(st_bi, hdr_bg, "Bg").unwrap();
    let bi_id = col.add_item(st_bi, super_alpha, "TopBi").unwrap();
    let bi_it = col
        .studio_mut(st_bi)
        .unwrap()
        .items
        .iter_mut()
        .find(|i| i.id == bi_id)
        .unwrap();
    bi_it.opacity = 0.5;
    bi_it.scaler = Scaler::Bilinear;

    let raw = BTreeMap::new();
    let ai = BTreeMap::new();
    for st_id in [st_hdr, st_pt, st_bi] {
        let mut c1 = BTreeMap::new();
        let mut c2 = BTreeMap::new();
        let fb_o = render_studio_frame(&col, st_id, 8, 8, &raw, &mut c1, &ai).unwrap();
        let fb_b = baseline::render_studio_frame(&col, st_id, 8, 8, &raw, &mut c2, &ai).unwrap();
        let max_err = fb_o
            .pixels
            .iter()
            .zip(fb_b.pixels.iter())
            .map(|(a, b)| {
                (a[0] - b[0])
                    .abs()
                    .max((a[1] - b[1]).abs())
                    .max((a[2] - b[2]).abs())
                    .max((a[3] - b[3]).abs())
            })
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 1e-5,
            "ColorSolid edge-case parity drift for {st_id:?}: max_err={max_err}"
        );
    }

    // 4. Duplicate [[studio]] ID in `from_text` attaches items to first studio (matching `studio_mut`).
    let dup_text = "[collection]\nname = \"Dup\"\nbase_width = 16\nbase_height = 16\nnext_id = 10\n\n\
        [[source]]\nid = 1\nname = \"S\"\nfilter_count = 0\nkind = \"ColorSolid\"\nrgba = [1.0, 0.0, 0.0, 1.0]\n\n\
        [[studio]]\nid = 2\nname = \"First\"\nlayout = \"List\"\n\n\
        [[studio]]\nid = 2\nname = \"Second\"\nlayout = \"List\"\n\n\
        [[studio.item]]\nstudio_id = 2\nid = 3\nsource_id = 1\nname = \"It\"\nvisible = true\nlocked = false\n";
    let parsed_dup = SceneCollection::from_text(dup_text).unwrap();
    assert_eq!(parsed_dup.studios[0].items.len(), 1);
    assert_eq!(parsed_dup.studios[1].items.len(), 0);
}

// =========================================================================
// 3. Paired `--release` Wall-Clock Microbenchmarks (No Brittle Asserts!)
// =========================================================================

fn median_us(trials: usize, mut f: impl FnMut()) -> f64 {
    let mut samples = Vec::with_capacity(trials);
    // Warmup
    f();
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

#[test]
fn bench_scene_and_audio_paired_microbenchmarks() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 1 } else { 7 };

    // --- 1. Scene DAG build & cycle validation (deep nested studios + items) ---
    let n_studios = if is_debug { 24 } else { 120 };
    let items_per_studio = if is_debug { 4 } else { 10 };
    let build_opt = || {
        let mut col = SceneCollection::new("BenchDag", 1920, 1080);
        let solid = col
            .add_source("Solid", SourceKind::ColorSolid { rgba: [0.2, 0.4, 0.6, 1.0] })
            .unwrap();
        let sts: Vec<StudioId> = (0..n_studios)
            .map(|i| col.add_studio(format!("St{i}")))
            .collect();
        let refs: Vec<SourceId> = sts
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                col.add_source(format!("N{i}"), SourceKind::NestedStudio { studio_id: id })
                    .unwrap()
            })
            .collect();
        for i in 0..n_studios {
            if i + 1 < n_studios {
                col.add_item(sts[i], refs[i + 1], "Child").unwrap();
            }
            for k in 0..items_per_studio {
                col.add_item(sts[i], solid, format!("It{k}")).unwrap();
            }
        }
        col.validate_acyclic().unwrap();
        col
    };
    let build_base = || {
        let mut col = SceneCollection::new("BenchDag", 1920, 1080);
        let solid = col
            .add_source("Solid", SourceKind::ColorSolid { rgba: [0.2, 0.4, 0.6, 1.0] })
            .unwrap();
        let sts: Vec<StudioId> = (0..n_studios)
            .map(|i| col.add_studio(format!("St{i}")))
            .collect();
        let refs: Vec<SourceId> = sts
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                col.add_source(format!("N{i}"), SourceKind::NestedStudio { studio_id: id })
                    .unwrap()
            })
            .collect();
        for i in 0..n_studios {
            if i + 1 < n_studios {
                baseline::add_item_baseline(&mut col, sts[i], refs[i + 1], "Child").unwrap();
            }
            for k in 0..items_per_studio {
                baseline::add_item_baseline(&mut col, sts[i], solid, format!("It{k}")).unwrap();
            }
        }
        baseline::validate_acyclic(&col).unwrap();
        col
    };
    let dag_opt_col = build_opt();
    let dag_base_col = build_base();
    assert_eq!(dag_opt_col.studios.len(), dag_base_col.studios.len());
    assert_eq!(dag_opt_col.sources.len(), dag_base_col.sources.len());

    let us_dag_base = median_us(trials, || {
        black_box(build_base());
    });
    let us_dag_opt = median_us(trials, || {
        black_box(build_opt());
    });

    // --- 2. Scene serialization + deserialization roundtrip ---
    let ser_col = build_opt();
    let opt_txt = ser_col.to_text();
    let next_id: u64 = opt_txt
        .lines()
        .find_map(|l| l.strip_prefix("next_id = "))
        .unwrap()
        .parse()
        .unwrap();
    let base_txt = baseline::to_text_baseline(&ser_col, next_id);
    assert_eq!(opt_txt, base_txt);
    let parsed_opt = SceneCollection::from_text(&opt_txt).unwrap();
    let parsed_base = baseline::from_text_baseline(&base_txt).unwrap();
    assert_eq!(parsed_opt.studios.len(), parsed_base.studios.len());

    let us_ser_base = median_us(trials, || {
        let t = baseline::to_text_baseline(black_box(&ser_col), next_id);
        black_box(baseline::from_text_baseline(&t).unwrap());
    });
    let us_ser_opt = median_us(trials, || {
        let t = black_box(&ser_col).to_text();
        black_box(SceneCollection::from_text(&t).unwrap());
    });

    // --- 3. Scene studio frame render (ColorSolid + 4 raw layers + nested studio) ---
    let (rw, rh) = if is_debug { (64_u32, 36_u32) } else { (640_u32, 360_u32) };
    let mut rcol = SceneCollection::new("RenderBench", rw, rh);
    let bg = rcol
        .add_source("Bg", SourceKind::ColorSolid { rgba: [0.08, 0.12, 0.18, 1.0] })
        .unwrap();
    let tint = rcol
        .add_source("Tint", SourceKind::ColorSolid { rgba: [0.1, 0.2, 0.4, 0.25] })
        .unwrap();
    let mut raw_srcs = BTreeMap::new();
    let mut cam_ids = Vec::new();
    for k in 0..4_u32 {
        let cid = rcol
            .add_source(format!("Cam{k}"), SourceKind::Display { display_id: k, show_cursor: false })
            .unwrap();
        raw_srcs.insert(cid, make_rich_frame(rw / 2, rh / 2, k * 13 + 3));
        cam_ids.push(cid);
    }
    let st_render = rcol.add_studio("Live");
    rcol.add_item(st_render, bg, "Bg").unwrap();
    for (k, &cid) in cam_ids.iter().enumerate() {
        let iid = rcol.add_item(st_render, cid, format!("Pip{k}")).unwrap();
        let it = rcol
            .studio_mut(st_render)
            .unwrap()
            .items
            .iter_mut()
            .find(|i| i.id == iid)
            .unwrap();
        it.transform.pos = [((k % 2) as f32) * (rw as f32 * 0.5), ((k / 2) as f32) * (rh as f32 * 0.5)];
        it.scaler = Scaler::Bilinear;
    }
    rcol.add_item(st_render, tint, "OverlayTint").unwrap();

    let ai = BTreeMap::new();
    let mut ctx_a = BTreeMap::new();
    let mut ctx_b = BTreeMap::new();
    let fb_o = render_studio_frame(&rcol, st_render, rw, rh, &raw_srcs, &mut ctx_a, &ai).unwrap();
    let fb_b =
        baseline::render_studio_frame(&rcol, st_render, rw, rh, &raw_srcs, &mut ctx_b, &ai)
            .unwrap();
    let r_err = fb_o
        .pixels
        .iter()
        .zip(fb_b.pixels.iter())
        .map(|(a, b)| {
            (a[0] - b[0])
                .abs()
                .max((a[1] - b[1]).abs())
                .max((a[2] - b[2]).abs())
                .max((a[3] - b[3]).abs())
        })
        .fold(0.0_f32, f32::max);
    assert!(r_err <= 1e-5, "bench render parity drift: {r_err}");

    let us_ren_base = median_us(trials, || {
        let mut c = BTreeMap::new();
        black_box(
            baseline::render_studio_frame(&rcol, st_render, rw, rh, &raw_srcs, &mut c, &ai)
                .unwrap(),
        );
    });
    let us_ren_opt = median_us(trials, || {
        let mut c = BTreeMap::new();
        black_box(render_studio_frame(&rcol, st_render, rw, rh, &raw_srcs, &mut c, &ai).unwrap());
    });

    // --- 4. AudioMixer 4-strip surround + all 12 DSP + sidechain ducking ---
    let sr = 48_000_u32;
    let a_frames = if is_debug { 128 } else { 512 };
    let a_blocks = if is_debug { 4 } else { 40 };
    let owned_blocks: Vec<BTreeMap<StripId, Vec<f32>>> = (0..a_blocks)
        .map(|b| synth_audio_inputs(a_frames, b, sr))
        .collect();

    let mut mix_opt = build_rich_mixer(sr);
    let mut mix_base = baseline::AudioMixerBaseline::from_mixer(&mix_opt);
    let mut last_opt = None;
    let mut last_base = None;
    for blk in &owned_blocks {
        let inp: BTreeMap<StripId, &[f32]> = blk.iter().map(|(&k, v)| (k, v.as_slice())).collect();
        last_opt = Some(mix_opt.mix_block(&inp, a_frames).unwrap());
        last_base = Some(mix_base.mix_block(&inp, a_frames));
    }
    let lo = last_opt.unwrap();
    let lb = last_base.unwrap();
    let a_err = lo.tracks[0]
        .iter()
        .zip(lb.tracks[0].iter())
        .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
        .fold(0.0_f32, f32::max);
    assert!(a_err <= 5e-5, "bench audio parity drift: {a_err}");

    let us_aud_base = median_us(trials, || {
        let mut m = baseline::AudioMixerBaseline::from_mixer(&build_rich_mixer(sr));
        for blk in &owned_blocks {
            let inp: BTreeMap<StripId, &[f32]> =
                blk.iter().map(|(&k, v)| (k, v.as_slice())).collect();
            black_box(m.mix_block(&inp, a_frames));
        }
    });
    let us_aud_opt = median_us(trials, || {
        let mut m = build_rich_mixer(sr);
        for blk in &owned_blocks {
            let inp: BTreeMap<StripId, &[f32]> =
                blk.iter().map(|(&k, v)| (k, v.as_slice())).collect();
            black_box(m.mix_block(&inp, a_frames).unwrap());
        }
    });

    // --- 5. R128Meter + 4x True-Peak over multi-block stream with gated history ---
    let r128_blocks = if is_debug { 20 } else { 400 };
    let r128_len = 256_usize;
    let r128_chunks: Vec<Vec<[f32; 2]>> = (0..r128_blocks)
        .map(|b| {
            (0..r128_len)
                .map(|i| {
                    let idx = b * r128_len + i;
                    let amp = if (b % 5) == 0 { 0.8 } else { 0.01 };
                    let v = amp * libm::sinf(idx as f32 * 0.25);
                    [v, v * 0.9]
                })
                .collect()
        })
        .collect();

    let mut m_opt = R128Meter::new(sr);
    let mut m_base = baseline::R128MeterBaseline::new(sr);
    let mut mo_last = AudioMeters::default();
    let mut mb_last = AudioMeters::default();
    for ch in &r128_chunks {
        mo_last = m_opt.process_stereo_block(ch);
        mb_last = m_base.process_stereo_block(ch);
    }
    assert!((mo_last.true_peak_dbtp - mb_last.true_peak_dbtp).abs() <= 1e-4);
    assert!((mo_last.integrated_lufs - mb_last.integrated_lufs).abs() <= 1e-4);

    let us_r128_base = median_us(trials, || {
        let mut m = baseline::R128MeterBaseline::new(sr);
        for ch in &r128_chunks {
            black_box(m.process_stereo_block(ch));
        }
    });
    let us_r128_opt = median_us(trials, || {
        let mut m = R128Meter::new(sr);
        for ch in &r128_chunks {
            black_box(m.process_stereo_block(ch));
        }
    });

    if !is_debug {
        println!("\n=== cabaret-core scene & audio paired --release microbenchmarks (median of {trials}) ===");
        println!(
            "{:<36} | {:>12} | {:>12} | {:>9}",
            "Benchmark", "Baseline us", "Optimized us", "Speedup"
        );
        println!("{:-<36}-+-{:-<12}-+-{:-<12}-+-{:-<9}", "", "", "", "");
        for (name, b, o) in [
            ("scene_dag_build_validate", us_dag_base, us_dag_opt),
            ("scene_text_roundtrip", us_ser_base, us_ser_opt),
            ("scene_render_640x360_6layer", us_ren_base, us_ren_opt),
            ("audio_mix_4strip_surround_12dsp", us_aud_base, us_aud_opt),
            ("audio_r128_4x_truepeak_stream", us_r128_base, us_r128_opt),
        ] {
            let sp = if o > 0.0 { b / o } else { 0.0 };
            println!("{:<36} | {:>12.1} | {:>12.1} | {:>8.2}x", name, b, o, sp);
        }
    }
}
