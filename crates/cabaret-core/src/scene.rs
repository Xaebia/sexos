//! Studios, cycle-checked nested studios, 16k groups, source kinds, copy/duplicate,
//! reversible undo/redo, deterministic serialization, profiles, layout rescaling, and Crash-Guard.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::audio::ChannelLayout;
use crate::compositor::{
    blend_pixel, resolve_auto_scaler, Anchor, BlendMode, BoundsMode, Compositor, CompositorLayer,
    CropRect, FrameBuffer, LinearRgba, MixColorSpace, Scaler, Transform2D, MAX_COMPOSITOR_DIM,
};
use crate::filters::{
    process_filter_chain, AiMatteInput, FilterChain, FilterContext, VideoFilter,
};
use crate::math::{absf, clamp01, cosf, floorf, sinf};
use crate::transitions::{TransitionKind, TransitionSpec, WipeDirection, WipePattern};

/// Maximum dimension allowed on a sub-composite `Group` (16k x 16k).
pub const MAX_GROUP_DIM: u32 = MAX_COMPOSITOR_DIM;

/// Unique identifier for a Studio (scene).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StudioId(pub u64);

/// Unique identifier for a reusable Source definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u64);

/// Unique identifier for a SceneItem placement inside a Studio or Group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ItemId(pub u64);

/// Errors emitted by scene graph mutations, cycle validation, and serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneError {
    StudioNotFound(StudioId),
    SourceNotFound(SourceId),
    ItemNotFound(ItemId),
    CycleDetected { from: StudioId, to: StudioId },
    GroupSizeOutOfRange { width: u32, height: u32 },
    InvalidDimensions { width: u32, height: u32 },
    IndexOutOfBounds,
    ParseError { line: usize, message: String },
}

/// UVC webcam pixel format preference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UvcPixelFormat {
    #[default]
    Auto,
    Yuy2,
    Nv12,
    Mjpeg,
    Rgba8,
    Bgr24,
    I420,
}

/// Phone camera ingest protocol (including Hookup direct stream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PhoneProtocol {
    #[default]
    Srt,
    Rtmp,
    WebRtc,
    HookupDirect,
}

/// Media playback looping mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LoopMode {
    Once,
    #[default]
    Loop,
    PingPong,
}

/// Outline styling for [`SourceKind::RichText`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextOutline {
    pub width_px: f32,
    pub color: LinearRgba,
}

/// Drop shadow styling for [`SourceKind::RichText`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextShadow {
    pub offset_x: f32,
    pub offset_y: f32,
    pub blur_px: f32,
    pub color: LinearRgba,
}

/// All supported live broadcast source types.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceKind {
    Display {
        display_id: u32,
        show_cursor: bool,
    },
    SilkWindow {
        frame_id: u64,
        follow_focused: bool,
        hide_self: bool,
    },
    DisplayRegion {
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    },
    UvcCamera {
        device_id: String,
        pixel_fmt: UvcPixelFormat,
        range_auto: bool,
    },
    PhoneStream {
        protocol: PhoneProtocol,
        port: u16,
        passphrase_or_key: String,
        hookup_device: String,
    },
    MediaFile {
        path: String,
        speed_025_to_4x: f32,
        pitch_preserve: bool,
        loop_mode: LoopMode,
        alpha: bool,
    },
    Browser {
        url: String,
        width: u32,
        height: u32,
        custom_css: String,
        shutdown_when_hidden: bool,
        private_audio: bool,
    },
    PresentationDeck {
        path: String,
        slide_idx: u32,
        build_step: u32,
    },
    ImageSlideshow {
        paths: Vec<String>,
        interval_ms: u32,
        shuffle: bool,
    },
    RichText {
        content: String,
        font_px: f32,
        color: LinearRgba,
        outline: Option<TextOutline>,
        shadow: Option<TextShadow>,
        tail_lines: Option<u32>,
    },
    ColorSolid {
        rgba: LinearRgba,
    },
    NestedStudio {
        studio_id: StudioId,
    },
    Group {
        width: u32,
        height: u32,
        collapsed: bool,
        items: Vec<SceneItem>,
    },
}

impl SourceKind {
    /// Clamps or validates invariants (e.g. MediaFile playback speed `0.25..=4.0`, Group dims `1..=16384`).
    pub fn validate(&mut self) -> Result<(), SceneError> {
        match self {
            SourceKind::MediaFile {
                speed_025_to_4x, ..
            } => {
                if speed_025_to_4x.is_nan() {
                    *speed_025_to_4x = 1.0;
                } else {
                    *speed_025_to_4x = speed_025_to_4x.clamp(0.25, 4.0);
                }
            }
            SourceKind::Group {
                width,
                height,
                items,
                ..
            } => {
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
                let _ = items;
            }
            SourceKind::DisplayRegion { w, h, .. } => {
                if *w == 0 || *h == 0 {
                    return Err(SceneError::InvalidDimensions {
                        width: *w,
                        height: *h,
                    });
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Reusable source asset + attached filter chain.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceDef {
    pub id: SourceId,
    pub name: String,
    pub kind: SourceKind,
    pub filters: FilterChain,
}

/// Studio UI presentation metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StudioLayoutMode {
    #[default]
    List,
    Grid {
        columns: u32,
    },
}

/// Instance of a source placed inside a Studio or Group.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneItem {
    pub id: ItemId,
    pub source_id: SourceId,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub transform: Transform2D,
    pub blend_mode: BlendMode,
    pub opacity: f32,
    pub opacity_space: MixColorSpace,
    pub scaler: Scaler,
    pub show_transition: Option<TransitionSpec>,
    pub hide_transition: Option<TransitionSpec>,
}

impl SceneItem {
    pub fn new(id: ItemId, source_id: SourceId, name: impl Into<String>) -> Self {
        Self {
            id,
            source_id,
            name: name.into(),
            visible: true,
            locked: false,
            transform: Transform2D::default(),
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            opacity_space: MixColorSpace::Linear,
            scaler: Scaler::Auto,
            show_transition: None,
            hide_transition: None,
        }
    }
}

/// A Studio (scene) with ordered painter's-order items, list/grid UI mode, and transition override.
#[derive(Clone, Debug, PartialEq)]
pub struct Studio {
    pub id: StudioId,
    pub name: String,
    pub layout: StudioLayoutMode,
    pub items: Vec<SceneItem>,
    pub override_transition: Option<TransitionSpec>,
}

impl Studio {
    pub fn new(id: StudioId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            layout: StudioLayoutMode::List,
            items: Vec::new(),
            override_transition: None,
        }
    }
}

/// Clipboard item holding a copied reference to a [`SourceId`] + item visual properties.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipboardEntry {
    pub source_id: SourceId,
    pub template_item: SceneItem,
}

/// Canvas layout rescaling policy when base resolution changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RescalePolicy {
    #[default]
    Stretch,
    KeepAspectCenter,
}

/// Complete SceneCollection containing Studios, Sources, and canvas configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneCollection {
    pub name: String,
    pub base_width: u32,
    pub base_height: u32,
    pub studios: Vec<Studio>,
    pub sources: BTreeMap<SourceId, SourceDef>,
    next_id: u64,
}

impl SceneCollection {
    pub fn new(name: impl Into<String>, base_width: u32, base_height: u32) -> Self {
        Self {
            name: name.into(),
            base_width: base_width.max(1),
            base_height: base_height.max(1),
            studios: Vec::new(),
            sources: BTreeMap::new(),
            next_id: 1,
        }
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn add_studio(&mut self, name: impl Into<String>) -> StudioId {
        let id = StudioId(self.alloc_id());
        self.studios.push(Studio::new(id, name));
        id
    }

    pub fn add_source(
        &mut self,
        name: impl Into<String>,
        mut kind: SourceKind,
    ) -> Result<SourceId, SceneError> {
        kind.validate()?;
        let has_prepopulated_group_items =
            matches!(&kind, SourceKind::Group { items, .. } if !items.is_empty());
        let id = SourceId(self.alloc_id());
        let def = SourceDef {
            id,
            name: name.into(),
            kind,
            filters: FilterChain::new(),
        };
        self.sources.insert(id, def);
        if has_prepopulated_group_items {
            if let Err(err) = self.validate_acyclic() {
                self.sources.remove(&id);
                return Err(err);
            }
        }
        Ok(id)
    }

    pub fn studio(&self, id: StudioId) -> Option<&Studio> {
        self.studios.iter().find(|s| s.id == id)
    }

    pub fn studio_mut(&mut self, id: StudioId) -> Option<&mut Studio> {
        self.studios.iter_mut().find(|s| s.id == id)
    }

    pub fn source(&self, id: SourceId) -> Option<&SourceDef> {
        self.sources.get(&id)
    }

    pub fn source_mut(&mut self, id: SourceId) -> Option<&mut SourceDef> {
        self.sources.get_mut(&id)
    }

    pub fn replace_studio_in_place(&mut self, studio: Studio) {
        if let Some(slot) = self.studios.iter_mut().find(|s| s.id == studio.id) {
            *slot = studio;
        }
    }

    /// Inserts a `SceneItem` referencing `source_id` into `studio_id`, rejecting nested-studio cycles.
    pub fn add_item(
        &mut self,
        studio_id: StudioId,
        source_id: SourceId,
        name: impl Into<String>,
    ) -> Result<ItemId, SceneError> {
        let needs_cycle_check = match self.sources.get(&source_id) {
            Some(src) => match &src.kind {
                SourceKind::NestedStudio { studio_id: target } => {
                    if *target == studio_id {
                        return Err(SceneError::CycleDetected {
                            from: studio_id,
                            to: studio_id,
                        });
                    }
                    true
                }
                SourceKind::Group { width, height, .. } => {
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
                    true
                }
                _ => false,
            },
            None => return Err(SceneError::SourceNotFound(source_id)),
        };

        let studio_idx = self
            .studios
            .iter()
            .position(|s| s.id == studio_id)
            .ok_or(SceneError::StudioNotFound(studio_id))?;

        if needs_cycle_check {
            self.check_studio_edge_acyclic(studio_id, source_id)?;
        }

        let item_id = ItemId(self.alloc_id());
        let item = SceneItem::new(item_id, source_id, name);
        self.studios[studio_idx].items.push(item);
        Ok(item_id)
    }

    /// Inserts a child `SceneItem` inside a `Group` source, rejecting invalid group sizes or cycles.
    pub fn add_item_to_group(
        &mut self,
        group_source_id: SourceId,
        child_source_id: SourceId,
        name: impl Into<String>,
    ) -> Result<ItemId, SceneError> {
        let child_needs_check = match self.sources.get(&child_source_id) {
            Some(src) => matches!(
                src.kind,
                SourceKind::NestedStudio { .. } | SourceKind::Group { .. }
            ),
            None => return Err(SceneError::SourceNotFound(child_source_id)),
        };
        match self.sources.get(&group_source_id) {
            Some(src) => match &src.kind {
                SourceKind::Group { width, height, .. } => {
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
                _ => return Err(SceneError::SourceNotFound(group_source_id)),
            },
            None => return Err(SceneError::SourceNotFound(group_source_id)),
        }
        if group_source_id == child_source_id {
            return Err(SceneError::CycleDetected {
                from: StudioId(0),
                to: StudioId(0),
            });
        }

        let item_id = ItemId(self.alloc_id());
        let item = SceneItem::new(item_id, child_source_id, name);
        if let Some(group_src) = self.sources.get_mut(&group_source_id) {
            if let SourceKind::Group { items, .. } = &mut group_src.kind {
                items.push(item);
            }
        }
        if child_needs_check {
            if let Err(err) = self.validate_acyclic() {
                if let Some(gs) = self.sources.get_mut(&group_source_id) {
                    if let SourceKind::Group { items, .. } = &mut gs.kind {
                        items.pop();
                    }
                }
                return Err(err);
            }
        }
        Ok(item_id)
    }

    /// Targeted iterative cycle check when adding `owner_studio -> source_id`.
    /// Runs in O(reachable subgraph from `source_id`), making incremental DAG construction O(N).
    fn check_studio_edge_acyclic(
        &self,
        owner_studio: StudioId,
        source_id: SourceId,
    ) -> Result<(), SceneError> {
        let Some(src) = self.sources.get(&source_id) else {
            return Ok(());
        };
        let studio_lut = StudioIndex::build(&self.studios);

        // Quick O(1) check for direct NestedStudio whose target has no outgoing nested/group items.
        if let SourceKind::NestedStudio { studio_id: target } = &src.kind {
            if *target == owner_studio {
                return Err(SceneError::CycleDetected {
                    from: owner_studio,
                    to: *target,
                });
            }
            if let Some(t_idx) = studio_lut.get(&self.studios, *target) {
                let mut has_edge = false;
                for it in &self.studios[t_idx].items {
                    if let Some(s) = self.sources.get(&it.source_id) {
                        if matches!(
                            s.kind,
                            SourceKind::NestedStudio { .. } | SourceKind::Group { .. }
                        ) {
                            has_edge = true;
                            break;
                        }
                    }
                }
                if !has_edge {
                    return Ok(());
                }
            } else {
                return Ok(());
            }
        }

        // General iterative reachability & 3-color DFS starting from `owner_studio -> source_id`.
        let mut group_ids: Vec<SourceId> = Vec::new();
        for (&sid, sdef) in &self.sources {
            if let SourceKind::Group { width, height, .. } = &sdef.kind {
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
                group_ids.push(sid);
            }
        }
        // `self.sources` is a BTreeMap so `group_ids` is already strictly sorted!
        let mut studio_state = vec![0_u8; self.studios.len()];
        let mut group_state = vec![0_u8; group_ids.len()];

        if let Some(owner_idx) = studio_lut.get(&self.studios, owner_studio) {
            studio_state[owner_idx] = 1; // Visiting
        }

        enum Frame {
            Studio { idx: usize, item_pos: usize },
            Group { g_idx: usize, owner: StudioId, item_pos: usize },
        }
        let mut stack: Vec<Frame> = Vec::with_capacity(16);

        match &src.kind {
            SourceKind::NestedStudio { studio_id: target } => {
                if *target == owner_studio {
                    return Err(SceneError::CycleDetected {
                        from: owner_studio,
                        to: *target,
                    });
                }
                if let Some(t_idx) = studio_lut.get(&self.studios, *target) {
                    studio_state[t_idx] = 1;
                    stack.push(Frame::Studio {
                        idx: t_idx,
                        item_pos: 0,
                    });
                }
            }
            SourceKind::Group { .. } => {
                if let Ok(g_idx) = group_ids.binary_search(&source_id) {
                    group_state[g_idx] = 1;
                    stack.push(Frame::Group {
                        g_idx,
                        owner: owner_studio,
                        item_pos: 0,
                    });
                }
            }
            _ => return Ok(()),
        }

        while let Some(top) = stack.last_mut() {
            match top {
                Frame::Studio { idx, item_pos } => {
                    let s_idx = *idx;
                    let studio = &self.studios[s_idx];
                    if *item_pos >= studio.items.len() {
                        studio_state[s_idx] = 2;
                        stack.pop();
                        continue;
                    }
                    let child_src_id = studio.items[*item_pos].source_id;
                    *item_pos += 1;
                    let cur_owner = studio.id;
                    if let Some(cdef) = self.sources.get(&child_src_id) {
                        match &cdef.kind {
                            SourceKind::NestedStudio { studio_id: target } => {
                                if *target == owner_studio {
                                    return Err(SceneError::CycleDetected {
                                        from: owner_studio,
                                        to: match &src.kind {
                                            SourceKind::NestedStudio { studio_id: t } => *t,
                                            _ => *target,
                                        },
                                    });
                                }
                                if let Some(t_idx) = studio_lut.get(&self.studios, *target) {
                                    match studio_state[t_idx] {
                                        1 => {
                                            return Err(SceneError::CycleDetected {
                                                from: cur_owner,
                                                to: *target,
                                            });
                                        }
                                        0 => {
                                            studio_state[t_idx] = 1;
                                            stack.push(Frame::Studio {
                                                idx: t_idx,
                                                item_pos: 0,
                                            });
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            SourceKind::Group { .. } => {
                                if let Ok(g_idx) = group_ids.binary_search(&child_src_id) {
                                    match group_state[g_idx] {
                                        1 => {
                                            let cycle_target = stack
                                                .iter()
                                                .skip_while(|f| {
                                                    !matches!(f, Frame::Group { g_idx: gi, .. } if *gi == g_idx)
                                                })
                                                .skip(1)
                                                .find_map(|f| match f {
                                                    Frame::Studio { idx, .. } => {
                                                        Some(self.studios[*idx].id)
                                                    }
                                                    Frame::Group { .. } => None,
                                                })
                                                .unwrap_or(cur_owner);
                                            return Err(SceneError::CycleDetected {
                                                from: cur_owner,
                                                to: cycle_target,
                                            });
                                        }
                                        0 => {
                                            group_state[g_idx] = 1;
                                            stack.push(Frame::Group {
                                                g_idx,
                                                owner: cur_owner,
                                                item_pos: 0,
                                            });
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Frame::Group {
                    g_idx,
                    owner,
                    item_pos,
                } => {
                    let gi = *g_idx;
                    let cur_owner = *owner;
                    let g_src_id = group_ids[gi];
                    let Some(SourceDef {
                        kind: SourceKind::Group { items, .. },
                        ..
                    }) = self.sources.get(&g_src_id)
                    else {
                        group_state[gi] = 2;
                        stack.pop();
                        continue;
                    };
                    if *item_pos >= items.len() {
                        group_state[gi] = 2;
                        stack.pop();
                        continue;
                    }
                    let child_src_id = items[*item_pos].source_id;
                    *item_pos += 1;
                    if let Some(cdef) = self.sources.get(&child_src_id) {
                        match &cdef.kind {
                            SourceKind::NestedStudio { studio_id: target } => {
                                if *target == owner_studio {
                                    return Err(SceneError::CycleDetected {
                                        from: cur_owner,
                                        to: *target,
                                    });
                                }
                                if let Some(t_idx) = studio_lut.get(&self.studios, *target) {
                                    match studio_state[t_idx] {
                                        1 => {
                                            return Err(SceneError::CycleDetected {
                                                from: cur_owner,
                                                to: *target,
                                            });
                                        }
                                        0 => {
                                            studio_state[t_idx] = 1;
                                            stack.push(Frame::Studio {
                                                idx: t_idx,
                                                item_pos: 0,
                                            });
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            SourceKind::Group { .. } => {
                                if let Ok(cg_idx) = group_ids.binary_search(&child_src_id) {
                                    match group_state[cg_idx] {
                                        1 => {
                                            let cycle_target = stack
                                                .iter()
                                                .skip_while(|f| {
                                                    !matches!(f, Frame::Group { g_idx: gi, .. } if *gi == cg_idx)
                                                })
                                                .skip(1)
                                                .find_map(|f| match f {
                                                    Frame::Studio { idx, .. } => {
                                                        Some(self.studios[*idx].id)
                                                    }
                                                    Frame::Group { .. } => None,
                                                })
                                                .unwrap_or(cur_owner);
                                            return Err(SceneError::CycleDetected {
                                                from: cur_owner,
                                                to: cycle_target,
                                            });
                                        }
                                        0 => {
                                            group_state[cg_idx] = 1;
                                            stack.push(Frame::Group {
                                                g_idx: cg_idx,
                                                owner: cur_owner,
                                                item_pos: 0,
                                            });
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates that no nested studio or group path forms a cycle (`A -> ... -> A`)
    /// and all groups fit `1..=16384`. Runs iteratively in strict `O(V + E)` time.
    pub fn validate_acyclic(&self) -> Result<(), SceneError> {
        let mut has_nested_studio = false;
        let mut group_ids: Vec<SourceId> = Vec::new();
        for (&sid, src) in &self.sources {
            match &src.kind {
                SourceKind::Group { width, height, .. } => {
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
                    group_ids.push(sid);
                }
                SourceKind::NestedStudio { .. } => {
                    has_nested_studio = true;
                }
                _ => {}
            }
        }

        // Fast path: with no NestedStudio and no Group sources, cycles are impossible.
        if !has_nested_studio && group_ids.is_empty() {
            return Ok(());
        }

        let studio_lut = StudioIndex::build(&self.studios);
        let mut studio_state = vec![0_u8; self.studios.len()]; // 0=unvisited, 1=visiting, 2=visited
        let mut group_state = vec![0_u8; group_ids.len()];

        enum DfsFrame {
            Studio { idx: usize, item_pos: usize },
            Group {
                g_idx: usize,
                owner: StudioId,
                item_pos: usize,
            },
        }
        let mut stack: Vec<DfsFrame> = Vec::with_capacity(16);

        let run_dfs = |stack: &mut Vec<DfsFrame>,
                       studio_state: &mut [u8],
                       group_state: &mut [u8]|
         -> Result<(), SceneError> {
            while let Some(top) = stack.last_mut() {
                match top {
                    DfsFrame::Studio { idx, item_pos } => {
                        let s_idx = *idx;
                        let studio = &self.studios[s_idx];
                        if *item_pos >= studio.items.len() {
                            studio_state[s_idx] = 2;
                            stack.pop();
                            continue;
                        }
                        let child_src_id = studio.items[*item_pos].source_id;
                        *item_pos += 1;
                        let cur_owner = studio.id;
                        if let Some(src) = self.sources.get(&child_src_id) {
                            match &src.kind {
                                SourceKind::NestedStudio { studio_id: target } => {
                                    if let Some(t_idx) = studio_lut.get(&self.studios, *target) {
                                        match studio_state[t_idx] {
                                            1 => {
                                                return Err(SceneError::CycleDetected {
                                                    from: cur_owner,
                                                    to: *target,
                                                });
                                            }
                                            0 => {
                                                studio_state[t_idx] = 1;
                                                stack.push(DfsFrame::Studio {
                                                    idx: t_idx,
                                                    item_pos: 0,
                                                });
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                SourceKind::Group { .. } => {
                                    if let Ok(g_idx) = group_ids.binary_search(&child_src_id) {
                                        match group_state[g_idx] {
                                            1 => {
                                                let cycle_target = stack
                                                    .iter()
                                                    .skip_while(|f| {
                                                        !matches!(f, DfsFrame::Group { g_idx: gi, .. } if *gi == g_idx)
                                                    })
                                                    .skip(1)
                                                    .find_map(|f| match f {
                                                        DfsFrame::Studio { idx, .. } => {
                                                            Some(self.studios[*idx].id)
                                                        }
                                                        DfsFrame::Group { .. } => None,
                                                    })
                                                    .unwrap_or(cur_owner);
                                                return Err(SceneError::CycleDetected {
                                                    from: cur_owner,
                                                    to: cycle_target,
                                                });
                                            }
                                            0 => {
                                                group_state[g_idx] = 1;
                                                stack.push(DfsFrame::Group {
                                                    g_idx,
                                                    owner: cur_owner,
                                                    item_pos: 0,
                                                });
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    DfsFrame::Group {
                        g_idx,
                        owner,
                        item_pos,
                    } => {
                        let gi = *g_idx;
                        let cur_owner = *owner;
                        let g_src_id = group_ids[gi];
                        let Some(SourceDef {
                            kind: SourceKind::Group { items, .. },
                            ..
                        }) = self.sources.get(&g_src_id)
                        else {
                            group_state[gi] = 2;
                            stack.pop();
                            continue;
                        };
                        if *item_pos >= items.len() {
                            group_state[gi] = 2;
                            stack.pop();
                            continue;
                        }
                        let child_src_id = items[*item_pos].source_id;
                        *item_pos += 1;
                        if let Some(src) = self.sources.get(&child_src_id) {
                            match &src.kind {
                                SourceKind::NestedStudio { studio_id: target } => {
                                    if let Some(t_idx) = studio_lut.get(&self.studios, *target) {
                                        match studio_state[t_idx] {
                                            1 => {
                                                return Err(SceneError::CycleDetected {
                                                    from: cur_owner,
                                                    to: *target,
                                                });
                                            }
                                            0 => {
                                                studio_state[t_idx] = 1;
                                                stack.push(DfsFrame::Studio {
                                                    idx: t_idx,
                                                    item_pos: 0,
                                                });
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                SourceKind::Group { .. } => {
                                    if let Ok(cg_idx) = group_ids.binary_search(&child_src_id) {
                                        match group_state[cg_idx] {
                                            1 => {
                                                let cycle_target = stack
                                                    .iter()
                                                    .skip_while(|f| {
                                                        !matches!(f, DfsFrame::Group { g_idx: gi, .. } if *gi == cg_idx)
                                                    })
                                                    .skip(1)
                                                    .find_map(|f| match f {
                                                        DfsFrame::Studio { idx, .. } => {
                                                            Some(self.studios[*idx].id)
                                                        }
                                                        DfsFrame::Group { .. } => None,
                                                    })
                                                    .unwrap_or(cur_owner);
                                                return Err(SceneError::CycleDetected {
                                                    from: cur_owner,
                                                    to: cycle_target,
                                                });
                                            }
                                            0 => {
                                                group_state[cg_idx] = 1;
                                                stack.push(DfsFrame::Group {
                                                    g_idx: cg_idx,
                                                    owner: cur_owner,
                                                    item_pos: 0,
                                                });
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        // 1. Traverse from all studios.
        for s_idx in 0..self.studios.len() {
            if studio_state[s_idx] == 0 {
                studio_state[s_idx] = 1;
                stack.push(DfsFrame::Studio {
                    idx: s_idx,
                    item_pos: 0,
                });
                run_dfs(&mut stack, &mut studio_state, &mut group_state)?;
            }
        }

        // 2. Also validate unattached Group sources against group-to-group cycles.
        for g_idx in 0..group_ids.len() {
            if group_state[g_idx] == 0 {
                group_state[g_idx] = 1;
                stack.push(DfsFrame::Group {
                    g_idx,
                    owner: StudioId(0),
                    item_pos: 0,
                });
                run_dfs(&mut stack, &mut studio_state, &mut group_state)?;
            }
        }

        Ok(())
    }

    /// Copies a reference to an item's existing `SourceId` + visual layout.
    pub fn copy_reference(
        &self,
        studio_id: StudioId,
        item_id: ItemId,
    ) -> Result<ClipboardEntry, SceneError> {
        let studio = self
            .studio(studio_id)
            .ok_or(SceneError::StudioNotFound(studio_id))?;
        let item = studio
            .items
            .iter()
            .find(|i| i.id == item_id)
            .ok_or(SceneError::ItemNotFound(item_id))?;
        Ok(ClipboardEntry {
            source_id: item.source_id,
            template_item: item.clone(),
        })
    }

    /// Pastes a new `SceneItem` sharing the exact same underlying `SourceId`.
    pub fn paste_reference(
        &mut self,
        target_studio_id: StudioId,
        entry: &ClipboardEntry,
    ) -> Result<ItemId, SceneError> {
        let needs_cycle_check = match self.sources.get(&entry.source_id) {
            Some(src) => matches!(
                src.kind,
                SourceKind::NestedStudio { .. } | SourceKind::Group { .. }
            ),
            None => return Err(SceneError::SourceNotFound(entry.source_id)),
        };
        let studio_idx = self
            .studios
            .iter()
            .position(|s| s.id == target_studio_id)
            .ok_or(SceneError::StudioNotFound(target_studio_id))?;

        if needs_cycle_check {
            self.check_studio_edge_acyclic(target_studio_id, entry.source_id)?;
        }

        let new_item_id = ItemId(self.alloc_id());
        let mut item = entry.template_item.clone();
        item.id = new_item_id;
        item.source_id = entry.source_id;
        self.studios[studio_idx].items.push(item);
        Ok(new_item_id)
    }

    /// Deep-clones the referenced `SourceDef` under a fresh `SourceId` and inserts a new `SceneItem`.
    pub fn paste_duplicate(
        &mut self,
        target_studio_id: StudioId,
        entry: &ClipboardEntry,
    ) -> Result<(ItemId, SourceId), SceneError> {
        // Validate both target studio and source existence BEFORE cloning/mutating so errors never leak a SourceDef.
        let studio_idx = self
            .studios
            .iter()
            .position(|s| s.id == target_studio_id)
            .ok_or(SceneError::StudioNotFound(target_studio_id))?;
        let needs_cycle_check = match self.sources.get(&entry.source_id) {
            Some(src) => matches!(
                src.kind,
                SourceKind::NestedStudio { .. } | SourceKind::Group { .. }
            ),
            None => return Err(SceneError::SourceNotFound(entry.source_id)),
        };
        if needs_cycle_check {
            self.check_studio_edge_acyclic(target_studio_id, entry.source_id)?;
        }

        let mut cloned_src = self
            .sources
            .get(&entry.source_id)
            .cloned()
            .ok_or(SceneError::SourceNotFound(entry.source_id))?;
        let new_source_id = SourceId(self.alloc_id());
        let new_item_id = ItemId(self.alloc_id());

        cloned_src.id = new_source_id;
        cloned_src.name.push_str(" (Copy)");
        self.sources.insert(new_source_id, cloned_src);

        let mut item = entry.template_item.clone();
        item.id = new_item_id;
        item.source_id = new_source_id;
        item.name.push_str(" (Copy)");
        self.studios[studio_idx].items.push(item);
        Ok((new_item_id, new_source_id))
    }

    /// Automatically rescales all studio items' positions, scales, and bounds across canvas resolutions.
    pub fn rescale_canvas(
        &mut self,
        new_width: u32,
        new_height: u32,
        policy: RescalePolicy,
    ) -> Result<(), SceneError> {
        if new_width == 0 || new_height == 0 {
            return Err(SceneError::InvalidDimensions {
                width: new_width,
                height: new_height,
            });
        }
        if self.base_width == 0 || self.base_height == 0 {
            return Err(SceneError::InvalidDimensions {
                width: self.base_width,
                height: self.base_height,
            });
        }
        let sx = new_width as f32 / self.base_width as f32;
        let sy = new_height as f32 / self.base_height as f32;
        let (eff_sx, eff_sy, off_x, off_y) = match policy {
            RescalePolicy::Stretch => (sx, sy, 0.0_f32, 0.0_f32),
            RescalePolicy::KeepAspectCenter => {
                let u = sx.min(sy);
                let ox = (new_width as f32 - self.base_width as f32 * u) * 0.5;
                let oy = (new_height as f32 - self.base_height as f32 * u) * 0.5;
                (u, u, ox, oy)
            }
        };

        for studio in &mut self.studios {
            for item in &mut studio.items {
                item.transform.rescale(eff_sx, eff_sy);
                item.transform.pos[0] += off_x;
                item.transform.pos[1] += off_y;
            }
        }
        self.base_width = new_width;
        self.base_height = new_height;
        Ok(())
    }

    /// Deterministic TOML-like text serialization of the complete [`SceneCollection`].
    pub fn to_text(&self) -> String {
        let item_count: usize = self.studios.iter().map(|s| s.items.len()).sum();
        let est_cap = 128 + self.sources.len() * 192 + self.studios.len() * 96 + item_count * 384;
        let mut out = String::with_capacity(est_cap);
        out.push_str("[collection]\nname = ");
        push_quoted_str(&mut out, &self.name);
        let _ = writeln!(
            out,
            "\nbase_width = {}\nbase_height = {}\nnext_id = {}\n",
            self.base_width, self.base_height, self.next_id
        );

        for (sid, src) in &self.sources {
            out.push_str("[[source]]\n");
            let _ = writeln!(out, "id = {}", sid.0);
            out.push_str("name = ");
            push_quoted_str(&mut out, &src.name);
            let _ = writeln!(out, "\nfilter_count = {}", src.filters.len());
            serialize_source_kind(&src.kind, &mut out);
            out.push('\n');

            if let SourceKind::Group { items, .. } = &src.kind {
                for item in items {
                    out.push_str("[[source.group_item]]\n");
                    let _ = writeln!(out, "group_source_id = {}", sid.0);
                    serialize_item(item, &mut out);
                    out.push('\n');
                }
            }
        }

        for studio in &self.studios {
            out.push_str("[[studio]]\n");
            let _ = writeln!(out, "id = {}", studio.id.0);
            out.push_str("name = ");
            push_quoted_str(&mut out, &studio.name);
            out.push('\n');
            match studio.layout {
                StudioLayoutMode::List => out.push_str("layout = \"List\"\n"),
                StudioLayoutMode::Grid { columns } => {
                    let _ = writeln!(out, "layout = \"Grid:{columns}\"");
                }
            }
            if let Some(tr) = &studio.override_transition {
                out.push_str("override_transition = ");
                write_transition(tr, &mut out);
                out.push('\n');
            }
            out.push('\n');

            for item in &studio.items {
                out.push_str("[[studio.item]]\n");
                let _ = writeln!(out, "studio_id = {}", studio.id.0);
                serialize_item(item, &mut out);
                out.push('\n');
            }
        }
        out
    }

    /// Parses a [`SceneCollection`] previously serialized via [`SceneCollection::to_text`].
    pub fn from_text(text: &str) -> Result<Self, SceneError> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            None,
            Collection,
            Source,
            GroupItem,
            Studio,
            StudioItem,
        }

        let mut col = SceneCollection::new("Untitled", 1920, 1080);
        let mut sec = Section::None;
        let mut cur_source: Option<(u64, String)> = None;
        let mut cur_group_id: Option<u64> = None;
        let mut cur_studio: Option<Studio> = None;
        let mut cur_item_studio_id: Option<u64> = None;
        // Reused borrowed KV scratch buffer — zero BTreeMap/String allocations per section!
        let mut kv_buf: Vec<(&str, &str)> = Vec::with_capacity(24);
        let mut studio_pos_map: BTreeMap<StudioId, usize> = BTreeMap::new();
        let mut last_studio: Option<(StudioId, usize)> = None;

        let flush_all = |col: &mut SceneCollection,
                         cur_source: &mut Option<(u64, String)>,
                         cur_group_id: &mut Option<u64>,
                         cur_studio: &mut Option<Studio>,
                         cur_item_studio_id: &mut Option<u64>,
                         kv_buf: &mut Vec<(&str, &str)>,
                         studio_pos_map: &mut BTreeMap<StudioId, usize>,
                         last_studio: &mut Option<(StudioId, usize)>,
                         line: usize|
         -> Result<(), SceneError> {
            if let Some((id, name)) = cur_source.take() {
                let kind = deserialize_source_kind_kvs(kv_buf, line)?;
                kv_buf.clear();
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
            if let Some(gsid) = cur_group_id.take() {
                let item = deserialize_item_kvs(kv_buf, line)?;
                kv_buf.clear();
                let src = col
                    .sources
                    .get_mut(&SourceId(gsid))
                    .ok_or(SceneError::SourceNotFound(SourceId(gsid)))?;
                if let SourceKind::Group { items, .. } = &mut src.kind {
                    items.push(item);
                }
            }
            if let Some(s) = cur_studio.take() {
                let sid = s.id;
                let idx = col.studios.len();
                col.studios.push(s);
                let first_idx = *studio_pos_map.entry(sid).or_insert(idx);
                *last_studio = Some((sid, first_idx));
            }
            if let Some(studio_id) = cur_item_studio_id.take() {
                let item = deserialize_item_kvs(kv_buf, line)?;
                kv_buf.clear();
                let target_sid = StudioId(studio_id);
                let idx = match *last_studio {
                    Some((sid, i)) if sid == target_sid => Some(i),
                    _ => studio_pos_map.get(&target_sid).copied(),
                };
                let idx = idx.ok_or(SceneError::StudioNotFound(target_sid))?;
                col.studios[idx].items.push(item);
            }
            Ok(())
        };

        let mut last_line = 0_usize;
        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            last_line = line_no;
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line == "[collection]" {
                sec = Section::Collection;
                continue;
            }
            if line == "[[source]]" {
                flush_all(
                    &mut col,
                    &mut cur_source,
                    &mut cur_group_id,
                    &mut cur_studio,
                    &mut cur_item_studio_id,
                    &mut kv_buf,
                    &mut studio_pos_map,
                    &mut last_studio,
                    line_no,
                )?;
                sec = Section::Source;
                cur_source = Some((0, String::new()));
                continue;
            }
            if line == "[[source.group_item]]" {
                flush_all(
                    &mut col,
                    &mut cur_source,
                    &mut cur_group_id,
                    &mut cur_studio,
                    &mut cur_item_studio_id,
                    &mut kv_buf,
                    &mut studio_pos_map,
                    &mut last_studio,
                    line_no,
                )?;
                sec = Section::GroupItem;
                cur_group_id = Some(0);
                continue;
            }
            if line == "[[studio]]" {
                flush_all(
                    &mut col,
                    &mut cur_source,
                    &mut cur_group_id,
                    &mut cur_studio,
                    &mut cur_item_studio_id,
                    &mut kv_buf,
                    &mut studio_pos_map,
                    &mut last_studio,
                    line_no,
                )?;
                sec = Section::Studio;
                cur_studio = Some(Studio::new(StudioId(0), ""));
                continue;
            }
            if line == "[[studio.item]]" {
                flush_all(
                    &mut col,
                    &mut cur_source,
                    &mut cur_group_id,
                    &mut cur_studio,
                    &mut cur_item_studio_id,
                    &mut kv_buf,
                    &mut studio_pos_map,
                    &mut last_studio,
                    line_no,
                )?;
                sec = Section::StudioItem;
                cur_item_studio_id = Some(0);
                continue;
            }

            let Some((k, v)) = parse_kv(line) else {
                return Err(SceneError::ParseError {
                    line: line_no,
                    message: String::from("expected key = value"),
                });
            };

            match sec {
                Section::Collection => match k {
                    "name" => col.name = unquote_str(v, line_no)?,
                    "base_width" => col.base_width = parse_u32(v, line_no)?,
                    "base_height" => col.base_height = parse_u32(v, line_no)?,
                    "next_id" => col.next_id = parse_u64(v, line_no)?,
                    _ => {}
                },
                Section::Source => {
                    if let Some((ref mut id, ref mut name)) = cur_source {
                        match k {
                            "id" => *id = parse_u64(v, line_no)?,
                            "name" => *name = unquote_str(v, line_no)?,
                            _ => kv_buf.push((k, v)),
                        }
                    }
                }
                Section::GroupItem => {
                    if let Some(ref mut gsid) = cur_group_id {
                        if k == "group_source_id" {
                            *gsid = parse_u64(v, line_no)?;
                        } else {
                            kv_buf.push((k, v));
                        }
                    }
                }
                Section::Studio => {
                    if let Some(ref mut st) = cur_studio {
                        match k {
                            "id" => st.id = StudioId(parse_u64(v, line_no)?),
                            "name" => st.name = unquote_str(v, line_no)?,
                            "layout" => {
                                let lv = unquote_str(v, line_no)?;
                                if let Some(cols) = lv.strip_prefix("Grid:") {
                                    st.layout = StudioLayoutMode::Grid {
                                        columns: parse_u32(cols, line_no)?,
                                    };
                                } else {
                                    st.layout = StudioLayoutMode::List;
                                }
                            }
                            "override_transition" => {
                                st.override_transition = Some(deserialize_transition(v, line_no)?);
                            }
                            _ => {}
                        }
                    }
                }
                Section::StudioItem => {
                    if let Some(ref mut st_id) = cur_item_studio_id {
                        if k == "studio_id" {
                            *st_id = parse_u64(v, line_no)?;
                        } else {
                            kv_buf.push((k, v));
                        }
                    }
                }
                Section::None => {}
            }
        }

        let final_line = last_line.max(1);
        flush_all(
            &mut col,
            &mut cur_source,
            &mut cur_group_id,
            &mut cur_studio,
            &mut cur_item_studio_id,
            &mut kv_buf,
            &mut studio_pos_map,
            &mut last_studio,
            final_line,
        )?;

        col.validate_acyclic()?;
        Ok(col)
    }
}

/// Reversible editing commands tracked by [`UndoStack`].
#[derive(Clone, Debug, PartialEq)]
pub enum UndoCommand {
    AddStudio {
        studio: Studio,
    },
    RemoveStudio {
        studio: Studio,
        index: usize,
    },
    RenameStudio {
        studio_id: StudioId,
        old_name: String,
        new_name: String,
    },
    AddItem {
        studio_id: StudioId,
        item: SceneItem,
        index: usize,
    },
    RemoveItem {
        studio_id: StudioId,
        item: SceneItem,
        index: usize,
    },
    SetItemTransform {
        studio_id: StudioId,
        item_id: ItemId,
        old_transform: Transform2D,
        new_transform: Transform2D,
    },
    SetItemVisibility {
        studio_id: StudioId,
        item_id: ItemId,
        old_visible: bool,
        new_visible: bool,
    },
    SetItemLocked {
        studio_id: StudioId,
        item_id: ItemId,
        old_locked: bool,
        new_locked: bool,
    },
    ReorderItem {
        studio_id: StudioId,
        old_index: usize,
        new_index: usize,
    },
    RescaleCanvas {
        old_w: u32,
        old_h: u32,
        new_w: u32,
        new_h: u32,
        policy: RescalePolicy,
        old_transforms: Vec<(StudioId, ItemId, Transform2D)>,
    },
    Batch {
        label: String,
        commands: Vec<UndoCommand>,
    },
}

impl UndoCommand {
    pub fn label(&self) -> &str {
        match self {
            Self::AddStudio { .. } => "Add Studio",
            Self::RemoveStudio { .. } => "Remove Studio",
            Self::RenameStudio { .. } => "Rename Studio",
            Self::AddItem { .. } => "Add Item",
            Self::RemoveItem { .. } => "Remove Item",
            Self::SetItemTransform { .. } => "Transform Item",
            Self::SetItemVisibility { .. } => "Toggle Item Visibility",
            Self::SetItemLocked { .. } => "Toggle Item Lock",
            Self::ReorderItem { .. } => "Reorder Item",
            Self::RescaleCanvas { .. } => "Rescale Canvas",
            Self::Batch { label, .. } => label.as_str(),
        }
    }

    fn apply(&self, col: &mut SceneCollection) -> Result<(), SceneError> {
        match self {
            Self::AddStudio { studio } => {
                col.studios.push(studio.clone());
                col.validate_acyclic()
            }
            Self::RemoveStudio { studio, .. } => {
                let pos = col
                    .studios
                    .iter()
                    .position(|s| s.id == studio.id)
                    .ok_or(SceneError::StudioNotFound(studio.id))?;
                col.studios.remove(pos);
                Ok(())
            }
            Self::RenameStudio {
                studio_id,
                new_name,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                st.name = new_name.clone();
                Ok(())
            }
            Self::AddItem {
                studio_id,
                item,
                index,
            } => {
                let studio_idx = col
                    .studios
                    .iter()
                    .position(|s| s.id == *studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let needs_check = col.sources.get(&item.source_id).is_some_and(|src| {
                    matches!(
                        src.kind,
                        SourceKind::NestedStudio { .. } | SourceKind::Group { .. }
                    )
                });
                if needs_check {
                    col.check_studio_edge_acyclic(*studio_id, item.source_id)?;
                }
                let st = &mut col.studios[studio_idx];
                let idx = (*index).min(st.items.len());
                st.items.insert(idx, item.clone());
                Ok(())
            }
            Self::RemoveItem {
                studio_id, index, ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                if *index >= st.items.len() {
                    return Err(SceneError::IndexOutOfBounds);
                }
                st.items.remove(*index);
                Ok(())
            }
            Self::SetItemTransform {
                studio_id,
                item_id,
                new_transform,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let it = st
                    .items
                    .iter_mut()
                    .find(|i| i.id == *item_id)
                    .ok_or(SceneError::ItemNotFound(*item_id))?;
                it.transform = *new_transform;
                Ok(())
            }
            Self::SetItemVisibility {
                studio_id,
                item_id,
                new_visible,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let it = st
                    .items
                    .iter_mut()
                    .find(|i| i.id == *item_id)
                    .ok_or(SceneError::ItemNotFound(*item_id))?;
                it.visible = *new_visible;
                Ok(())
            }
            Self::SetItemLocked {
                studio_id,
                item_id,
                new_locked,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let it = st
                    .items
                    .iter_mut()
                    .find(|i| i.id == *item_id)
                    .ok_or(SceneError::ItemNotFound(*item_id))?;
                it.locked = *new_locked;
                Ok(())
            }
            Self::ReorderItem {
                studio_id,
                old_index,
                new_index,
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                if *old_index >= st.items.len() || *new_index >= st.items.len() {
                    return Err(SceneError::IndexOutOfBounds);
                }
                let item = st.items.remove(*old_index);
                st.items.insert(*new_index, item);
                Ok(())
            }
            Self::RescaleCanvas {
                new_w,
                new_h,
                policy,
                ..
            } => col.rescale_canvas(*new_w, *new_h, *policy),
            Self::Batch { commands, .. } => {
                for c in commands {
                    c.apply(col)?;
                }
                Ok(())
            }
        }
    }

    fn revert(&self, col: &mut SceneCollection) -> Result<(), SceneError> {
        match self {
            Self::AddStudio { studio } => {
                let pos = col
                    .studios
                    .iter()
                    .position(|s| s.id == studio.id)
                    .ok_or(SceneError::StudioNotFound(studio.id))?;
                col.studios.remove(pos);
                Ok(())
            }
            Self::RemoveStudio { studio, index } => {
                let idx = (*index).min(col.studios.len());
                col.studios.insert(idx, studio.clone());
                col.validate_acyclic()
            }
            Self::RenameStudio {
                studio_id,
                old_name,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                st.name = old_name.clone();
                Ok(())
            }
            Self::AddItem {
                studio_id, index, ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                if *index >= st.items.len() {
                    return Err(SceneError::IndexOutOfBounds);
                }
                st.items.remove(*index);
                Ok(())
            }
            Self::RemoveItem {
                studio_id,
                item,
                index,
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let idx = (*index).min(st.items.len());
                st.items.insert(idx, item.clone());
                Ok(())
            }
            Self::SetItemTransform {
                studio_id,
                item_id,
                old_transform,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let it = st
                    .items
                    .iter_mut()
                    .find(|i| i.id == *item_id)
                    .ok_or(SceneError::ItemNotFound(*item_id))?;
                it.transform = *old_transform;
                Ok(())
            }
            Self::SetItemVisibility {
                studio_id,
                item_id,
                old_visible,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let it = st
                    .items
                    .iter_mut()
                    .find(|i| i.id == *item_id)
                    .ok_or(SceneError::ItemNotFound(*item_id))?;
                it.visible = *old_visible;
                Ok(())
            }
            Self::SetItemLocked {
                studio_id,
                item_id,
                old_locked,
                ..
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                let it = st
                    .items
                    .iter_mut()
                    .find(|i| i.id == *item_id)
                    .ok_or(SceneError::ItemNotFound(*item_id))?;
                it.locked = *old_locked;
                Ok(())
            }
            Self::ReorderItem {
                studio_id,
                old_index,
                new_index,
            } => {
                let st = col
                    .studio_mut(*studio_id)
                    .ok_or(SceneError::StudioNotFound(*studio_id))?;
                if *old_index >= st.items.len() || *new_index >= st.items.len() {
                    return Err(SceneError::IndexOutOfBounds);
                }
                let item = st.items.remove(*new_index);
                st.items.insert(*old_index, item);
                Ok(())
            }
            Self::RescaleCanvas {
                old_w,
                old_h,
                old_transforms,
                ..
            } => {
                col.base_width = *old_w;
                col.base_height = *old_h;
                if old_transforms.len() <= 16 {
                    let mut cached_studio: Option<(StudioId, usize)> = None;
                    for &(sid, iid, tr) in old_transforms {
                        let s_idx = match cached_studio {
                            Some((csid, idx)) if csid == sid => Some(idx),
                            _ => {
                                let found = col.studios.iter().position(|s| s.id == sid);
                                if let Some(idx) = found {
                                    cached_studio = Some((sid, idx));
                                }
                                found
                            }
                        };
                        if let Some(idx) = s_idx {
                            if let Some(it) = col.studios[idx].items.iter_mut().find(|i| i.id == iid)
                            {
                                it.transform = tr;
                            }
                        }
                    }
                } else {
                    // Build sorted transform map once for O((T + I) log T) revert across huge scenes.
                    let mut sorted: Vec<(StudioId, ItemId, Transform2D)> =
                        old_transforms.clone();
                    sorted.sort_unstable_by_key(|&(sid, iid, _)| (sid, iid));
                    for st in &mut col.studios {
                        let sid = st.id;
                        let start = sorted.partition_point(|&(s, _, _)| s < sid);
                        if start >= sorted.len() || sorted[start].0 != sid {
                            continue;
                        }
                        let mut end = start + 1;
                        while end < sorted.len() && sorted[end].0 == sid {
                            end += 1;
                        }
                        let slice = &sorted[start..end];
                        for it in &mut st.items {
                            if let Ok(pos) = slice.binary_search_by_key(&it.id, |&(_, iid, _)| iid)
                            {
                                it.transform = slice[pos].2;
                            }
                        }
                    }
                }
                Ok(())
            }
            Self::Batch { commands, .. } => {
                for c in commands.iter().rev() {
                    c.revert(col)?;
                }
                Ok(())
            }
        }
    }
}

/// Bounded reversible command history for [`SceneCollection`].
#[derive(Clone, Debug)]
pub struct UndoStack {
    undo_stack: VecDeque<UndoCommand>,
    redo_stack: Vec<UndoCommand>,
    pub max_depth: usize,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new(256)
    }
}

impl UndoStack {
    pub fn new(max_depth: usize) -> Self {
        Self {
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            max_depth: max_depth.max(1),
        }
    }

    pub fn execute(
        &mut self,
        col: &mut SceneCollection,
        cmd: UndoCommand,
    ) -> Result<(), SceneError> {
        cmd.apply(col)?;
        self.redo_stack.clear();
        while self.undo_stack.len() >= self.max_depth {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(cmd);
        Ok(())
    }

    pub fn undo(&mut self, col: &mut SceneCollection) -> Result<Option<String>, SceneError> {
        let Some(cmd) = self.undo_stack.pop_back() else {
            return Ok(None);
        };
        let label = String::from(cmd.label());
        cmd.revert(col)?;
        self.redo_stack.push(cmd);
        Ok(Some(label))
    }

    pub fn redo(&mut self, col: &mut SceneCollection) -> Result<Option<String>, SceneError> {
        let Some(cmd) = self.redo_stack.pop() else {
            return Ok(None);
        };
        let label = String::from(cmd.label());
        cmd.apply(col)?;
        self.undo_stack.push_back(cmd);
        Ok(Some(label))
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}

/// Video color space configuration in a [`Profile`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorSpaceProfile {
    #[default]
    Rec709,
    Rec2020Pq,
    Rec2020Hlg,
    Srgb,
}

/// Video signal luminance range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorRange {
    #[default]
    Limited,
    Full,
}

/// Persistent technical encoding, video, and audio settings profile.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub name: String,
    pub base_width: u32,
    pub base_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub color_space: ColorSpaceProfile,
    pub color_range: ColorRange,
    pub default_scaler: Scaler,
    pub sample_rate_hz: u32,
    pub channel_layout: ChannelLayout,
    pub monitoring_device: String,
    pub video_bitrate_kbps: u32,
    pub audio_bitrate_kbps: u32,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            name: String::from("Default"),
            base_width: 1920,
            base_height: 1080,
            output_width: 1920,
            output_height: 1080,
            fps_num: 60,
            fps_den: 1,
            color_space: ColorSpaceProfile::Rec709,
            color_range: ColorRange::Limited,
            default_scaler: Scaler::Auto,
            sample_rate_hz: 48_000,
            channel_layout: ChannelLayout::Stereo,
            monitoring_device: String::from("default"),
            video_bitrate_kbps: 6000,
            audio_bitrate_kbps: 160,
        }
    }
}

impl Profile {
    /// Deterministic TOML-like serialization of this [`Profile`].
    pub fn to_text(&self) -> String {
        let mut out = String::with_capacity(384);
        out.push_str("[profile]\nname = ");
        push_quoted_str(&mut out, &self.name);
        let _ = writeln!(
            out,
            "\nbase_width = {}\nbase_height = {}\noutput_width = {}\noutput_height = {}\nfps_num = {}\nfps_den = {}\ncolor_space = {:?}\ncolor_range = {:?}\ndefault_scaler = {:?}\nsample_rate_hz = {}\nchannel_layout = {:?}",
            self.base_width,
            self.base_height,
            self.output_width,
            self.output_height,
            self.fps_num,
            self.fps_den,
            self.color_space,
            self.color_range,
            self.default_scaler,
            self.sample_rate_hz,
            self.channel_layout
        );
        out.push_str("monitoring_device = ");
        push_quoted_str(&mut out, &self.monitoring_device);
        let _ = writeln!(
            out,
            "\nvideo_bitrate_kbps = {}\naudio_bitrate_kbps = {}",
            self.video_bitrate_kbps, self.audio_bitrate_kbps
        );
        out
    }

    pub fn from_text(text: &str) -> Result<Self, SceneError> {
        let mut p = Self::default();
        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
                continue;
            }
            let Some((k, v)) = parse_kv(line) else {
                return Err(SceneError::ParseError {
                    line: line_no,
                    message: String::from("expected key = value"),
                });
            };
            match k {
                "name" => p.name = unquote_str(v, line_no)?,
                "base_width" => p.base_width = parse_u32(v, line_no)?,
                "base_height" => p.base_height = parse_u32(v, line_no)?,
                "output_width" => p.output_width = parse_u32(v, line_no)?,
                "output_height" => p.output_height = parse_u32(v, line_no)?,
                "fps_num" => p.fps_num = parse_u32(v, line_no)?,
                "fps_den" => p.fps_den = parse_u32(v, line_no)?,
                "color_space" => {
                    p.color_space = match v {
                        "Rec709" => ColorSpaceProfile::Rec709,
                        "Rec2020Pq" => ColorSpaceProfile::Rec2020Pq,
                        "Rec2020Hlg" => ColorSpaceProfile::Rec2020Hlg,
                        "Srgb" => ColorSpaceProfile::Srgb,
                        _ => ColorSpaceProfile::Rec709,
                    };
                }
                "color_range" => {
                    p.color_range = match v {
                        "Full" => ColorRange::Full,
                        _ => ColorRange::Limited,
                    };
                }
                "default_scaler" => p.default_scaler = parse_scaler(v),
                "sample_rate_hz" => p.sample_rate_hz = parse_u32(v, line_no)?,
                "channel_layout" => {
                    p.channel_layout = match v {
                        "Mono" => ChannelLayout::Mono,
                        "Surround5_1" => ChannelLayout::Surround5_1,
                        "Surround7_1" => ChannelLayout::Surround7_1,
                        _ => ChannelLayout::Stereo,
                    };
                }
                "monitoring_device" => p.monitoring_device = unquote_str(v, line_no)?,
                "video_bitrate_kbps" => p.video_bitrate_kbps = parse_u32(v, line_no)?,
                "audio_bitrate_kbps" => p.audio_bitrate_kbps = parse_u32(v, line_no)?,
                _ => {}
            }
        }
        Ok(p)
    }
}

/// Safe-mode feature isolation flags activated after an unclean shutdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SafeModeFlags {
    pub safe_mode: bool,
    pub disable_third_party_plugins: bool,
    pub disable_browser_sources: bool,
    pub disable_virtual_cam: bool,
}

impl SafeModeFlags {
    pub const fn normal() -> Self {
        Self {
            safe_mode: false,
            disable_third_party_plugins: false,
            disable_browser_sources: false,
            disable_virtual_cam: false,
        }
    }

    pub const fn safe_defaults() -> Self {
        Self {
            safe_mode: true,
            disable_third_party_plugins: true,
            disable_browser_sources: true,
            disable_virtual_cam: true,
        }
    }
}

/// Crash-Guard startup inspection outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CrashRecoveryDecision {
    CleanStart(SafeModeFlags),
    UncleanShutdownDetected {
        previous_session_id: String,
        recommended: SafeModeFlags,
    },
}

/// Crash-Guard sentinel marker generator and startup recovery evaluator.
pub struct CrashGuard;

impl CrashGuard {
    /// Produces sentinel file content marking a live active session (`clean_exit = false`).
    pub fn begin_session(
        session_id: &str,
        started_us: u64,
        collection: &str,
        profile: &str,
    ) -> String {
        format!(
            "[crash_guard]\nsession_id = {}\nclean_exit = false\nstarted_us = {}\ncollection = {}\nprofile = {}\n",
            quote_str(session_id),
            started_us,
            quote_str(collection),
            quote_str(profile)
        )
    }

    /// Produces sentinel file content marking a normal clean exit (`clean_exit = true`).
    pub fn mark_clean_exit(session_id: &str, ended_us: u64) -> String {
        format!(
            "[crash_guard]\nsession_id = {}\nclean_exit = true\nended_us = {}\n",
            quote_str(session_id),
            ended_us
        )
    }

    /// Evaluates sentinel marker content on startup. Missing or `clean_exit = true` -> CleanStart;
    /// `clean_exit = false` or corrupt marker -> `UncleanShutdownDetected` recommending `SafeMode`.
    pub fn evaluate_marker(marker_text: Option<&str>) -> CrashRecoveryDecision {
        let Some(text) = marker_text else {
            return CrashRecoveryDecision::CleanStart(SafeModeFlags::normal());
        };
        let mut session_id = String::from("unknown");
        let mut clean_exit = None;

        for line in text.lines() {
            let trimmed = line.trim();
            if let Some((k, v)) = parse_kv(trimmed) {
                match k {
                    "session_id" => {
                        if let Ok(s) = unquote_str(v, 1) {
                            session_id = s;
                        }
                    }
                    "clean_exit" => {
                        clean_exit = match v {
                            "true" => Some(true),
                            "false" => Some(false),
                            _ => None,
                        };
                    }
                    _ => {}
                }
            }
        }

        match clean_exit {
            Some(true) => CrashRecoveryDecision::CleanStart(SafeModeFlags::normal()),
            _ => CrashRecoveryDecision::UncleanShutdownDetected {
                previous_session_id: session_id,
                recommended: SafeModeFlags::safe_defaults(),
            },
        }
    }
}

/// Compact O(log S) lookup index over `SceneCollection::studios` (zero allocation when sorted).
enum StudioIndex {
    SortedDirect,
    Mapped(Vec<(StudioId, usize)>),
}

impl StudioIndex {
    fn build(studios: &[Studio]) -> Self {
        let mut is_sorted = true;
        for i in 1..studios.len() {
            if studios[i - 1].id >= studios[i].id {
                is_sorted = false;
                break;
            }
        }
        if is_sorted {
            Self::SortedDirect
        } else {
            let mut pairs: Vec<(StudioId, usize)> = studios
                .iter()
                .enumerate()
                .map(|(i, s)| (s.id, i))
                .collect();
            pairs.sort_unstable_by_key(|&(id, _)| id);
            Self::Mapped(pairs)
        }
    }

    #[inline]
    fn get(&self, studios: &[Studio], id: StudioId) -> Option<usize> {
        match self {
            Self::SortedDirect => studios.binary_search_by_key(&id, |s| s.id).ok(),
            Self::Mapped(pairs) => pairs
                .binary_search_by_key(&id, |&(sid, _)| sid)
                .ok()
                .map(|pos| pairs[pos].1),
        }
    }
}

/// Renders a studio (including cycle-guarded nested studios and 16k groups) to a [`FrameBuffer`].
pub fn render_studio_frame(
    collection: &SceneCollection,
    studio_id: StudioId,
    width: u32,
    height: u32,
    raw_sources: &BTreeMap<SourceId, FrameBuffer>,
    filter_contexts: &mut BTreeMap<SourceId, FilterContext>,
    ai_inputs: &BTreeMap<SourceId, Vec<f32>>,
) -> Result<FrameBuffer, SceneError> {
    collection.validate_acyclic()?;
    let studio_lut = StudioIndex::build(&collection.studios);
    render_studio_recursive(
        collection,
        &studio_lut,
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
    studio_lut: &StudioIndex,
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
    let s_idx = studio_lut
        .get(&collection.studios, studio_id)
        .ok_or(SceneError::StudioNotFound(studio_id))?;
    let studio = &collection.studios[s_idx];
    render_items_onto_canvas(
        collection,
        studio_lut,
        studio_id,
        &studio.items,
        width,
        height,
        raw_sources,
        filter_contexts,
        ai_inputs,
        depth,
    )
}

/// Draws a uniform `ColorSolid` directly onto `canvas` without allocating a temporary `width x height` `FrameBuffer`.
fn draw_solid_layer_direct(canvas: &mut FrameBuffer, item: &SceneItem, rgba: LinearRgba) {
    let res = item
        .transform
        .resolve(canvas.width as f32, canvas.height as f32);
    if res.cropped_size[0] <= 0.0 || res.cropped_size[1] <= 0.0 {
        return;
    }
    if absf(res.effective_scale[0]) < 1e-6 || absf(res.effective_scale[1]) < 1e-6 {
        return;
    }

    // Match exact `sample_linear` output on a uniform `FrameBuffer::filled(_, _, rgba)`:
    // `Point` returns `rgba` verbatim, whereas filtering scalers premultiply via `clamp01(a)`.
    let effective_scaler = match item.scaler {
        Scaler::Auto => resolve_auto_scaler(res.effective_scale[0], res.effective_scale[1]),
        other => other,
    };
    let solid = match effective_scaler {
        Scaler::Point => rgba,
        _ => {
            let a = clamp01(rgba[3]);
            if a <= 1e-6 {
                [0.0, 0.0, 0.0, 0.0]
            } else {
                [rgba[0].max(0.0), rgba[1].max(0.0), rgba[2].max(0.0), a]
            }
        }
    };
    let sa = clamp01(solid[3] * clamp01(item.opacity));
    if sa <= 1e-6 {
        return;
    }

    let min_x = floorf(res.aabb.x).max(0.0) as u32;
    let min_y = floorf(res.aabb.y).max(0.0) as u32;
    let max_x = floorf(res.aabb.right() + 1.0).min(canvas.width as f32) as u32;
    let max_y = floorf(res.aabb.bottom() + 1.0).min(canvas.height as f32) as u32;
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let anc = item.transform.anchor.normalized();
    let ax = anc[0] * res.box_size[0];
    let ay = anc[1] * res.box_size[1];
    let cw = res.cropped_size[0];
    let ch = res.cropped_size[1];
    let inv_sx = absf(1.0 / res.effective_scale[0]);
    let inv_sy = absf(1.0 / res.effective_scale[1]);
    let opaque_normal_linear = sa >= 1.0
        && item.blend_mode == BlendMode::Normal
        && item.opacity_space == MixColorSpace::Linear;
    let opaque_fill = [solid[0].max(0.0), solid[1].max(0.0), solid[2].max(0.0), 1.0];
    let w = canvas.width as usize;

    if absf(item.transform.rot_deg) < 1e-6 {
        // Compute exact axis-aligned [x0..x1) and [y0..y1) pixel bounds.
        let mut x0 = max_x;
        let mut x1 = min_x;
        for x in min_x..max_x {
            let bx = (x as f32 + 0.5) - item.transform.pos[0] + ax;
            if res.clip_to_box && (bx < 0.0 || bx >= res.box_size[0]) {
                continue;
            }
            let lx = (bx - res.inner_offset[0]) * inv_sx;
            if lx >= 0.0 && lx < cw {
                if x < x0 {
                    x0 = x;
                }
                x1 = x + 1;
            }
        }
        if x0 >= x1 {
            return;
        }
        let mut y0 = max_y;
        let mut y1 = min_y;
        for y in min_y..max_y {
            let by = (y as f32 + 0.5) - item.transform.pos[1] + ay;
            if res.clip_to_box && (by < 0.0 || by >= res.box_size[1]) {
                continue;
            }
            let ly = (by - res.inner_offset[1]) * inv_sy;
            if ly >= 0.0 && ly < ch {
                if y < y0 {
                    y0 = y;
                }
                y1 = y + 1;
            }
        }
        if y0 >= y1 {
            return;
        }

        let ux0 = x0 as usize;
        let ux1 = x1 as usize;
        if opaque_normal_linear {
            if ux0 == 0 && ux1 == w && y0 == 0 && y1 == canvas.height {
                canvas.pixels.fill(opaque_fill);
            } else {
                for y in y0 as usize..y1 as usize {
                    canvas.pixels[y * w + ux0..y * w + ux1].fill(opaque_fill);
                }
            }
        } else {
            for y in y0 as usize..y1 as usize {
                let row = &mut canvas.pixels[y * w + ux0..y * w + ux1];
                for px in row {
                    *px = blend_pixel(*px, solid, item.blend_mode, item.opacity, item.opacity_space);
                }
            }
        }
        return;
    }

    // Rotated solid layer: exact coverage test without allocating a full FrameBuffer.
    let rad = item.transform.rot_deg * (core::f32::consts::PI / 180.0);
    let c = cosf(rad);
    let s = sinf(rad);
    for y in min_y..max_y {
        let py = y as f32 + 0.5 - item.transform.pos[1];
        let row_off = y as usize * w;
        for x in min_x..max_x {
            let px = x as f32 + 0.5 - item.transform.pos[0];
            let bx = px * c + py * s + ax;
            let by = -px * s + py * c + ay;
            if res.clip_to_box
                && (bx < 0.0 || bx >= res.box_size[0] || by < 0.0 || by >= res.box_size[1])
            {
                continue;
            }
            let lx = (bx - res.inner_offset[0]) * inv_sx;
            let ly = (by - res.inner_offset[1]) * inv_sy;
            if lx < 0.0 || lx >= cw || ly < 0.0 || ly >= ch {
                continue;
            }
            let dst = &mut canvas.pixels[row_off + x as usize];
            if opaque_normal_linear {
                *dst = opaque_fill;
            } else {
                *dst = blend_pixel(*dst, solid, item.blend_mode, item.opacity, item.opacity_space);
            }
        }
    }
}

enum FrameRef<'a> {
    Borrowed(&'a FrameBuffer),
    Owned(FrameBuffer),
}

impl FrameRef<'_> {
    #[inline]
    fn as_ref(&self) -> &FrameBuffer {
        match self {
            Self::Borrowed(fb) => fb,
            Self::Owned(fb) => fb,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_items_onto_canvas(
    collection: &SceneCollection,
    studio_lut: &StudioIndex,
    owner_studio: StudioId,
    items: &[SceneItem],
    width: u32,
    height: u32,
    raw_sources: &BTreeMap<SourceId, FrameBuffer>,
    filter_contexts: &mut BTreeMap<SourceId, FilterContext>,
    ai_inputs: &BTreeMap<SourceId, Vec<f32>>,
    depth: usize,
) -> Result<FrameBuffer, SceneError> {
    if depth > 32 {
        return Err(SceneError::CycleDetected {
            from: owner_studio,
            to: owner_studio,
        });
    }
    let mut canvas = FrameBuffer::new(width, height).map_err(|_| SceneError::InvalidDimensions {
        width,
        height,
    })?;
    let compositor = Compositor::new([0.0, 0.0, 0.0, 0.0]);

    for item in items {
        if !item.visible || !(item.opacity > 0.0) {
            continue;
        }
        let Some(src) = collection.sources.get(&item.source_id) else {
            continue;
        };
        let has_enabled_filters = src.filters.entries.iter().any(|e| e.enabled);

        // Zero-allocation fast path for unfiltered ColorSolid layers.
        if !has_enabled_filters {
            if let SourceKind::ColorSolid { rgba } = &src.kind {
                draw_solid_layer_direct(&mut canvas, item, *rgba);
                continue;
            }
        }

        let base_frame = match &src.kind {
            SourceKind::ColorSolid { rgba } => FrameRef::Owned(
                FrameBuffer::filled(width, height, *rgba)
                    .map_err(|_| SceneError::InvalidDimensions { width, height })?,
            ),
            SourceKind::NestedStudio { studio_id: child } => FrameRef::Owned(
                render_studio_recursive(
                    collection,
                    studio_lut,
                    *child,
                    width,
                    height,
                    raw_sources,
                    filter_contexts,
                    ai_inputs,
                    depth + 1,
                )?,
            ),
            SourceKind::Group {
                width: gw,
                height: gh,
                items: sub_items,
                ..
            } => FrameRef::Owned(render_items_onto_canvas(
                collection,
                studio_lut,
                owner_studio,
                sub_items,
                *gw,
                *gh,
                raw_sources,
                filter_contexts,
                ai_inputs,
                depth + 1,
            )?),
            _ => match raw_sources.get(&src.id) {
                Some(fb) => FrameRef::Borrowed(fb),
                None => continue,
            },
        };

        let filtered = if !has_enabled_filters {
            base_frame
        } else {
            let ctx = filter_contexts
                .entry(src.id)
                .or_insert_with(FilterContext::new);
            let ai_in = match ai_inputs.get(&src.id) {
                Some(mask) => AiMatteInput::Success(mask.as_slice()),
                None => AiMatteInput::Unavailable,
            };
            match process_filter_chain(
                &src.filters,
                base_frame.as_ref(),
                ctx,
                ai_in,
                Some(&canvas),
            ) {
                Ok(out) => FrameRef::Owned(out),
                Err(_) => base_frame,
            }
        };

        compositor.draw_layer(
            &mut canvas,
            &CompositorLayer {
                frame: filtered.as_ref(),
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

// ---------- Deterministic TOML-like Serialization Helpers ----------

fn push_quoted_str(out: &mut String, s: &str) {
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
}

fn quote_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_quoted_str(&mut out, s);
    out
}

fn unquote_str(s: &str, line: usize) -> Result<String, SceneError> {
    let s = s.trim();
    if !(s.starts_with('"') && s.ends_with('"') && s.len() >= 2) {
        return Err(SceneError::ParseError {
            line,
            message: String::from("expected quoted string"),
        });
    }
    let inner = &s[1..s.len() - 1];
    if !inner.contains('\\') {
        return Ok(String::from(inner));
    }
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

fn parse_kv(line: &str) -> Option<(&str, &str)> {
    let idx = line.find('=')?;
    let k = line[..idx].trim();
    let v = line[idx + 1..].trim();
    Some((k, v))
}

#[inline]
fn kv_get<'a>(kvs: &[(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    // Reverse scan gives exact last-write-wins semantics matching BTreeMap::insert.
    kvs.iter().rev().find(|&&(k, _)| k == key).map(|&(_, v)| v)
}

fn parse_u32(s: &str, line: usize) -> Result<u32, SceneError> {
    s.trim().parse().map_err(|_| SceneError::ParseError {
        line,
        message: format!("invalid u32: {s}"),
    })
}

fn parse_i32(s: &str, line: usize) -> Result<i32, SceneError> {
    s.trim().parse().map_err(|_| SceneError::ParseError {
        line,
        message: format!("invalid i32: {s}"),
    })
}

fn parse_u64(s: &str, line: usize) -> Result<u64, SceneError> {
    s.trim().parse().map_err(|_| SceneError::ParseError {
        line,
        message: format!("invalid u64: {s}"),
    })
}

fn parse_u16(s: &str, line: usize) -> Result<u16, SceneError> {
    s.trim().parse().map_err(|_| SceneError::ParseError {
        line,
        message: format!("invalid u16: {s}"),
    })
}

fn parse_f32(s: &str, line: usize) -> Result<f32, SceneError> {
    s.trim().parse().map_err(|_| SceneError::ParseError {
        line,
        message: format!("invalid f32: {s}"),
    })
}

fn parse_bool(s: &str, line: usize) -> Result<bool, SceneError> {
    match s.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(SceneError::ParseError {
            line,
            message: format!("invalid bool: {s}"),
        }),
    }
}

#[inline]
fn write_f32(v: f32, out: &mut String) {
    if v.is_finite() {
        let _ = write!(out, "{v:?}");
    } else {
        out.push_str("0.0");
    }
}

#[inline]
fn write_rgba(c: LinearRgba, out: &mut String) {
    out.push('[');
    write_f32(c[0], out);
    out.push_str(", ");
    write_f32(c[1], out);
    out.push_str(", ");
    write_f32(c[2], out);
    out.push_str(", ");
    write_f32(c[3], out);
    out.push(']');
}

fn parse_rgba(s: &str, line: usize) -> Result<LinearRgba, SceneError> {
    let trimmed = s.trim().trim_start_matches('[').trim_end_matches(']');
    let mut it = trimmed.split(',');
    let (Some(p0), Some(p1), Some(p2), Some(p3), None) =
        (it.next(), it.next(), it.next(), it.next(), it.next())
    else {
        return Err(SceneError::ParseError {
            line,
            message: format!("expected 4 floats in rgba: {s}"),
        });
    };
    Ok([
        parse_f32(p0, line)?,
        parse_f32(p1, line)?,
        parse_f32(p2, line)?,
        parse_f32(p3, line)?,
    ])
}

fn write_str_list(items: &[String], out: &mut String) {
    out.push('[');
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_quoted_str(out, s);
    }
    out.push(']');
}

fn parse_str_list(s: &str, line: usize) -> Result<Vec<String>, SceneError> {
    let inner = s.trim().trim_start_matches('[').trim_end_matches(']').trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut res = Vec::new();
    let mut in_quotes = false;
    let mut esc = false;
    let mut start = 0_usize;
    for (idx, ch) in inner.char_indices() {
        if in_quotes {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_quotes = false;
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            let trimmed = inner[start..idx].trim();
            if !trimmed.is_empty() {
                res.push(unquote_str(trimmed, line)?);
            }
            start = idx + 1;
        }
    }
    let trimmed = inner[start..].trim();
    if !trimmed.is_empty() {
        res.push(unquote_str(trimmed, line)?);
    }
    Ok(res)
}

fn serialize_source_kind(kind: &SourceKind, out: &mut String) {
    match kind {
        SourceKind::Display {
            display_id,
            show_cursor,
        } => {
            let _ = writeln!(
                out,
                "kind = \"Display\"\ndisplay_id = {display_id}\nshow_cursor = {show_cursor}"
            );
        }
        SourceKind::SilkWindow {
            frame_id,
            follow_focused,
            hide_self,
        } => {
            let _ = writeln!(
                out,
                "kind = \"SilkWindow\"\nframe_id = {frame_id}\nfollow_focused = {follow_focused}\nhide_self = {hide_self}"
            );
        }
        SourceKind::DisplayRegion { x, y, w, h } => {
            let _ = writeln!(
                out,
                "kind = \"DisplayRegion\"\nx = {x}\ny = {y}\nw = {w}\nh = {h}"
            );
        }
        SourceKind::UvcCamera {
            device_id,
            pixel_fmt,
            range_auto,
        } => {
            out.push_str("kind = \"UvcCamera\"\ndevice_id = ");
            push_quoted_str(out, device_id);
            let _ = writeln!(out, "\npixel_fmt = {:?}\nrange_auto = {range_auto}", pixel_fmt);
        }
        SourceKind::PhoneStream {
            protocol,
            port,
            passphrase_or_key,
            hookup_device,
        } => {
            let _ = writeln!(
                out,
                "kind = \"PhoneStream\"\nprotocol = {:?}\nport = {port}",
                protocol
            );
            out.push_str("passphrase_or_key = ");
            push_quoted_str(out, passphrase_or_key);
            out.push_str("\nhookup_device = ");
            push_quoted_str(out, hookup_device);
            out.push('\n');
        }
        SourceKind::MediaFile {
            path,
            speed_025_to_4x,
            pitch_preserve,
            loop_mode,
            alpha,
        } => {
            out.push_str("kind = \"MediaFile\"\npath = ");
            push_quoted_str(out, path);
            out.push_str("\nspeed_025_to_4x = ");
            write_f32(*speed_025_to_4x, out);
            let _ = writeln!(
                out,
                "\npitch_preserve = {pitch_preserve}\nloop_mode = {:?}\nalpha = {alpha}",
                loop_mode
            );
        }
        SourceKind::Browser {
            url,
            width,
            height,
            custom_css,
            shutdown_when_hidden,
            private_audio,
        } => {
            out.push_str("kind = \"Browser\"\nurl = ");
            push_quoted_str(out, url);
            let _ = writeln!(out, "\nwidth = {width}\nheight = {height}");
            out.push_str("custom_css = ");
            push_quoted_str(out, custom_css);
            let _ = writeln!(
                out,
                "\nshutdown_when_hidden = {shutdown_when_hidden}\nprivate_audio = {private_audio}"
            );
        }
        SourceKind::PresentationDeck {
            path,
            slide_idx,
            build_step,
        } => {
            out.push_str("kind = \"PresentationDeck\"\npath = ");
            push_quoted_str(out, path);
            let _ = writeln!(out, "\nslide_idx = {slide_idx}\nbuild_step = {build_step}");
        }
        SourceKind::ImageSlideshow {
            paths,
            interval_ms,
            shuffle,
        } => {
            out.push_str("kind = \"ImageSlideshow\"\npaths = ");
            write_str_list(paths, out);
            let _ = writeln!(out, "\ninterval_ms = {interval_ms}\nshuffle = {shuffle}");
        }
        SourceKind::RichText {
            content,
            font_px,
            color,
            outline,
            shadow,
            tail_lines,
        } => {
            out.push_str("kind = \"RichText\"\ncontent = ");
            push_quoted_str(out, content);
            out.push_str("\nfont_px = ");
            write_f32(*font_px, out);
            out.push_str("\ncolor = ");
            write_rgba(*color, out);
            out.push('\n');
            if let Some(ol) = outline {
                out.push_str("outline = ");
                write_f32(ol.width_px, out);
                out.push('|');
                write_rgba(ol.color, out);
                out.push('\n');
            }
            if let Some(sh) = shadow {
                out.push_str("shadow = ");
                write_f32(sh.offset_x, out);
                out.push('|');
                write_f32(sh.offset_y, out);
                out.push('|');
                write_f32(sh.blur_px, out);
                out.push('|');
                write_rgba(sh.color, out);
                out.push('\n');
            }
            if let Some(tl) = tail_lines {
                let _ = writeln!(out, "tail_lines = {tl}");
            }
        }
        SourceKind::ColorSolid { rgba } => {
            out.push_str("kind = \"ColorSolid\"\nrgba = ");
            write_rgba(*rgba, out);
            out.push('\n');
        }
        SourceKind::NestedStudio { studio_id } => {
            let _ = writeln!(
                out,
                "kind = \"NestedStudio\"\ntarget_studio_id = {}",
                studio_id.0
            );
        }
        SourceKind::Group {
            width,
            height,
            collapsed,
            ..
        } => {
            let _ = writeln!(
                out,
                "kind = \"Group\"\nwidth = {width}\nheight = {height}\ncollapsed = {collapsed}"
            );
        }
    }
}

fn deserialize_source_kind_kvs(
    kvs: &[(&str, &str)],
    line: usize,
) -> Result<SourceKind, SceneError> {
    let kind_raw = kv_get(kvs, "kind").ok_or_else(|| SceneError::ParseError {
        line,
        message: String::from("missing source kind"),
    })?;
    let kind = unquote_str(kind_raw, line)?;

    let get = |k: &str| -> Result<&str, SceneError> {
        kv_get(kvs, k).ok_or_else(|| SceneError::ParseError {
            line,
            message: format!("missing field {k}"),
        })
    };

    let mut sk = match kind.as_str() {
        "Display" => SourceKind::Display {
            display_id: parse_u32(get("display_id")?, line)?,
            show_cursor: parse_bool(get("show_cursor")?, line)?,
        },
        "SilkWindow" => SourceKind::SilkWindow {
            frame_id: parse_u64(get("frame_id")?, line)?,
            follow_focused: parse_bool(get("follow_focused")?, line)?,
            hide_self: parse_bool(get("hide_self")?, line)?,
        },
        "DisplayRegion" => SourceKind::DisplayRegion {
            x: parse_i32(get("x")?, line)?,
            y: parse_i32(get("y")?, line)?,
            w: parse_u32(get("w")?, line)?,
            h: parse_u32(get("h")?, line)?,
        },
        "UvcCamera" => SourceKind::UvcCamera {
            device_id: unquote_str(get("device_id")?, line)?,
            pixel_fmt: match get("pixel_fmt")? {
                "Yuy2" => UvcPixelFormat::Yuy2,
                "Nv12" => UvcPixelFormat::Nv12,
                "Mjpeg" => UvcPixelFormat::Mjpeg,
                "Rgba8" => UvcPixelFormat::Rgba8,
                "Bgr24" => UvcPixelFormat::Bgr24,
                "I420" => UvcPixelFormat::I420,
                _ => UvcPixelFormat::Auto,
            },
            range_auto: parse_bool(get("range_auto")?, line)?,
        },
        "PhoneStream" => SourceKind::PhoneStream {
            protocol: match get("protocol")? {
                "Rtmp" => PhoneProtocol::Rtmp,
                "WebRtc" => PhoneProtocol::WebRtc,
                "HookupDirect" => PhoneProtocol::HookupDirect,
                _ => PhoneProtocol::Srt,
            },
            port: parse_u16(get("port")?, line)?,
            passphrase_or_key: unquote_str(get("passphrase_or_key")?, line)?,
            hookup_device: unquote_str(get("hookup_device")?, line)?,
        },
        "MediaFile" => SourceKind::MediaFile {
            path: unquote_str(get("path")?, line)?,
            speed_025_to_4x: parse_f32(get("speed_025_to_4x")?, line)?,
            pitch_preserve: parse_bool(get("pitch_preserve")?, line)?,
            loop_mode: match get("loop_mode")? {
                "Once" => LoopMode::Once,
                "PingPong" => LoopMode::PingPong,
                _ => LoopMode::Loop,
            },
            alpha: parse_bool(get("alpha")?, line)?,
        },
        "Browser" => SourceKind::Browser {
            url: unquote_str(get("url")?, line)?,
            width: parse_u32(get("width")?, line)?,
            height: parse_u32(get("height")?, line)?,
            custom_css: unquote_str(get("custom_css")?, line)?,
            shutdown_when_hidden: parse_bool(get("shutdown_when_hidden")?, line)?,
            private_audio: parse_bool(get("private_audio")?, line)?,
        },
        "PresentationDeck" => SourceKind::PresentationDeck {
            path: unquote_str(get("path")?, line)?,
            slide_idx: parse_u32(get("slide_idx")?, line)?,
            build_step: parse_u32(get("build_step")?, line)?,
        },
        "ImageSlideshow" => SourceKind::ImageSlideshow {
            paths: parse_str_list(get("paths")?, line)?,
            interval_ms: parse_u32(get("interval_ms")?, line)?,
            shuffle: parse_bool(get("shuffle")?, line)?,
        },
        "RichText" => {
            let outline = if let Some(raw) = kv_get(kvs, "outline") {
                let mut it = raw.split('|');
                if let (Some(p0), Some(p1), None) = (it.next(), it.next(), it.next()) {
                    Some(TextOutline {
                        width_px: parse_f32(p0, line)?,
                        color: parse_rgba(p1, line)?,
                    })
                } else {
                    None
                }
            } else {
                None
            };
            let shadow = if let Some(raw) = kv_get(kvs, "shadow") {
                let mut it = raw.split('|');
                if let (Some(p0), Some(p1), Some(p2), Some(p3), None) =
                    (it.next(), it.next(), it.next(), it.next(), it.next())
                {
                    Some(TextShadow {
                        offset_x: parse_f32(p0, line)?,
                        offset_y: parse_f32(p1, line)?,
                        blur_px: parse_f32(p2, line)?,
                        color: parse_rgba(p3, line)?,
                    })
                } else {
                    None
                }
            } else {
                None
            };
            let tail_lines = match kv_get(kvs, "tail_lines") {
                Some(raw) => Some(parse_u32(raw, line)?),
                None => None,
            };
            SourceKind::RichText {
                content: unquote_str(get("content")?, line)?,
                font_px: parse_f32(get("font_px")?, line)?,
                color: parse_rgba(get("color")?, line)?,
                outline,
                shadow,
                tail_lines,
            }
        }
        "ColorSolid" => SourceKind::ColorSolid {
            rgba: parse_rgba(get("rgba")?, line)?,
        },
        "NestedStudio" => SourceKind::NestedStudio {
            studio_id: StudioId(parse_u64(get("target_studio_id")?, line)?),
        },
        "Group" => SourceKind::Group {
            width: parse_u32(get("width")?, line)?,
            height: parse_u32(get("height")?, line)?,
            collapsed: parse_bool(get("collapsed")?, line)?,
            items: Vec::new(),
        },
        other => {
            return Err(SceneError::ParseError {
                line,
                message: format!("unknown source kind: {other}"),
            })
        }
    };
    sk.validate()?;
    Ok(sk)
}

fn serialize_item(item: &SceneItem, out: &mut String) {
    let _ = writeln!(out, "id = {}\nsource_id = {}", item.id.0, item.source_id.0);
    out.push_str("name = ");
    push_quoted_str(out, &item.name);
    let _ = writeln!(out, "\nvisible = {}\nlocked = {}", item.visible, item.locked);
    out.push_str("pos = [");
    write_f32(item.transform.pos[0], out);
    out.push_str(", ");
    write_f32(item.transform.pos[1], out);
    out.push_str("]\nscale = [");
    write_f32(item.transform.scale[0], out);
    out.push_str(", ");
    write_f32(item.transform.scale[1], out);
    out.push_str("]\nrot_deg = ");
    write_f32(item.transform.rot_deg, out);
    out.push_str("\ncrop = [");
    write_f32(item.transform.crop.top, out);
    out.push_str(", ");
    write_f32(item.transform.crop.right, out);
    out.push_str(", ");
    write_f32(item.transform.crop.bottom, out);
    out.push_str(", ");
    write_f32(item.transform.crop.left, out);
    let _ = writeln!(
        out,
        "]\nflip_h = {}\nflip_v = {}\nbounds_mode = {:?}",
        item.transform.flip_h, item.transform.flip_v, item.transform.bounds_mode
    );
    out.push_str("bounds = [");
    write_f32(item.transform.bounds[0], out);
    out.push_str(", ");
    write_f32(item.transform.bounds[1], out);
    let _ = writeln!(out, "]\nblend_mode = {:?}", item.blend_mode);
    out.push_str("opacity = ");
    write_f32(item.opacity, out);
    let _ = writeln!(
        out,
        "\nopacity_space = {:?}\nscaler = {:?}",
        item.opacity_space, item.scaler
    );
}

fn deserialize_item_kvs(kvs: &[(&str, &str)], line: usize) -> Result<SceneItem, SceneError> {
    let mut id: Option<u64> = None;
    let mut source_id: Option<u64> = None;
    let mut name: Option<String> = None;
    let mut visible: Option<bool> = None;
    let mut locked: Option<bool> = None;
    let mut transform = Transform2D::default();
    let mut blend_mode = BlendMode::Normal;
    let mut opacity = 1.0_f32;
    let mut opacity_space = MixColorSpace::Linear;
    let mut scaler = Scaler::Auto;

    for &(k, v) in kvs {
        match k {
            "id" => id = Some(parse_u64(v, line)?),
            "source_id" => source_id = Some(parse_u64(v, line)?),
            "name" => name = Some(unquote_str(v, line)?),
            "visible" => visible = Some(parse_bool(v, line)?),
            "locked" => locked = Some(parse_bool(v, line)?),
            "pos" => transform.pos = parse_pair_f32(v, line)?,
            "scale" => transform.scale = parse_pair_f32(v, line)?,
            "rot_deg" => transform.rot_deg = parse_f32(v, line)?,
            "crop" => {
                let c = parse_rgba(v, line)?;
                transform.crop = CropRect {
                    top: c[0],
                    right: c[1],
                    bottom: c[2],
                    left: c[3],
                };
            }
            "flip_h" => transform.flip_h = parse_bool(v, line)?,
            "flip_v" => transform.flip_v = parse_bool(v, line)?,
            "bounds_mode" => {
                transform.bounds_mode = match v {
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
            "bounds" => transform.bounds = parse_pair_f32(v, line)?,
            "blend_mode" => {
                blend_mode = match v {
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
            "opacity" => opacity = parse_f32(v, line)?,
            "opacity_space" => {
                opacity_space = match v {
                    "Srgb" => MixColorSpace::Srgb,
                    _ => MixColorSpace::Linear,
                };
            }
            "scaler" => scaler = parse_scaler(v),
            _ => {}
        }
    }

    let missing = |field: &str| SceneError::ParseError {
        line,
        message: format!("missing item field {field}"),
    };
    let mut item = SceneItem::new(
        ItemId(id.ok_or_else(|| missing("id"))?),
        SourceId(source_id.ok_or_else(|| missing("source_id"))?),
        name.ok_or_else(|| missing("name"))?,
    );
    item.visible = visible.ok_or_else(|| missing("visible"))?;
    item.locked = locked.ok_or_else(|| missing("locked"))?;
    item.transform = transform;
    item.blend_mode = blend_mode;
    item.opacity = opacity;
    item.opacity_space = opacity_space;
    item.scaler = scaler;
    let _ = (Anchor::TopLeft, VideoFilter::Sharpen { amount: 0.0 });
    Ok(item)
}

fn parse_pair_f32(s: &str, line: usize) -> Result<[f32; 2], SceneError> {
    let trimmed = s.trim().trim_start_matches('[').trim_end_matches(']');
    let mut it = trimmed.split(',');
    let (Some(p0), Some(p1), None) = (it.next(), it.next(), it.next()) else {
        return Err(SceneError::ParseError {
            line,
            message: format!("expected 2 floats: {s}"),
        });
    };
    Ok([parse_f32(p0, line)?, parse_f32(p1, line)?])
}

fn parse_scaler(s: &str) -> Scaler {
    match s.trim() {
        "Point" => Scaler::Point,
        "Bilinear" => Scaler::Bilinear,
        "Bicubic" => Scaler::Bicubic,
        "Lanczos3" => Scaler::Lanczos3,
        "Area" => Scaler::Area,
        _ => Scaler::Auto,
    }
}

fn write_transition(tr: &TransitionSpec, out: &mut String) {
    push_quoted_str(out, &tr.name);
    out.push('|');
    match &tr.kind {
        TransitionKind::Cut => out.push_str("Cut"),
        TransitionKind::Fade => out.push_str("Fade"),
        TransitionKind::FadeThroughColor { .. } => out.push_str("FadeThroughColor"),
        TransitionKind::Swipe { .. } => out.push_str("Swipe"),
        TransitionKind::Slide { .. } => out.push_str("Slide"),
        TransitionKind::Cover { .. } => out.push_str("Cover"),
        TransitionKind::Uncover { .. } => out.push_str("Uncover"),
        TransitionKind::Wipe29 { pattern, .. } => {
            let _ = write!(out, "Wipe:{pattern:?}");
        }
        TransitionKind::Stinger { .. } => out.push_str("Stinger"),
    }
    let _ = write!(out, "|{}", tr.duration_ms);
}

fn deserialize_transition(s: &str, line: usize) -> Result<TransitionSpec, SceneError> {
    let mut it = s.split('|');
    let (Some(p0), Some(p1), Some(p2), None) = (it.next(), it.next(), it.next(), it.next()) else {
        return Err(SceneError::ParseError {
            line,
            message: String::from("invalid transition tuple"),
        });
    };
    let name = unquote_str(p0, line)?;
    let duration_ms = parse_u32(p2, line)?;
    let kind = match p1 {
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
    Ok(TransitionSpec {
        name,
        kind,
        duration_ms,
    })
}
