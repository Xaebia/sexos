// SPDX-License-Identifier: GPL-3.0-only
//! MOSSlanding — Native Rust SexOS Noir Glass voice cloning & model manager.

mod api;
mod audio;
mod theme;
mod types;
mod ui;
mod waveform;

#[cfg(target_os = "hermit")]
fn main() {
    let mut endpoint = ui::DEFAULT_ENDPOINT.to_owned();
    let mut token: Option<String> = None;

    for arg in std::env::args().skip(1) {
        if let Some(tok) = arg.strip_prefix("--token=") {
            if !tok.is_empty() {
                token = Some(tok.to_owned());
            }
        } else if !arg.starts_with("--") && !arg.is_empty() {
            endpoint = arg;
        }
    }

    let mut app = ui::MossApp::new(endpoint, token);
    let options = sex_egui::Options::new("MOSSlanding");
    sex_egui::run_ui(options, move |u| {
        app.ui(u);
    });
}

#[cfg(not(target_os = "hermit"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(idx) = args.iter().position(|a| a == "--render-preview") {
        let out_dir = args
            .get(idx + 1)
            .map(String::as_str)
            .unwrap_or("target");
        if let Err(err) = std::fs::create_dir_all(out_dir) {
            eprintln!("Failed to create output directory {out_dir}: {err}");
            std::process::exit(1);
        }
        let mut app = ui::MossApp::demo_preview();
        for (tab, name) in [
            (types::Tab::Tts, "tts"),
            (types::Tab::Voices, "voices"),
            (types::Tab::Settings, "settings"),
        ] {
            app.set_tab(tab);
            let (pixels, tris) = render_frame(&mut app, 760, 720);
            let path = format!("{out_dir}/mosslanding_preview_{name}.ppm");
            if let Err(err) = write_ppm(&path, &pixels, 760, 720) {
                eprintln!("Failed to write {path}: {err}");
                std::process::exit(1);
            }
            println!("Rendered {path} ({tris} triangles)");
        }
        return;
    }

    let mut app = ui::MossApp::demo_preview();
    let (_, tris) = render_frame(&mut app, 760, 720);
    println!("MOSSlanding SexOS Noir Glass host smoke OK ({tris} triangles).");
    println!("Usage:");
    println!("  On SexOS: mosslanding [endpoint_url] [--token=...]");
    println!("  On host:  mosslanding --render-preview <dir>");
}

#[cfg(not(target_os = "hermit"))]
fn render_frame(app: &mut ui::MossApp, width: usize, height: usize) -> (Vec<u32>, usize) {
    let ctx = egui::Context::default();
    let mut painter = sex_egui::Painter::new();
    let mut buf = vec![0u32; width * height];
    let mut last_tris = 0usize;

    // Two frames so egui layout, fonts, and scrolling regions settle cleanly.
    for step in 0..2 {
        let raw = sex_egui::raw_input(width, height, 1.0, 1.0, step as f64 * 0.016, Vec::new());
        let out = ctx.run_ui(raw, |u| app.ui(u));
        let mut target = sex_egui::raster::Target {
            pixels: &mut buf,
            width,
            height,
            stride: width,
        };
        let stats = painter.paint(&ctx, out, &mut target);
        last_tris = stats.triangles;
    }
    (buf, last_tris)
}

#[cfg(not(target_os = "hermit"))]
fn write_ppm(path: &str, pixels: &[u32], width: usize, height: usize) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    write!(f, "P6\n{width} {height}\n255\n")?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for &px in pixels {
        rgb.push(((px >> 16) & 0xFF) as u8);
        rgb.push(((px >> 8) & 0xFF) as u8);
        rgb.push((px & 0xFF) as u8);
    }
    f.write_all(&rgb)
}

#[cfg(all(test, not(target_os = "hermit")))]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn write_png(path: &str, pixels: &[u32], width: usize, height: usize) {
        let file = std::fs::File::create(path).expect("create preview png");
        let w = std::io::BufWriter::new(file);
        let mut encoder = png::Encoder::new(w, width as u32, height as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("png header");
        let mut rgba = Vec::with_capacity(width * height * 4);
        for &px in pixels {
            rgba.push(((px >> 16) & 0xFF) as u8);
            rgba.push(((px >> 8) & 0xFF) as u8);
            rgba.push((px & 0xFF) as u8);
            rgba.push(0xFF);
        }
        writer.write_image_data(&rgba).expect("png data");
    }

    #[test]
    fn renders_all_three_tabs_with_rich_noir_pixels() {
        let width = 760usize;
        let height = 720usize;
        let _ = std::fs::create_dir_all("target");

        let mut app = ui::MossApp::demo_preview();
        let bg_word = 0x0012_1318u32;

        for (tab, name) in [
            (types::Tab::Tts, "tts"),
            (types::Tab::Voices, "voices"),
            (types::Tab::Settings, "settings"),
        ] {
            app.set_tab(tab);
            let (pixels, tris) = render_frame(&mut app, width, height);
            assert!(tris > 100, "tab {name} rendered too few triangles: {tris}");

            let mut distinct = HashSet::new();
            let mut non_bg = 0usize;
            for &px in &pixels {
                let c = px & 0x00FF_FFFF;
                distinct.insert(c);
                if c != bg_word {
                    non_bg += 1;
                }
            }
            assert!(
                distinct.len() > 25,
                "tab {name} has too few distinct colors: {}",
                distinct.len()
            );
            assert!(
                non_bg > (width * height) / 8,
                "tab {name} looks mostly blank ({non_bg} non-bg pixels)"
            );

            let out_path = format!("target/mosslanding_preview_{name}.png");
            write_png(&out_path, &pixels, width, height);
        }
    }
}
