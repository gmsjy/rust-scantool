//! Draw detected page corners over the sample photos.
//!
//! Run with:
//! `cargo run --release -p scan-core --example detect_debug`

use anyhow::Result;
use image::Rgba;
use scan_core::detect::detect_document_quad;

fn main() -> Result<()> {
    std::fs::create_dir_all("target/preview/debug")?;
    for name in ["1.jpg", "2.jpg"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join(name);
        if !path.exists() {
            continue;
        }
        let source = image::open(&path)?.to_rgba8();
        let Some(quad) = detect_document_quad(&source) else {
            println!("{name}: no quad");
            continue;
        };
        let mut overlay = source.clone();
        let points = quad.points;
        println!("{name}: {points:?}");
        for i in 0..4 {
            let a = points[i];
            let b = points[(i + 1) % 4];
            imageproc::drawing::draw_line_segment_mut(
                &mut overlay,
                (a.x, a.y),
                (b.x, b.y),
                Rgba([255, 32, 32, 255]),
            );
        }
        for p in points {
            imageproc::drawing::draw_filled_circle_mut(
                &mut overlay,
                (p.x as i32, p.y as i32),
                16,
                Rgba([56, 189, 248, 255]),
            );
        }
        overlay = image::imageops::resize(
            &overlay,
            source.width() / 2,
            source.height() / 2,
            image::imageops::FilterType::Triangle,
        );
        let out = format!("target/preview/debug/{name}-quad.png");
        overlay.save_with_format(&out, image::ImageFormat::Png)?;
        println!("  {out}");
    }
    Ok(())
}
