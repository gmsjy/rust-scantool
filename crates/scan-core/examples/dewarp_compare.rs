//! Render dewarp on/off pairs for the sample photos in `examples/`.
//!
//! Run with:
//! `cargo run --release -p scan-core --example dewarp_compare`

use anyhow::{Context, Result};
use image::RgbaImage;
use scan_core::detect::detect_document_quad;
use scan_core::geom::Quad;
use scan_core::image_io::load_rgba;
use scan_core::pipeline::{CropMode, DeskewMode, ScanOptions, process_image};
use std::path::{Path, PathBuf};

fn main() -> Result<()> {
    let out_dir = PathBuf::from("target/preview/dewarp");
    std::fs::create_dir_all(&out_dir)?;
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");

    for name in ["1.jpg", "2.jpg"] {
        let path = examples.join(name);
        if !path.exists() {
            eprintln!("skip missing {}", path.display());
            continue;
        }
        let source = load_rgba(&path)?;
        let quad = detect_document_quad(&source)
            .map(|q| Quad::normalized(q.points, source.width(), source.height()))
            .unwrap_or_else(|| Quad::full(1.0, 1.0));
        println!("{name} quad: {:?}", quad.points);
        let options = ScanOptions {
            quad: Some(quad),
            auto_detect: false,
            deskew: DeskewMode::Auto,
            crop: CropMode::Off,
            dewarp: true,
            ..Default::default()
        };

        let with = process_image(&source, &options).with_context(|| format!("dewarp {name}"))?;
        let mut without_options = options;
        without_options.dewarp = false;
        let without =
            process_image(&source, &without_options).with_context(|| format!("plain {name}"))?;

        let stem = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("page");
        let before = out_dir.join(format!("{stem}_before.png"));
        let after = out_dir.join(format!("{stem}_after.png"));
        save_png(&without.image, &before)?;
        save_png(&with.image, &after)?;
        println!(
            "{name}: {}x{} -> {}x{}, dewarp={}, strength={:.4}, skew={:+.2}°",
            source.width(),
            source.height(),
            with.image.width(),
            with.image.height(),
            with.dewarped,
            with.dewarp_strength,
            with.deskew_deg
        );
        println!("  before {}", before.display());
        println!("  after  {}", after.display());
    }
    Ok(())
}

fn save_png(image: &RgbaImage, path: &Path) -> Result<()> {
    image
        .save_with_format(path, image::ImageFormat::Png)
        .with_context(|| format!("write {}", path.display()))
}
