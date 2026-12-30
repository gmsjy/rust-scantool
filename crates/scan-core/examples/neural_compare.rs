//! Compare classical vs neural helpers on the sample photos in `testdata/`.
//!
//! Run with:
//! `cargo run --release -p scan-core --example neural_compare`
//!
//! Outputs land in `target/preview/neural/`. Missing models are reported and
//! the corresponding comparison is skipped.

use anyhow::{Context, Result};
use image::RgbaImage;
use scan_core::detect::detect_document_quad;
use scan_core::geom::Quad;
use scan_core::image_io::load_rgba;
use scan_core::neural::{docaligner, uvdoc};
use scan_core::pipeline::{CropMode, DeskewMode, EnhanceOptions, ScanOptions, process_image};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<()> {
    let out_dir = PathBuf::from("target/preview/neural");
    std::fs::create_dir_all(&out_dir)?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let testdata = root.join("testdata");

    println!(
        "models: docaligner={} uvdoc={}",
        docaligner::available(),
        uvdoc::available()
    );

    for name in [
        "微信图片_20261210103913_445_2.jpg",
        "微信图片_20261210103914_446_2.jpg",
        "book_spread.jpg",
        "book_gutter.jpg",
    ] {
        let path = testdata.join(name);
        if !path.exists() {
            eprintln!("skip missing {}", path.display());
            continue;
        }
        let source = load_rgba(&path)?;
        let stem = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("page")
            .to_string();
        println!("== {name} ({}x{})", source.width(), source.height());

        let classical = detect_document_quad(&source)
            .map(|q| Quad::normalized(q.points, source.width(), source.height()));
        let neural = if docaligner::available() {
            let start = Instant::now();
            let quad = docaligner::detect_quad(&source)
                .map(|q| Quad::normalized(q.points, source.width(), source.height()));
            println!("  docaligner {:?} in {:?}", quad.is_some(), start.elapsed());
            quad
        } else {
            None
        };
        println!("  classical quad: {classical:?}");
        println!("  neural quad:    {neural:?}");

        let quad = classical.or(neural).unwrap_or_else(|| Quad::full(1.0, 1.0));
        let base = ScanOptions {
            quad: Some(quad),
            auto_detect: false,
            deskew: DeskewMode::Auto,
            crop: CropMode::Off,
            enhance: EnhanceOptions {
                shadow: 0.0,
                color: 0.0,
                contrast: 0.0,
                sharpen: 0.0,
            },
            dewarp: true,
            dpi: 200.0,
            ..Default::default()
        };

        let heuristic =
            process_image(&source, &base).with_context(|| format!("heuristic {name}"))?;
        save_png(
            &heuristic.image,
            &out_dir.join(format!("{stem}_heuristic.png")),
        )?;
        println!(
            "  heuristic: mesh={} column={} strength={:.4}",
            heuristic.mesh_dewarped, heuristic.dewarped, heuristic.dewarp_strength
        );

        if uvdoc::available() {
            let mut neural_options = base.clone();
            neural_options.neural_dewarp = true;
            let start = Instant::now();
            let neural_result = process_image(&source, &neural_options)
                .with_context(|| format!("neural {name}"))?;
            println!(
                "  neural:    mesh={} column={} in {:?}",
                neural_result.mesh_dewarped,
                neural_result.dewarped,
                start.elapsed()
            );
            save_png(
                &neural_result.image,
                &out_dir.join(format!("{stem}_neural.png")),
            )?;
        }
    }
    println!("output: {}", out_dir.display());
    Ok(())
}

fn save_png(image: &RgbaImage, path: &Path) -> Result<()> {
    image
        .save_with_format(path, image::ImageFormat::Png)
        .with_context(|| format!("write {}", path.display()))
}
