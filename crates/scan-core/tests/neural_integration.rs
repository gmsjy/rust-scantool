//! End-to-end checks for the optional neural helpers.
//!
//! These tests need the bundled ONNX weights under `models/` and are
//! ignored by default. Run with:
//! `cargo test -p scan-core --test neural_integration -- --ignored`

use scan_core::detect::detect_document_quad;
use scan_core::geom::Quad;
use scan_core::image_io::load_rgba;
use scan_core::neural::{docaligner, uvdoc};
use scan_core::pipeline::{CropMode, DeskewMode, EnhanceOptions, ScanOptions, process_image};
use std::path::PathBuf;

fn testdata(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(name)
}

fn quiet_options(quad: Quad) -> ScanOptions {
    ScanOptions {
        quad: Some(quad),
        auto_detect: false,
        deskew: DeskewMode::Off,
        crop: CropMode::Off,
        enhance: EnhanceOptions {
            shadow: 0.0,
            color: 0.0,
            contrast: 0.0,
            sharpen: 0.0,
        },
        dewarp: true,
        dpi: 150.0,
        ..Default::default()
    }
}

#[test]
#[ignore = "needs models/docaligner weights"]
fn docaligner_rescues_a_misdetecting_photo() {
    let image = load_rgba(testdata("微信图片_20261210103914_446_2.jpg")).unwrap();
    let quad = docaligner::detect_quad(&image).expect("neural corners");
    let normalized = Quad::normalized(quad.points, image.width(), image.height());
    // The classical detector clips the top-left corner of this photo to
    // x≈0.47; the model should see the real corner near x≈0.25.
    assert!(
        normalized.points[0].x < 0.35,
        "top-left corner {normalized:?}"
    );
    assert!(normalized.area() > 0.4, "area={}", normalized.area());
}

/// Golden comparison behind `neural_compare` on photo 446: the classical
/// detector clips the top-left corner to the middle of the sheet while the
/// model finds the real corner; both must stay deterministic (review L4).
#[test]
#[ignore = "needs models/docaligner weights"]
fn classical_and_neural_quads_on_446_stay_separable() {
    let image = load_rgba(testdata("微信图片_20261210103914_446_2.jpg")).unwrap();
    let classical = detect_document_quad(&image)
        .map(|quad| Quad::normalized(quad.points, image.width(), image.height()))
        .expect("classical detector returns a quad for 446");
    let (neural, confidence) = docaligner::detect_quad_scored(&image).expect("neural corners");
    let neural = Quad::normalized(neural.points, image.width(), image.height());

    assert!(
        classical.points[0].x > 0.4,
        "classical top-left should stay clipped: {classical:?}"
    );
    assert!(
        neural.points[0].x < 0.35,
        "neural top-left should find the real corner: {neural:?}"
    );
    assert!(
        (classical.points[0].x - neural.points[0].x).abs() > 0.1,
        "the two detections must remain clearly separable"
    );
    assert!(confidence >= 0.6, "neural confidence {confidence}");
    assert!(neural.area() > 0.4, "area={}", neural.area());
}

#[test]
#[ignore = "needs models/uvdoc weights"]
fn neural_dewarp_is_opt_in_and_bounded() {
    let image = load_rgba(testdata("微信图片_20261210103913_445_2.jpg")).unwrap();
    let quad = docaligner::detect_quad(&image)
        .map(|q| Quad::normalized(q.points, image.width(), image.height()))
        .unwrap_or_else(|| Quad::full(1.0, 1.0));
    let mut options = quiet_options(quad);

    let plain = process_image(&image, &options).unwrap();
    options.neural_dewarp = true;
    let neural = process_image(&image, &options).unwrap();
    assert_eq!(plain.image.dimensions(), neural.image.dimensions());

    // The correction must stay a gentle remap, not a rewrite of the page.
    let (a, b) = (&plain.image, &neural.image);
    let mut total = 0u64;
    let mut changed = 0u64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        let delta = (pa[0] as i32 - pb[0] as i32).unsigned_abs() as u64;
        total += delta;
        if delta > 24 {
            changed += 1;
        }
    }
    let pixels = (a.width() * a.height()) as u64;
    let mean = total as f64 / pixels as f64;
    let changed_fraction = changed as f64 / pixels as f64;
    assert!(mean < 18.0, "mean luma delta {mean}");
    assert!(
        changed_fraction < 0.6,
        "changed fraction {changed_fraction}"
    );
}

#[test]
#[ignore = "needs models/uvdoc weights"]
fn flat_synthetic_pages_are_left_alone() {
    let image = load_rgba(testdata("book_spread.jpg")).unwrap();
    let mesh = uvdoc::estimate_mesh(&image, 1.0);
    assert!(
        mesh.is_none(),
        "a flat synthetic spread must not be warped by the neural path"
    );
}
