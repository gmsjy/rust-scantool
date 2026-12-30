use image::{Rgba, RgbaImage};
use scan_core::image_io::load_rgba;
use scan_core::pipeline::{
    CropMode, DeskewMode, EnhanceOptions, ScanOptions, process_image_scaled,
};
use scan_core::quality::measure_sharpness;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn sample_source() -> RgbaImage {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("1.jpg");
    load_rgba(path).expect("load regression source")
}

fn pipeline_options() -> ScanOptions {
    ScanOptions {
        quad: None,
        auto_detect: false,
        deskew: DeskewMode::Off,
        crop: CropMode::Off,
        enhance: EnhanceOptions {
            shadow: 0.6,
            color: 0.3,
            contrast: 0.25,
            sharpen: 0.5,
        },
        dewarp: false,
        dpi: 300.0,
        ..Default::default()
    }
}

fn thumbnail(image: &RgbaImage) -> RgbaImage {
    let scale = 320.0 / image.width().max(image.height()) as f32;
    let width = (image.width() as f32 * scale).round().max(1.0) as u32;
    let height = (image.height() as f32 * scale).round().max(1.0) as u32;
    image::imageops::resize(image, width, height, image::imageops::FilterType::Lanczos3)
}

fn mean_absolute_error(a: &RgbaImage, b: &RgbaImage) -> f32 {
    assert_eq!(a.dimensions(), b.dimensions());
    let mut total = 0.0f64;
    for (left, right) in a.pixels().zip(b.pixels()) {
        for channel in 0..3 {
            total += (left[channel] as f64 - right[channel] as f64).abs();
        }
    }
    (total / (a.width() * a.height()) as f64 / 3.0) as f32
}

#[test]
fn real_photo_regression_matches_golden_thumbnail() {
    let source = sample_source();
    let result = process_image_scaled(&source, &pipeline_options(), 0.5).unwrap();
    assert!(result.image.width() > 300);
    assert!(result.image.height() > 500);

    let sharpness = measure_sharpness(&result.image);
    assert!(
        sharpness.tenengrad > 120.0,
        "tenengrad regressed to {}",
        sharpness.tenengrad
    );
    assert!(sharpness.laplacian_variance > 4.0);

    let actual = thumbnail(&result.image);
    let golden_path = fixture("page1_expected.png");
    if std::env::var_os("SCANTOOL_UPDATE_GOLDEN").is_some() {
        actual.save(&golden_path).expect("write golden image");
        return;
    }
    let golden = image::open(&golden_path)
        .expect("missing golden image; run with SCANTOOL_UPDATE_GOLDEN=1")
        .into_rgba8();
    let error = mean_absolute_error(&actual, &golden);
    assert!(error < 2.5, "golden MAE regressed to {error}");

    // Guard against an accidental flat/white render.
    let corner = actual.get_pixel(4, 4);
    assert_ne!(corner, &Rgba([255, 255, 255, 255]));
}
