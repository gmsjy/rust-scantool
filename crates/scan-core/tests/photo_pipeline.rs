use image::{Rgba, RgbaImage};
use scan_core::detect::{detect_document_quad, detect_skew_deg};
use scan_core::geom::{Homography, Point, warp_rgba};
use scan_core::pipeline::{CropMode, DeskewMode, ScanOptions, process_image, process_image_scaled};

const DESK: Rgba<u8> = Rgba([38, 42, 48, 255]);

/// A4-ish paper with text lines and a soft lighting gradient.
fn synthetic_paper(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    for y in (120..h - 120).step_by(85) {
        let indent = 90 + (y / 85 % 3) * 30;
        for yy in y..(y + 18).min(h) {
            for x in indent..w - 90 {
                img.put_pixel(x, yy, Rgba([28, 28, 30, 255]));
            }
        }
    }
    for (x, _y, px) in img.enumerate_pixels_mut() {
        let shade = 232 + (x as f32 / w as f32 * 23.0) as u8;
        if px[0] > 200 {
            px[0] = shade;
            px[1] = shade;
            px[2] = shade;
        }
    }
    img
}

fn exam_paper() -> RgbaImage {
    synthetic_paper(1400, 1900)
}

fn spread_photo() -> RgbaImage {
    let (w, h) = (1400, 900u32);
    let gutter = w / 2;
    let mut img = RgbaImage::from_pixel(w, h, Rgba([245, 245, 245, 255]));
    for y in (h / 8..h * 7 / 8).step_by(36) {
        for x in (w / 12..w * 11 / 12).step_by(10) {
            if (x as i32 - gutter as i32).abs() < 22 {
                continue;
            }
            for dy in 0..6 {
                img.put_pixel(x, y + dy, Rgba([30, 30, 35, 255]));
            }
        }
    }
    let half = (w as f32 * 0.012).round() as u32;
    for y in h / 10..h * 9 / 10 {
        for x in gutter.saturating_sub(half)..=(gutter + half).min(w - 1) {
            let distance = (x as i32 - gutter as i32).abs() as f32 / half.max(1) as f32;
            let value = (55.0 + 150.0 * distance).round() as u8;
            img.put_pixel(x, y, Rgba([value, value, value, 255]));
        }
    }
    img
}

/// Compose the paper onto a dark desk under perspective + a few degrees of
/// rotation, imitating a handheld phone photo.
fn synthetic_photo(paper: &RgbaImage) -> RgbaImage {
    let (pw, ph) = paper.dimensions();
    let src = [
        Point::new(0.0, 0.0),
        Point::new(pw as f32, 0.0),
        Point::new(pw as f32, ph as f32),
        Point::new(0.0, ph as f32),
    ];
    let dst = [
        Point::new(330.0, 300.0),
        Point::new(1624.0, 214.0),
        Point::new(1712.0, 2136.0),
        Point::new(246.0, 2052.0),
    ];
    let h = Homography::from_quad_to_quad(src, dst).unwrap();
    warp_rgba(paper, &h, 2000, 2400, DESK)
}

#[test]
fn finds_and_rectifies_a_photographed_page() {
    let paper = synthetic_paper(1400, 1800);
    let photo = synthetic_photo(&paper);

    let quad = detect_document_quad(&photo).expect("page should be detected");
    let expected = [
        (330.0, 300.0),
        (1624.0, 214.0),
        (1712.0, 2136.0),
        (246.0, 2052.0),
    ];
    for (got, want) in quad.points.iter().zip(expected) {
        assert!(
            (got.x - want.0).abs() < 60.0 && (got.y - want.1).abs() < 60.0,
            "detected corner {got:?} is far from {want:?}"
        );
    }

    let options = ScanOptions {
        quad: None,
        auto_detect: true,
        deskew: DeskewMode::Auto,
        crop: CropMode::Off,
        enhance: Default::default(),
        dewarp: false,
        dpi: 300.0,
        ..Default::default()
    };
    let result = process_image(&photo, &options).unwrap();

    let aspect = result.image.width() as f32 / result.image.height() as f32;
    assert!(
        (aspect - 1400.0 / 1800.0).abs() < 0.03,
        "aspect {aspect} should match the paper"
    );

    let gray = image::DynamicImage::ImageRgba8(result.image.clone()).to_luma8();
    let skew = detect_skew_deg(&gray);
    assert!(
        skew.abs() < 0.35,
        "deskew left {skew} degrees of tilt in the output"
    );

    // Whitened background should be close to paper white, not desk grey.
    assert!(result.image.get_pixel(6, 6)[0] > 235);

    let preview = process_image_scaled(&photo, &options, 0.35).unwrap();
    let preview_aspect = preview.image.width() as f32 / preview.image.height() as f32;
    assert!((preview_aspect - aspect).abs() < 0.01);
    assert!((preview.deskew_deg - result.deskew_deg).abs() < 0.1);
}

#[test]
fn exam_paper_template_keeps_a4_output_and_removes_shadow() {
    let photo = synthetic_photo(&exam_paper());
    let template = scan_core::scene::SceneKind::ExamPaper.template();
    let options = ScanOptions {
        auto_detect: true,
        crop: template.crop,
        enhance: template.enhance,
        dewarp: template.dewarp,
        page_size: template.page_size,
        fit: template.fit,
        ..Default::default()
    };
    let result = process_image(&photo, &options).unwrap();
    let (width, height) = result.image.dimensions();
    assert!(width < height);
    assert!((width as f32 / height as f32 - 210.0 / 297.0).abs() < 0.03);
    assert!(result.image.get_pixel(6, 6)[0] > 230);
}

#[test]
fn spread_detector_splits_a_two_page_photo() {
    let photo = spread_photo();
    let gray = image::DynamicImage::ImageRgba8(photo.clone()).to_luma8();
    let split =
        scan_core::spread::detect_spread_split(&gray, scan_core::geom::Quad::full(1.0, 1.0))
            .expect("two-page spread should be detected");
    assert!((split.gutter - 0.5).abs() < 0.05);
    assert!(split.left.area() > 0.35 && split.right.area() > 0.35);
}
