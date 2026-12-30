use crate::crop::crop_rgba;
use crate::geom::{Point, Quad, resize_long_edge};
use image::{GrayImage, Luma, RgbaImage};
use imageproc::region_labelling::{Connectivity, connected_components};

/// Find the largest plausible page quadrilateral in the image.
pub fn detect_document_quad(image: &RgbaImage) -> Option<Quad> {
    let (w, h) = image.dimensions();
    let scale = (w.max(h) as f32 / 1100.0).max(1.0);
    let small = resize_long_edge(image, 1100);
    let gray: GrayImage = image::DynamicImage::ImageRgba8(small.clone()).to_luma8();
    let blurred = imageproc::filter::gaussian_blur_f32(&gray, 1.4);
    let edges = imageproc::edges::canny(&blurred, 45.0, 130.0);
    let contours = imageproc::contours::find_contours::<i32>(&edges);

    let mut best: Option<(f32, Quad)> = None;
    for contour in contours {
        if contour.points.len() < 40 {
            continue;
        }
        let hull = imageproc::geometry::convex_hull(
            contour
                .points
                .iter()
                .map(|p| imageproc::point::Point::new(p.x, p.y))
                .collect::<Vec<_>>(),
        );
        if hull.len() < 4 {
            continue;
        }

        let hull_pts: Vec<Point> = hull
            .iter()
            .map(|p| Point::new(p.x as f32, p.y as f32))
            .collect();
        let mut candidate = approximate_quad(&hull_pts);
        if candidate.is_none() {
            candidate = Some(Quad::new(extreme_corners(&hull_pts)));
        }
        let Some(quad) = candidate else {
            continue;
        };
        let area = quad.area();
        let small_area = (small.width() * small.height()) as f32;
        if area < small_area * 0.08 || area > small_area * 0.995 {
            continue;
        }
        if !is_convex(quad.points) {
            continue;
        }

        if best.as_ref().map_or(true, |(s, _)| area > *s) {
            best = Some((area, quad));
        }
    }

    // A page that nearly fills the frame can have interior printing that
    // matches the desk in luminance, so the strongest closed contour is often
    // an inner box. Colour-based segmentation usually recovers the whole
    // sheet; prefer it when it covers clearly more area than the edge result.
    let background = background_quad(&small);
    let detected = match (best.map(|(_, quad)| quad), background) {
        (Some(edges), Some(colour)) => {
            if colour.area() > edges.area() * 1.05 {
                colour
            } else {
                edges
            }
        }
        (Some(edges), None) => edges,
        (None, Some(colour)) => colour,
        (None, None) => return None,
    };
    Some(Quad::new(detected.points.map(|p| {
        Point::new(
            (p.x * scale).clamp(0.0, w as f32),
            (p.y * scale).clamp(0.0, h as f32),
        )
    })))
}

/// Re-detect page corners inside a normalized region of the original image.
///
/// A small context border is included so the detector can see the page edge
/// around what the user selected. Returned coordinates are normalized against
/// the full source image.
pub fn detect_document_quad_roi(image: &RgbaImage, roi: [f32; 4]) -> Option<Quad> {
    let (w, h) = image.dimensions();
    if w < 80 || h < 80 {
        return None;
    }
    let x0 = roi[0].min(roi[2]).clamp(0.0, 1.0);
    let y0 = roi[1].min(roi[3]).clamp(0.0, 1.0);
    let x1 = roi[0].max(roi[2]).clamp(0.0, 1.0);
    let y1 = roi[1].max(roi[3]).clamp(0.0, 1.0);
    if (x1 - x0) * (w as f32) < 60.0 || (y1 - y0) * (h as f32) < 60.0 {
        return None;
    }
    let pad_x = (x1 - x0) * 0.04;
    let pad_y = (y1 - y0) * 0.04;
    let rx0 = ((x0 - pad_x) * w as f32).floor().clamp(0.0, w as f32) as u32;
    let ry0 = ((y0 - pad_y) * h as f32).floor().clamp(0.0, h as f32) as u32;
    let rx1 = ((x1 + pad_x) * w as f32).ceil().clamp(0.0, w as f32) as u32;
    let ry1 = ((y1 + pad_y) * h as f32).ceil().clamp(0.0, h as f32) as u32;
    let rect = crate::crop::Rect {
        x: rx0,
        y: ry0,
        width: rx1.saturating_sub(rx0).max(1),
        height: ry1.saturating_sub(ry0).max(1),
    };
    let region = crop_rgba(image, rect);
    let quad = detect_document_quad(&region)?;
    Some(Quad::new(quad.points.map(|p| {
        Point::new(
            (p.x + rect.x as f32) / w as f32,
            (p.y + rect.y as f32) / h as f32,
        )
    })))
}

/// Colour-based fallback for pages whose edge has too little luminance
/// contrast for Canny (for example a blue brochure on a light wooden desk).
///
/// The image border is treated as background; pixels far from its median
/// colour are joined into the largest component, and its convex hull becomes
/// the page quadrilateral.
fn background_quad(image: &RgbaImage) -> Option<Quad> {
    let (w, h) = image.dimensions();
    if w < 40 || h < 40 {
        return None;
    }
    let band_x = (w / 64).max(2);
    let band_y = (h / 64).max(2);
    let mut samples = Vec::new();
    for (x0, y0) in [
        (0, 0),
        (w - band_x, 0),
        (w - band_x, h - band_y),
        (0, h - band_y),
    ] {
        for y in y0..(y0 + band_y).min(h) {
            for x in x0..(x0 + band_x).min(w) {
                let p = image.get_pixel(x, y);
                samples.push((p[0] as u32, p[1] as u32, p[2] as u32));
            }
        }
    }
    let (bg_r, bg_g, bg_b) = median_rgb(&mut samples);

    let bg_y = luma_of(bg_r as u8, bg_g as u8, bg_b as u8);
    let bg_cb = cb_of(bg_r as u8, bg_g as u8, bg_b as u8);
    let bg_cr = cr_of(bg_r as u8, bg_g as u8, bg_b as u8);
    let mut distance = GrayImage::new(w, h);
    for (x, y, p) in image.enumerate_pixels() {
        let y_delta = (luma_of(p[0], p[1], p[2]) - bg_y).abs() * 0.45;
        let cb_delta = (cb_of(p[0], p[1], p[2]) - bg_cb).abs();
        let cr_delta = (cr_of(p[0], p[1], p[2]) - bg_cr).abs();
        let d = y_delta + cb_delta + cr_delta;
        distance.put_pixel(x, y, Luma([d.min(255.0) as u8]));
    }
    let distance = imageproc::filter::gaussian_blur_f32(&distance, 1.5);
    let threshold = imageproc::contrast::otsu_level(&distance).clamp(8, 70);
    let mut mask = GrayImage::new(w, h);
    for (x, y, p) in distance.enumerate_pixels() {
        mask.put_pixel(x, y, Luma([if p[0] > threshold { 255 } else { 0 }]));
    }
    let mask = imageproc::morphology::close(&mask, imageproc::distance_transform::Norm::LInf, 9);

    let labels = connected_components(&mask, Connectivity::Eight, Luma([0u8]));
    let mut max_label = 0u32;
    for p in labels.pixels() {
        max_label = max_label.max(p[0]);
    }
    if max_label == 0 {
        return None;
    }
    let mut counts = vec![0u32; max_label as usize + 1];
    for p in labels.pixels() {
        if p[0] > 0 {
            counts[p[0] as usize] += 1;
        }
    }
    let image_pixels = (w * h) as u32;
    let min_component = (image_pixels / 200).max(200);
    let mut selected = vec![false; counts.len()];
    let mut count = 0u32;
    for (label, &pixels) in counts.iter().enumerate().skip(1) {
        if pixels >= min_component {
            selected[label] = true;
            count += pixels;
        }
    }
    if count < image_pixels / 12 {
        return None;
    }

    let mut points = Vec::with_capacity(count as usize);
    for (x, y, p) in labels.enumerate_pixels() {
        if selected[p[0] as usize] {
            points.push(Point::new(x as f32, y as f32));
        }
    }
    let hull = imageproc::geometry::convex_hull(
        points
            .iter()
            .map(|p| imageproc::point::Point::new(p.x, p.y))
            .collect::<Vec<_>>(),
    );
    if hull.len() < 4 {
        return None;
    }
    let hull_pts: Vec<Point> = hull.iter().map(|p| Point::new(p.x, p.y)).collect();
    let quad = approximate_quad(&hull_pts).unwrap_or_else(|| Quad::new(extreme_corners(&hull_pts)));
    let area = quad.area();
    let image_area = (w * h) as f32;
    if area < image_area * 0.08 || area > image_area * 0.995 || !is_convex(quad.points) {
        return None;
    }
    // Reject loose hulls that mostly describe noise rather than a page.
    if count as f32 / area < 0.25 {
        return None;
    }
    Some(quad)
}

fn median_rgb(samples: &mut [(u32, u32, u32)]) -> (u32, u32, u32) {
    let mid = samples.len() / 2;
    let (_, r, _) = samples.select_nth_unstable_by_key(mid, |p| p.0);
    let r = r.0;
    let (_, g, _) = samples.select_nth_unstable_by_key(mid, |p| p.1);
    let g = g.1;
    let (_, b, _) = samples.select_nth_unstable_by_key(mid, |p| p.2);
    let b = b.2;
    (r, g, b)
}

fn luma_of(r: u8, g: u8, b: u8) -> f32 {
    0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32
}

fn cb_of(r: u8, g: u8, b: u8) -> f32 {
    128.0 - 0.168_736 * r as f32 - 0.331_264 * g as f32 + 0.5 * b as f32
}

fn cr_of(r: u8, g: u8, b: u8) -> f32 {
    128.0 + 0.5 * r as f32 - 0.418_688 * g as f32 - 0.081_312 * b as f32
}

/// Estimate the CCW correction angle needed to make text lines horizontal.
pub fn detect_skew_deg(gray: &GrayImage) -> f32 {
    let (w, h) = gray.dimensions();
    if w < 32 || h < 32 {
        return 0.0;
    }

    let mut kernel: Vec<(f32, f32, f32)> = Vec::new();
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let stride = ((w.max(h) as f32) / 700.0).max(1.0) as u32;
    for y in (0..h).step_by(stride as usize) {
        for x in (0..w).step_by(stride as usize) {
            let v = gray.get_pixel(x, y)[0];
            if v < 210 {
                kernel.push((x as f32 - cx, y as f32 - cy, (210 - v) as f32 / 210.0));
            }
        }
    }
    if kernel.len() < 100 {
        return 0.0;
    }

    let score = |deg: f32| -> f32 {
        let t = deg.to_radians();
        let (s, c) = t.sin_cos();
        let mut sums = vec![0.0f32; h as usize + 2];
        for &(dx, dy, weight) in &kernel {
            // Visual CCW rotation in screen coordinates.
            let ry = -s * dx + c * dy;
            let row = (ry + cy).round() as isize;
            if row >= 0 && row < sums.len() as isize {
                sums[row as usize] += weight;
            }
        }
        let n = sums.len() as f32;
        let mean = sums.iter().sum::<f32>() / n;
        sums.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n
    };

    let mut best = (0.0f32, f32::MIN);
    let mut deg = -8.0f32;
    while deg <= 8.0 {
        let s = score(deg);
        if s > best.1 {
            best = (deg, s);
        }
        deg += 0.5;
    }
    let coarse = best.0;
    let mut fine = coarse;
    let mut fine_score = best.1;
    let mut d = coarse - 0.45;
    while d <= coarse + 0.45 {
        let s = score(d);
        if s > fine_score {
            fine = d;
            fine_score = s;
        }
        d += 0.05;
    }
    fine
}

fn approximate_quad(points: &[Point]) -> Option<Quad> {
    let mut perimeter = 0.0;
    for i in 0..points.len() {
        perimeter += points[i].distance(points[(i + 1) % points.len()]);
    }
    let mut eps = perimeter * 0.01;
    while eps < perimeter * 0.25 {
        let curve: Vec<imageproc::point::Point<f32>> = points
            .iter()
            .map(|p| imageproc::point::Point::new(p.x, p.y))
            .collect();
        let approx = imageproc::geometry::approximate_polygon_dp(&curve, eps as f64, true);
        if approx.len() == 4 {
            return Some(Quad::new([
                Point::new(approx[0].x, approx[0].y),
                Point::new(approx[1].x, approx[1].y),
                Point::new(approx[2].x, approx[2].y),
                Point::new(approx[3].x, approx[3].y),
            ]));
        }
        eps *= 1.35;
    }
    None
}

fn extreme_corners(points: &[Point]) -> [Point; 4] {
    let mut tl = points[0];
    let mut tr = points[0];
    let mut br = points[0];
    let mut bl = points[0];
    for &p in points {
        if p.x + p.y < tl.x + tl.y {
            tl = p;
        }
        if p.x - p.y > tr.x - tr.y {
            tr = p;
        }
        if p.x + p.y > br.x + br.y {
            br = p;
        }
        if p.x - p.y < bl.x - bl.y {
            bl = p;
        }
    }
    [tl, tr, br, bl]
}

fn is_convex(p: [Point; 4]) -> bool {
    let mut sign = 0.0f32;
    for i in 0..4 {
        let a = p[i];
        let b = p[(i + 1) % 4];
        let c = p[(i + 2) % 4];
        let cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        if cross.abs() < 1e-3 {
            continue;
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign {
            return false;
        }
    }
    sign != 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgba};

    #[test]
    fn skew_estimator_finds_synthetic_angle() {
        let mut img = GrayImage::from_pixel(600, 600, Luma([255]));
        for y in (100..500).step_by(40) {
            for x in 80..520 {
                let yy = y as f32 + (x as f32 - 300.0) * 0.105_104;
                if (0.0..600.0).contains(&yy) {
                    img.put_pixel(x, yy as u32, Luma([20]));
                    img.put_pixel(x, (yy as u32).min(599), Luma([20]));
                }
            }
        }
        let angle = detect_skew_deg(&img);
        assert!((angle - 6.0).abs() < 1.0, "detected {angle}");
    }

    #[test]
    fn blank_image_has_no_quad() {
        let img = RgbaImage::from_pixel(100, 200, Rgba([255, 255, 255, 255]));
        assert!(detect_document_quad(&img).is_none());
    }

    #[test]
    fn colour_fallback_finds_page_without_luma_contrast() {
        // Warm desk and cool grey page with almost identical luma: Canny sees
        // no page outline, but the chroma difference is clear.
        let (w, h) = (800u32, 1000u32);
        let mut img = RgbaImage::from_pixel(w, h, Rgba([150, 120, 80, 255]));
        let (x0, y0, x1, y1) = (90u32, 80u32, 710u32, 920u32);
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Rgba([120, 120, 120, 255]));
            }
        }
        for y in (y0 + 60..y1 - 60).step_by(48) {
            for x in x0 + 50..x1 - 50 {
                img.put_pixel(x, y, Rgba([30, 30, 30, 255]));
            }
        }

        let quad = detect_document_quad(&img).expect("page should be found");
        assert!(quad.area() > (w * h) as f32 * 0.5);
        assert!((quad.points[0].x - x0 as f32).abs() < 40.0);
        assert!((quad.points[0].y - y0 as f32).abs() < 40.0);
        assert!((quad.points[2].x - x1 as f32).abs() < 40.0);
        assert!((quad.points[2].y - y1 as f32).abs() < 40.0);
    }

    #[test]
    fn roi_detection_returns_full_image_normalized_quad() {
        let (w, h) = (800u32, 1000u32);
        let mut img = RgbaImage::from_pixel(w, h, Rgba([40, 44, 50, 255]));
        let (x0, y0, x1, y1) = (120u32, 100u32, 680u32, 900u32);
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Rgba([245, 245, 245, 255]));
            }
        }
        for y in (y0 + 80..y1 - 80).step_by(60) {
            for x in x0 + 60..x1 - 60 {
                img.put_pixel(x, y, Rgba([30, 30, 30, 255]));
            }
        }
        let quad = detect_document_quad_roi(&img, [0.02, 0.02, 0.98, 0.98])
            .expect("ROI should find the page");
        assert!(quad.area() > 0.4, "area={}", quad.area());
        for point in quad.points {
            assert!((0.0..=1.0).contains(&point.x), "x={}", point.x);
            assert!((0.0..=1.0).contains(&point.y), "y={}", point.y);
        }
    }
}
