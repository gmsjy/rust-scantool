//! Detection and rectification of two-page book spreads.
//!
//! A photographed open book is one image containing two pages separated by a
//! dark gutter. This module finds the gutter inside a detected page quad and
//! returns two normalized quads suitable for `process_image`.

use crate::geom::{Point, Quad};
use image::GrayImage;

/// A split spread: left page and right page quads in normalized coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadSplit {
    pub left: Quad,
    pub right: Quad,
    /// Gutter position in rectified page coordinates, 0..1.
    pub gutter: f32,
    pub confidence: f32,
}

/// Try to split `quad` into two facing pages.
///
/// Returns `None` when the page looks like a single page (too narrow, no
/// gutter shadow, or a clearly off-centre dark band). Use the full original
/// image when measuring ink so text/graphics do not confuse the gutter.
pub fn detect_spread_split(image: &GrayImage, quad: Quad) -> Option<SpreadSplit> {
    let (w, h) = image.dimensions();
    if w < 200 || h < 200 {
        return None;
    }
    let quad_is_near_full = quad.area() >= 0.8
        && quad
            .points
            .iter()
            .all(|p| (-0.05..=1.05).contains(&p.x) && (-0.05..=1.05).contains(&p.y));
    if quad.points.iter().any(|p| {
        !p.x.is_finite()
            || !p.y.is_finite()
            || p.x < -0.05
            || p.x > 1.05
            || p.y < -0.05
            || p.y > 1.05
    }) {
        return None;
    }
    let width = quad.points[1].distance(quad.points[0]) * w as f32;
    let height = quad.points[3].distance(quad.points[0]) * h as f32;
    if height < 200.0 || width / height < 1.15 {
        return None;
    }

    let rectified = rectify_preview(image, &quad);
    let (rw, rh) = rectified.dimensions();
    if rw < 200 || rh < 200 {
        return None;
    }
    let normalized = Quad::full(1.0, 1.0);

    let band = (rh / 40).clamp(3, 32);
    let mut column_ink = vec![0u32; rw as usize];
    let mut column_dark = vec![0u32; rw as usize];
    let y0 = (rh / 10) as u32;
    let y1 = rh - y0;
    for x in 0..rw {
        let mut ink = 0u32;
        let mut dark = 0u32;
        for y in y0..y1 {
            let value = rectified.get_pixel(x, y)[0];
            if value < 160 {
                ink += 1;
            }
            if value < 90 {
                dark += 1;
            }
        }
        column_ink[x as usize] = ink;
        column_dark[x as usize] = dark;
    }
    smooth_columns(&mut column_ink, band as usize);
    smooth_columns(&mut column_dark, band as usize);

    let quiet = (rw / 5) as u32;
    let start = if quad_is_near_full {
        (rw * 42 / 100).max(quiet)
    } else {
        (rw / 4).max(quiet)
    };
    let end = if quad_is_near_full {
        (rw * 58 / 100).min(rw - quiet)
    } else {
        rw - start
    };
    if start >= end {
        return None;
    }
    let mut best_x = 0u32;
    let mut best_score = 0.0f32;
    let rows = (y1 - y0) as f32;
    let continuity_band = (rw / 32).clamp(4, 24);
    for x in start..end {
        let centre = column_dark[x as usize] as f32 / rows;
        let left = column_dark[(x - quiet) as usize] as f32 / rows;
        let right = column_dark[(x + quiet) as usize] as f32 / rows;
        let ink_centre = column_ink[x as usize] as f32 / rows;
        let left_ink = column_ink[(x - quiet) as usize] as f32 / rows;
        let right_ink = column_ink[(x + quiet) as usize] as f32 / rows;
        let gutter_dark = centre - (left + right) * 0.5;
        let gutter_ink = ink_centre - (left_ink + right_ink) * 0.5;
        if gutter_dark <= 0.005 && gutter_ink <= 0.0 {
            continue;
        }
        let centre_bias = 1.0 - ((x as f32 / rw as f32 - 0.5).abs() / 0.5).clamp(0.0, 1.0);
        let score = gutter_dark.max(0.0) * 0.65 + gutter_ink.max(0.0) * 0.25 + centre_bias * 0.10;
        let centre_start = x.saturating_sub(continuity_band / 2);
        let centre_end = (centre_start + continuity_band).min(rw);
        let mut continuous_rows = 0u32;
        for y in y0..y1 {
            let mut row_dark = 0u32;
            for sample in centre_start..centre_end {
                if rectified.get_pixel(sample, y)[0] < 160 {
                    row_dark += 1;
                }
            }
            if row_dark * 3 >= continuity_band {
                continuous_rows += 1;
            }
        }
        let continuity = continuous_rows as f32 / rows;
        let score = score * continuity;
        if score > best_score {
            best_score = score;
            best_x = x;
        }
    }
    if best_score < 0.06 {
        return None;
    }

    let gutter = (best_x as f32 / rw as f32).clamp(0.30, 0.70);
    let gap = 0.012;
    let left = quad_from_rectified(&normalized, 0.0, 0.0, gutter - gap, 1.0);
    let right = quad_from_rectified(&normalized, gutter + gap, 0.0, 1.0, 1.0);
    if left.area() < 0.15 || right.area() < 0.15 {
        return None;
    }
    Some(SpreadSplit {
        left,
        right,
        gutter,
        confidence: best_score,
    })
}

fn rectify_preview(image: &GrayImage, quad: &Quad) -> GrayImage {
    let (w, h) = image.dimensions();
    let source = quad
        .points
        .map(|p| Point::new(p.x * w as f32, p.y * h as f32));
    let dst_w = source[0].distance(source[1]).round().clamp(64.0, 900.0) as u32;
    let dst_h = source[0].distance(source[3]).round().clamp(64.0, 1400.0) as u32;
    let Some(homography) = crate::geom::Homography::from_quad_to_quad(
        source,
        [
            Point::new(0.0, 0.0),
            Point::new(dst_w as f32, 0.0),
            Point::new(dst_w as f32, dst_h as f32),
            Point::new(0.0, dst_h as f32),
        ],
    ) else {
        return image.clone();
    };
    let mut out = GrayImage::new(dst_w, dst_h);
    for y in 0..dst_h {
        for x in 0..dst_w {
            let p = homography
                .inverse()
                .map(|inv| inv.transform(Point::new(x as f32 + 0.5, y as f32 + 0.5)));
            let Some(p) = p else {
                continue;
            };
            if p.x < 0.0 || p.y < 0.0 || p.x >= w as f32 || p.y >= h as f32 {
                continue;
            }
            out.put_pixel(x, y, *image.get_pixel(p.x as u32, p.y as u32));
        }
    }
    out
}

fn quad_from_rectified(quad: &Quad, x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
    let p = quad.points;
    let at = |u: f32, v: f32| {
        let top = Point::new(
            p[0].x + (p[1].x - p[0].x) * u,
            p[0].y + (p[1].y - p[0].y) * u,
        );
        let bottom = Point::new(
            p[3].x + (p[2].x - p[3].x) * u,
            p[3].y + (p[2].y - p[3].y) * u,
        );
        Point::new(
            top.x + (bottom.x - top.x) * v,
            top.y + (bottom.y - top.y) * v,
        )
    };
    Quad::new([at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1)])
}

fn smooth_columns(values: &mut [u32], radius: usize) {
    if values.len() < 3 || radius == 0 {
        return;
    }
    let original = values.to_vec();
    for i in 0..values.len() {
        let lo = i.saturating_sub(radius);
        let hi = (i + radius).min(values.len() - 1);
        let sum: u64 = original[lo..=hi].iter().map(|&v| v as u64).sum();
        values[i] = (sum / (hi - lo + 1) as u64) as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn spread_image(width: u32, height: u32, gutter_x: u32) -> GrayImage {
        let mut image = GrayImage::from_pixel(width, height, Luma([245]));
        for y in (height / 8..height * 7 / 8).step_by(36) {
            for x in (width / 12..width * 11 / 12).step_by(10) {
                if (x as i32 - gutter_x as i32).abs() < 20 {
                    continue;
                }
                for dy in 0..6 {
                    image.put_pixel(x, y + dy, Luma([30]));
                }
            }
        }
        for y in height / 10..height * 9 / 10 {
            let half = (width as f32 * 0.012).round() as u32;
            for x in gutter_x.saturating_sub(half)..=(gutter_x + half).min(width - 1) {
                let distance = (x as i32 - gutter_x as i32).abs() as f32 / half.max(1) as f32;
                let value = (55.0 + 150.0 * distance).round() as u8;
                image.put_pixel(x, y, Luma([value]));
            }
        }
        image
    }

    #[test]
    fn splits_a_two_page_spread() {
        let (w, h) = (1200, 800);
        let gray = spread_image(w, h, w / 2);
        let split = detect_spread_split(&gray, Quad::full(1.0, 1.0)).expect("spread");
        assert!((split.gutter - 0.5).abs() < 0.05, "{}", split.gutter);
        assert!(split.left.area() > 0.35);
        assert!(split.right.area() > 0.35);
        assert!(split.left.points[1].x < split.right.points[0].x);
    }

    #[test]
    fn single_page_is_not_split() {
        let (w, h) = (800, 1000);
        let mut gray = GrayImage::from_pixel(w, h, Luma([245]));
        for y in (100..900).step_by(36) {
            for x in 80..720 {
                for dy in 0..6 {
                    gray.put_pixel(x, y + dy, Luma([30]));
                }
            }
        }
        assert!(detect_spread_split(&gray, Quad::full(1.0, 1.0)).is_none());
    }
}
