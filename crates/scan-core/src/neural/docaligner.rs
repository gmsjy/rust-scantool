//! DocAligner-LCNet100 corner detection (DocsaidLab, Apache-2.0).
//!
//! Input: RGB `/255` NCHW at 256×256 (aspect squished, matching upstream).
//! Output: four sigmoid corner heatmaps (TL, TR, BR, BL). Each corner is the
//! intensity centroid of the thresholded heatmap's largest blob, which is
//! more stable than a raw argmax on noisy photographs.

use super::{DOCALIGNER_LCNET100, SessionSlot, run_float};
use crate::geom::{Point, Quad};
use anyhow::{Result, bail};
use image::RgbaImage;
use ndarray::Array4;

const INPUT: u32 = 256;
const HEATMAP_THRESHOLD: f32 = 0.3;
const MIN_PEAK: f32 = 0.35;

static SESSION: SessionSlot = SessionSlot::new();

/// Whether the bundled model file exists (does not load it).
pub fn available() -> bool {
    super::find_model_file(&DOCALIGNER_LCNET100).is_some()
}

/// Predict page corners in pixel coordinates, or `None` when the model is
/// unavailable or not confident enough.
pub fn detect_quad(image: &RgbaImage) -> Option<Quad> {
    detect_quad_scored(image).map(|(quad, _)| quad)
}

/// Like [`detect_quad`], but also returns the mean corner confidence
/// (0.0..=1.0) so callers can arbitrate against classical candidates.
pub fn detect_quad_scored(image: &RgbaImage) -> Option<(Quad, f32)> {
    let (width, height) = image.dimensions();
    if width < 32 || height < 32 {
        return None;
    }
    let result = SESSION.with(&DOCALIGNER_LCNET100, 2, |session| {
        let small =
            image::imageops::resize(image, INPUT, INPUT, image::imageops::FilterType::Triangle);
        let mut input = Array4::<f32>::zeros((1, 3, INPUT as usize, INPUT as usize));
        for (x, y, pixel) in small.enumerate_pixels() {
            for channel in 0..3 {
                input[[0, channel, y as usize, x as usize]] = pixel[channel] as f32 / 255.0;
            }
        }
        let (shape, data) = run_float(session, input)?;
        corners_from_heatmaps(&shape, &data, width, height)
    })?;
    match result {
        Ok(quad) => quad,
        Err(error) => {
            eprintln!("DocAligner inference failed: {error:#}");
            None
        }
    }
}

fn corners_from_heatmaps(
    shape: &[i64],
    data: &[f32],
    width: u32,
    height: u32,
) -> Result<Option<(Quad, f32)>> {
    if shape.len() != 4 || shape[0] != 1 || shape[1] != 4 {
        bail!("unexpected heatmap shape {shape:?}");
    }
    let map_h = shape[2] as usize;
    let map_w = shape[3] as usize;
    if map_h == 0 || map_w == 0 || data.len() != 4 * map_h * map_w {
        bail!("unexpected heatmap size {shape:?}");
    }
    let mut points = [Point::new(0.0, 0.0); 4];
    let mut confidence = 0.0f32;
    for channel in 0..4 {
        let map = &data[channel * map_h * map_w..(channel + 1) * map_h * map_w];
        let Some((cx, cy, peak)) = blob_centroid(map, map_w, map_h) else {
            return Ok(None);
        };
        confidence += peak;
        points[channel] = Point::new(
            (cx / map_w as f32 * width as f32).clamp(0.0, width as f32),
            (cy / map_h as f32 * height as f32).clamp(0.0, height as f32),
        );
    }
    Ok(Some((Quad::new(points), confidence / 4.0)))
}

/// Centroid of the largest above-threshold blob; `None` when the channel
/// has no convincing peak. Coordinates are in heatmap pixel units.
fn blob_centroid(map: &[f32], width: usize, height: usize) -> Option<(f32, f32, f32)> {
    let peak = map.iter().copied().fold(0.0f32, f32::max);
    if peak < MIN_PEAK {
        return None;
    }
    let mut labels = vec![0u32; map.len()];
    let mut best: Option<(u32, usize)> = None;
    let mut stack = Vec::new();
    let mut next_label = 0u32;
    for start in 0..map.len() {
        if map[start] < HEATMAP_THRESHOLD || labels[start] != 0 {
            continue;
        }
        next_label += 1;
        let mut count = 0usize;
        stack.push(start);
        labels[start] = next_label;
        while let Some(index) = stack.pop() {
            count += 1;
            let x = index % width;
            let y = index / width;
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                    continue;
                }
                let neighbour = ny as usize * width + nx as usize;
                if labels[neighbour] == 0 && map[neighbour] >= HEATMAP_THRESHOLD {
                    labels[neighbour] = next_label;
                    stack.push(neighbour);
                }
            }
        }
        if best.map_or(true, |(_, size)| count > size) {
            best = Some((next_label, count));
        }
    }
    let (label, _) = best?;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_w = 0.0f64;
    for (index, &value) in map.iter().enumerate() {
        if labels[index] == label {
            let weight = value as f64;
            sum_x += (index % width) as f64 * weight;
            sum_y += (index / width) as f64 * weight;
            sum_w += weight;
        }
    }
    if sum_w <= 0.0 {
        return None;
    }
    Some(((sum_x / sum_w) as f32, (sum_y / sum_w) as f32, peak))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heatmap_with_blob(width: usize, height: usize, cx: usize, cy: usize) -> Vec<f32> {
        let mut map = vec![0.0f32; width * height];
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let x = cx as i32 + dx;
                let y = cy as i32 + dy;
                if x >= 0 && y >= 0 && x < width as i32 && y < height as i32 {
                    let distance = (dx * dx + dy * dy) as f32;
                    map[y as usize * width + x as usize] = 0.9 - distance * 0.08;
                }
            }
        }
        map
    }

    #[test]
    fn centroid_finds_blob_center() {
        let map = heatmap_with_blob(64, 64, 40, 12);
        let (x, y, peak) = blob_centroid(&map, 64, 64).expect("blob");
        assert!((x - 40.0).abs() < 0.5, "x={x}");
        assert!((y - 12.0).abs() < 0.5, "y={y}");
        assert!(peak > 0.8);
    }

    #[test]
    fn weak_channel_rejects() {
        let map = vec![0.1f32; 64 * 64];
        assert!(blob_centroid(&map, 64, 64).is_none());
    }

    #[test]
    fn largest_blob_wins_over_noise() {
        let mut map = heatmap_with_blob(64, 64, 40, 12);
        map[60 * 64 + 60] = 0.95;
        let (x, y, _) = blob_centroid(&map, 64, 64).expect("blob");
        assert!((x - 40.0).abs() < 0.5);
        assert!((y - 12.0).abs() < 0.5);
    }

    #[test]
    fn heatmaps_scale_to_full_image() {
        let (map_w, map_h) = (128usize, 128usize);
        let corners = [(16, 10), (112, 12), (114, 118), (14, 116)];
        let mut data = Vec::new();
        for (cx, cy) in corners {
            data.extend(heatmap_with_blob(map_w, map_h, cx, cy));
        }
        let (quad, confidence) = corners_from_heatmaps(&[1, 4, 128, 128], &data, 4000, 3000)
            .expect("shape ok")
            .expect("confident corners");
        assert!(confidence > 0.8, "confidence={confidence}");
        let expect = [
            Point::new(500.0, 234.4),
            Point::new(3500.0, 281.3),
            Point::new(3562.5, 2765.6),
            Point::new(437.5, 2718.8),
        ];
        for (point, target) in quad.points.iter().zip(expect) {
            assert!((point.x - target.x).abs() < 20.0, "{point:?} vs {target:?}");
            assert!((point.y - target.y).abs() < 20.0, "{point:?} vs {target:?}");
        }
    }

    /// Requires the bundled model; run with `--ignored`.
    #[test]
    #[ignore = "needs models/docaligner weights"]
    fn real_photo_corners_are_plausible() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/微信图片_20261210103913_445_2.jpg");
        let image = crate::image_io::load_rgba(&path).expect("testdata photo");
        let quad = detect_quad(&image).expect("model should find the page");
        let area = quad.area();
        let full = (image.width() * image.height()) as f32;
        assert!(area > full * 0.2 && area < full * 0.98, "area={area}");
    }
}
