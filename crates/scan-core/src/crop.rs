use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    pub fn is_full(self, width: u32, height: u32) -> bool {
        self.x == 0 && self.y == 0 && self.width == width && self.height == height
    }
}

fn luma(p: &Rgba<u8>) -> i32 {
    (299 * p[0] as i32 + 587 * p[1] as i32 + 114 * p[2] as i32) / 1000
}

/// Estimate the dominant paper color from a thin border band.
fn border_background(image: &RgbaImage) -> ([u8; 3], i32) {
    let (w, h) = image.dimensions();
    let band = ((w.min(h) as f32) * 0.02).clamp(3.0, 24.0) as u32;
    let mut samples = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if x < band || y < band || x + band >= w || y + band >= h {
                samples.push(*image.get_pixel(x, y));
            }
        }
    }
    if samples.is_empty() {
        return ([255, 255, 255], 255);
    }
    samples.sort_by_key(luma);
    let bg = samples[samples.len() / 2];
    ([bg[0], bg[1], bg[2]], luma(&bg))
}

/// Find the ink bounding box, ignoring isolated specks and keeping a margin.
pub fn auto_crop(image: &RgbaImage, margin_px: u32) -> Option<Rect> {
    let (w, h) = image.dimensions();
    if w < 16 || h < 16 {
        return None;
    }
    let (bg, bg_luma) = border_background(image);
    let diff_threshold = 24i32;

    let mut row_ink = vec![0u32; h as usize];
    let mut col_ink = vec![0u32; w as usize];
    for y in 0..h {
        for x in 0..w {
            let p = image.get_pixel(x, y);
            let d = (p[0] as i32 - bg[0] as i32)
                .abs()
                .max((p[1] as i32 - bg[1] as i32).abs())
                .max((p[2] as i32 - bg[2] as i32).abs())
                .max((luma(p) - bg_luma).abs());
            if d > diff_threshold {
                row_ink[y as usize] += 1;
                col_ink[x as usize] += 1;
            }
        }
    }

    let row_threshold = (w / 400).max(2);
    let col_threshold = (h / 400).max(2);
    let top = row_ink.iter().position(|&c| c > row_threshold)? as u32;
    let bottom = row_ink.iter().rposition(|&c| c > row_threshold)? as u32;
    let left = col_ink.iter().position(|&c| c > col_threshold)? as u32;
    let right = col_ink.iter().rposition(|&c| c > col_threshold)? as u32;

    let x0 = left.saturating_sub(margin_px);
    let y0 = top.saturating_sub(margin_px);
    let x1 = (right + margin_px).min(w - 1);
    let y1 = (bottom + margin_px).min(h - 1);
    let rect = Rect {
        x: x0,
        y: y0,
        width: x1.saturating_sub(x0) + 1,
        height: y1.saturating_sub(y0) + 1,
    };

    // Reject degenerate crops caused by a dark border or a single stamp.
    if rect.width < w / 4 || rect.height < h / 4 {
        return None;
    }
    Some(rect)
}

pub fn crop_rgba(image: &RgbaImage, rect: Rect) -> RgbaImage {
    let (w, h) = image.dimensions();
    let x = rect.x.min(w.saturating_sub(1));
    let y = rect.y.min(h.saturating_sub(1));
    let cw = rect.width.min(w - x).max(1);
    let ch = rect.height.min(h - y).max(1);
    image::imageops::crop_imm(image, x, y, cw, ch).to_image()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crops_uniform_border() {
        let mut img = RgbaImage::from_pixel(400, 500, Rgba([245, 245, 245, 255]));
        for y in 80..420 {
            for x in 60..340 {
                img.put_pixel(x, y, Rgba([20, 20, 20, 255]));
            }
        }
        let rect = auto_crop(&img, 5).unwrap();
        assert!((50..=60).contains(&rect.x), "{rect:?}");
        assert!((70..=80).contains(&rect.y), "{rect:?}");
        assert!((280..=300).contains(&rect.width), "{rect:?}");
        assert!((340..=360).contains(&rect.height), "{rect:?}");
    }

    #[test]
    fn blank_page_does_not_crop() {
        let img = RgbaImage::from_pixel(100, 100, Rgba([250, 250, 250, 255]));
        assert!(auto_crop(&img, 4).is_none());
    }
}
