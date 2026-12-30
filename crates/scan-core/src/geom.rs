use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub fn distance(self, other: Self) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }
}

/// Four page corners, ordered top-left, top-right, bottom-right, bottom-left.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quad {
    pub points: [Point; 4],
}

impl Quad {
    pub fn new(points: [Point; 4]) -> Self {
        Self {
            points: order_corners(points),
        }
    }

    pub fn full(width: f32, height: f32) -> Self {
        Self::new([
            Point::new(0.0, 0.0),
            Point::new(width, 0.0),
            Point::new(width, height),
            Point::new(0.0, height),
        ])
    }

    pub fn to_pixels(self, width: u32, height: u32) -> [Point; 4] {
        self.points.map(|p| {
            Point::new(
                p.x.clamp(0.0, 1.0) * width as f32,
                p.y.clamp(0.0, 1.0) * height as f32,
            )
        })
    }

    pub fn normalized(points: [Point; 4], width: u32, height: u32) -> Self {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        Self::new(points.map(|p| Point::new(p.x / w, p.y / h)))
    }

    pub fn area(self) -> f32 {
        let p = self.points;
        let mut sum = 0.0;
        for i in 0..4 {
            let j = (i + 1) % 4;
            sum += p[i].x * p[j].y - p[j].x * p[i].y;
        }
        (sum * 0.5).abs()
    }

    pub fn dest_size(self) -> (u32, u32) {
        let p = self.points;
        let width = p[0].distance(p[1]).max(p[3].distance(p[2]));
        let height = p[0].distance(p[3]).max(p[1].distance(p[2]));
        (
            width.round().clamp(8.0, 100_000.0) as u32,
            height.round().clamp(8.0, 100_000.0) as u32,
        )
    }

    pub fn is_reasonable(self, image_width: u32, image_height: u32) -> bool {
        let image_area = (image_width as f32) * (image_height as f32);
        let area = self.area();
        area > image_area * 0.05 && area < image_area * 0.999
    }
}

fn order_corners(points: [Point; 4]) -> [Point; 4] {
    let cx = points.iter().map(|p| p.x).sum::<f32>() / 4.0;
    let cy = points.iter().map(|p| p.y).sum::<f32>() / 4.0;

    let mut sorted = points;
    sorted.sort_by(|a, b| {
        let aa = (a.y - cy).atan2(a.x - cx);
        let bb = (b.y - cy).atan2(b.x - cx);
        aa.total_cmp(&bb)
    });

    // Rotate so the corner closest to the top-left is first.
    let start = (0..4)
        .min_by(|&a, &b| {
            let sa = sorted[a].x + sorted[a].y;
            let sb = sorted[b].x + sorted[b].y;
            sa.total_cmp(&sb)
        })
        .unwrap_or(0);
    [
        sorted[start % 4],
        sorted[(start + 1) % 4],
        sorted[(start + 2) % 4],
        sorted[(start + 3) % 4],
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct Homography {
    m: [f64; 9],
}

impl Homography {
    pub fn identity() -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    pub fn scale(factor: f32) -> Self {
        let s = factor as f64;
        Self {
            m: [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Maps `src` corners to `dst` corners (both in TL, TR, BR, BL order).
    pub fn from_quad_to_quad(src: [Point; 4], dst: [Point; 4]) -> Option<Self> {
        let mut a = [[0.0f64; 8]; 8];
        let mut b = [0.0f64; 8];
        for i in 0..4 {
            let x = src[i].x as f64;
            let y = src[i].y as f64;
            let u = dst[i].x as f64;
            let v = dst[i].y as f64;
            a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
            a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
            b[2 * i] = u;
            b[2 * i + 1] = v;
        }
        let h = solve_8x8(a, b)?;
        Some(Self {
            m: [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0],
        })
    }

    pub fn from_quad_to_rect(quad: [Point; 4], width: u32, height: u32) -> Option<Self> {
        let w = width as f32;
        let h = height as f32;
        Self::from_quad_to_quad(
            quad,
            [
                Point::new(0.0, 0.0),
                Point::new(w, 0.0),
                Point::new(w, h),
                Point::new(0.0, h),
            ],
        )
    }

    pub fn transform(&self, p: Point) -> Point {
        let x = p.x as f64;
        let y = p.y as f64;
        let d = self.m[6] * x + self.m[7] * y + self.m[8];
        if d.abs() < 1e-12 {
            return Point::new(f32::NAN, f32::NAN);
        }
        Point::new(
            ((self.m[0] * x + self.m[1] * y + self.m[2]) / d) as f32,
            ((self.m[3] * x + self.m[4] * y + self.m[5]) / d) as f32,
        )
    }

    /// Returns `next * self` (apply self first, then next).
    pub fn then(&self, next: &Self) -> Self {
        let mut m = [0.0f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = (0..3).map(|k| next.m[r * 3 + k] * self.m[k * 3 + c]).sum();
            }
        }
        Self { m }
    }

    pub fn inverse(&self) -> Option<Self> {
        let m = &self.m;
        let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        Some(Self {
            m: [
                (m[4] * m[8] - m[5] * m[7]) * inv_det,
                (m[2] * m[7] - m[1] * m[8]) * inv_det,
                (m[1] * m[5] - m[2] * m[4]) * inv_det,
                (m[5] * m[6] - m[3] * m[8]) * inv_det,
                (m[0] * m[8] - m[2] * m[6]) * inv_det,
                (m[2] * m[3] - m[0] * m[5]) * inv_det,
                (m[3] * m[7] - m[4] * m[6]) * inv_det,
                (m[1] * m[6] - m[0] * m[7]) * inv_det,
                (m[0] * m[4] - m[1] * m[3]) * inv_det,
            ],
        })
    }

    /// Rotate the image counter-clockwise by `degrees` around the origin,
    /// then translate so all content starts at (0, 0).
    pub fn rotate_ccw_expanded(degrees: f32, width: u32, height: u32) -> Self {
        let t = (degrees as f64) * PI / 180.0;
        let (s, c) = t.sin_cos();
        // Screen coordinates have y pointing down, so this is visually CCW.
        let rot = Self {
            m: [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0],
        };
        let corners = [
            Point::new(0.0, 0.0),
            Point::new(width as f32, 0.0),
            Point::new(width as f32, height as f32),
            Point::new(0.0, height as f32),
        ];
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        for p in corners {
            let q = rot.transform(p);
            min_x = min_x.min(q.x);
            min_y = min_y.min(q.y);
        }
        Self {
            m: [c, s, -min_x as f64, -s, c, -min_y as f64, 0.0, 0.0, 1.0],
        }
    }
}

fn solve_8x8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let pivot = (col..8).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let inv = 1.0 / a[col][col];
        for k in col..8 {
            a[col][k] *= inv;
        }
        b[col] *= inv;
        for row in 0..8 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            if factor.abs() < 1e-15 {
                continue;
            }
            for k in col..8 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    Some(b)
}

/// Warp RGBA with one inverse-mapped bilinear resample.
pub fn warp_rgba(
    src: &RgbaImage,
    forward: &Homography,
    dst_w: u32,
    dst_h: u32,
    background: Rgba<u8>,
) -> RgbaImage {
    let Some(inv) = forward.inverse() else {
        return RgbaImage::from_pixel(dst_w, dst_h, background);
    };
    warp_rgba_with_inverse(src, dst_w, dst_h, background, |p| inv.transform(p))
}

/// Warp RGBA using a caller-supplied destination-to-source mapping.
///
/// The mapping is evaluated once per destination pixel, so a perspective
/// correction and a non-projective dewarp field can share a single bilinear
/// resample.
pub fn warp_rgba_with_inverse<F>(
    src: &RgbaImage,
    dst_w: u32,
    dst_h: u32,
    background: Rgba<u8>,
    inverse: F,
) -> RgbaImage
where
    F: Fn(Point) -> Point + Sync,
{
    let mut out = RgbaImage::from_pixel(dst_w, dst_h, background);
    let src_w = src.width() as i64;
    let src_h = src.height() as i64;
    let stride = (dst_w as usize) * 4;

    out.as_mut()
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..dst_w as usize {
                let centre = Point::new(x as f32 + 0.5, y as f32 + 0.5);
                let p = inverse(centre);
                let px = inverse(Point::new(centre.x + 1.0, centre.y));
                let py = inverse(Point::new(centre.x, centre.y + 1.0));
                let footprint = px.distance(p).max(py.distance(p)).max(1.0);
                let mut colour = if footprint > 1.35 {
                    // Minification: integrate several bilinear taps so fine
                    // text and diagonal edges do not alias into moire.
                    let taps = (footprint.ceil() as usize).clamp(2, 4);
                    let step = 1.0 / taps as f32;
                    let mut sum = [0.0f32; 4];
                    for ty in 0..taps {
                        for tx in 0..taps {
                            let offset = Point::new(
                                centre.x + (tx as f32 + 0.5) * step - 0.5,
                                centre.y + (ty as f32 + 0.5) * step - 0.5,
                            );
                            let tap = inverse(offset);
                            let value = sample_bilinear(src, tap, background, src_w, src_h);
                            for c in 0..4 {
                                sum[c] += value[c];
                            }
                        }
                    }
                    let scale = 1.0 / (taps * taps) as f32;
                    sum.map(|value| value * scale)
                } else {
                    sample_lanczos3(src, p, background, src_w, src_h)
                };
                colour[3] = colour[3].clamp(0.0, 255.0);
                let i = x * 4;
                for (c, value) in colour.into_iter().enumerate() {
                    row[i + c] = value.round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}

fn sample_bilinear(
    src: &RgbaImage,
    p: Point,
    background: Rgba<u8>,
    src_w: i64,
    src_h: i64,
) -> [f32; 4] {
    let sx = p.x - 0.5;
    let sy = p.y - 0.5;
    let x0 = sx.floor();
    let y0 = sy.floor();
    let fx = sx - x0;
    let fy = sy - y0;
    let x0 = x0 as i64;
    let y0 = y0 as i64;
    let sample = |ix: i64, iy: i64| -> [f32; 4] {
        if ix < 0 || iy < 0 || ix >= src_w || iy >= src_h {
            [
                background[0] as f32,
                background[1] as f32,
                background[2] as f32,
                background[3] as f32,
            ]
        } else {
            let p = src.get_pixel(ix as u32, iy as u32);
            [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]
        }
    };
    let p00 = sample(x0, y0);
    let p10 = sample(x0 + 1, y0);
    let p01 = sample(x0, y0 + 1);
    let p11 = sample(x0 + 1, y0 + 1);
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = p00[c] * (1.0 - fx) + p10[c] * fx;
        let bottom = p01[c] * (1.0 - fx) + p11[c] * fx;
        out[c] = top * (1.0 - fy) + bottom * fy;
    }
    out
}

fn sample_lanczos3(
    src: &RgbaImage,
    p: Point,
    background: Rgba<u8>,
    src_w: i64,
    src_h: i64,
) -> [f32; 4] {
    let sx = p.x - 0.5;
    let sy = p.y - 0.5;
    let x0 = sx.floor() as i64;
    let y0 = sy.floor() as i64;
    let x_weights = lanczos_weights(sx - x0 as f32);
    let y_weights = lanczos_weights(sy - y0 as f32);
    let mut sum = [0.0f32; 4];
    for (ky, wy) in y_weights.into_iter().enumerate() {
        let iy = y0 + ky as i64 - 2;
        if wy == 0.0 {
            continue;
        }
        for (kx, wx) in x_weights.into_iter().enumerate() {
            let ix = x0 + kx as i64 - 2;
            let weight = wx * wy;
            if weight == 0.0 {
                continue;
            }
            let pixel = if ix < 0 || iy < 0 || ix >= src_w || iy >= src_h {
                [
                    background[0] as f32,
                    background[1] as f32,
                    background[2] as f32,
                    background[3] as f32,
                ]
            } else {
                let p = src.get_pixel(ix as u32, iy as u32);
                [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]
            };
            for c in 0..4 {
                sum[c] += pixel[c] * weight;
            }
        }
    }
    sum
}

fn lanczos3(x: f32) -> f32 {
    let x = x.abs();
    if x < 1e-6 {
        return 1.0;
    }
    if x >= 3.0 {
        return 0.0;
    }
    let pix = std::f32::consts::PI * x;
    3.0 * pix.sin() * (pix / 3.0).sin() / (pix * pix)
}

fn lanczos_weights(frac: f32) -> [f32; 6] {
    const TABLE_SIZE: usize = 2048;
    static TABLE: std::sync::OnceLock<Vec<[f32; 6]>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        (0..TABLE_SIZE)
            .map(|index| {
                let frac = index as f32 / TABLE_SIZE as f32;
                let mut weights = [0.0f32; 6];
                let mut total = 0.0f32;
                for (slot, weight) in weights.iter_mut().enumerate() {
                    let distance = frac - (slot as f32 - 2.0);
                    *weight = lanczos3(distance);
                    total += *weight;
                }
                if total.abs() > 1e-6 {
                    for weight in &mut weights {
                        *weight /= total;
                    }
                }
                weights
            })
            .collect()
    });
    let index =
        ((frac.clamp(0.0, 0.999_999) * TABLE_SIZE as f32).round() as usize).min(TABLE_SIZE - 1);
    table[index]
}

pub fn warp_quad(
    src: &RgbaImage,
    quad: &Quad,
    dst_w: u32,
    dst_h: u32,
    background: Rgba<u8>,
) -> Option<RgbaImage> {
    let h = Homography::from_quad_to_rect(quad.points, dst_w, dst_h)?;
    Some(warp_rgba(src, &h, dst_w, dst_h, background))
}

pub fn resize_long_edge(src: &RgbaImage, max_edge: u32) -> RgbaImage {
    let (w, h) = src.dimensions();
    let longest = w.max(h);
    if longest <= max_edge {
        return src.clone();
    }
    let scale = max_edge as f32 / longest as f32;
    let nw = ((w as f32 * scale).round() as u32).max(1);
    let nh = ((h as f32 * scale).round() as u32).max(1);
    image::imageops::resize(src, nw, nh, image::imageops::FilterType::Triangle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_corners_clockwise_from_top_left() {
        let q = Quad::new([
            Point::new(100.0, 100.0),
            Point::new(0.0, 0.0),
            Point::new(0.0, 100.0),
            Point::new(100.0, 0.0),
        ]);
        assert_eq!(q.points[0], Point::new(0.0, 0.0));
        assert_eq!(q.points[1], Point::new(100.0, 0.0));
        assert_eq!(q.points[2], Point::new(100.0, 100.0));
        assert_eq!(q.points[3], Point::new(0.0, 100.0));
    }

    #[test]
    fn homography_maps_corners_to_rect() {
        let src = [
            Point::new(10.0, 20.0),
            Point::new(210.0, 30.0),
            Point::new(220.0, 320.0),
            Point::new(5.0, 300.0),
        ];
        let h = Homography::from_quad_to_rect(src, 200, 300).unwrap();
        let expected = [
            Point::new(0.0, 0.0),
            Point::new(200.0, 0.0),
            Point::new(200.0, 300.0),
            Point::new(0.0, 300.0),
        ];
        for (p, e) in src.into_iter().zip(expected) {
            let got = h.transform(p);
            assert!((got.x - e.x).abs() < 0.01, "{got:?} != {e:?}");
            assert!((got.y - e.y).abs() < 0.01, "{got:?} != {e:?}");
        }
    }

    #[test]
    fn identity_warp_preserves_pixels() {
        let mut img = RgbaImage::new(8, 8);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = Rgba([x as u8 * 20, y as u8 * 20, 7, 255]);
        }
        let out = warp_rgba(&img, &Homography::identity(), 8, 8, Rgba([255; 4]));
        assert_eq!(img, out);
    }

    #[test]
    fn lanczos_keeps_single_pixel_edges_crisp() {
        let mut img = RgbaImage::from_pixel(96, 96, Rgba([245, 245, 245, 255]));
        for y in 20..76 {
            img.put_pixel(48, y, Rgba([5, 5, 5, 255]));
        }
        let out = warp_rgba(&img, &Homography::identity(), 96, 96, Rgba([255; 4]));
        assert_eq!(out.get_pixel(48, 48), &Rgba([5, 5, 5, 255]));
        assert_eq!(out.get_pixel(47, 48), &Rgba([245, 245, 245, 255]));
    }

    #[test]
    fn minification_supersamples_instead_of_aliasing() {
        let mut img = RgbaImage::new(128, 128);
        for (x, y, pixel) in img.enumerate_pixels_mut() {
            let value = if (x + y) % 2 == 0 { 0 } else { 255 };
            *pixel = Rgba([value, value, value, 255]);
        }
        let h = Homography::from_quad_to_rect(
            [
                Point::new(0.0, 0.0),
                Point::new(128.0, 0.0),
                Point::new(128.0, 128.0),
                Point::new(0.0, 128.0),
            ],
            64,
            64,
        )
        .unwrap();
        let out = warp_rgba(&img, &h, 64, 64, Rgba([255; 4]));
        let mean = out.pixels().map(|pixel| pixel[0] as f32).sum::<f32>()
            / (out.width() * out.height()) as f32;
        let variance = out
            .pixels()
            .map(|pixel| (pixel[0] as f32 - mean).powi(2))
            .sum::<f32>()
            / (out.width() * out.height()) as f32;
        assert!((mean - 127.5).abs() < 12.0, "mean {mean}");
        assert!(variance < 100.0, "variance {variance}");
    }
}
