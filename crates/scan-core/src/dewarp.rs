//! Text-line based vertical dewarping.
//!
//! Folded or curved pages make text rows drift up/down and change their
//! spacing across the width. We analyse narrow vertical strips, match text
//! rows against a reference profile, and build a monotonic source-y map for
//! every strip. The map is applied inside the perspective warp, so the page
//! is still resampled only once.

use image::GrayImage;

const NODES: usize = 33;
const STRIPS: usize = 48;

/// A smooth, per-column monotonic mapping from destination y to source y.
pub struct ColumnWarp {
    /// `strips * NODES` samples, row-major by strip.
    grid: Vec<f32>,
    max_deviation: f32,
}

/// A smoothly varying 2D remap for photographed book spreads and folded pages.
///
/// The horizontal component models paper compressed near a gutter or fold;
/// the vertical component keeps the text-row correction of `ColumnWarp`.
pub struct MeshWarp {
    cols: usize,
    rows: usize,
    samples_x: Vec<f32>,
    samples_y: Vec<f32>,
}

impl MeshWarp {
    /// Build a mesh from row-major fractional source coordinates.
    ///
    /// Used by the neural UVDoc path; samples are clamped to the page.
    pub fn from_samples(
        cols: usize,
        rows: usize,
        samples_x: Vec<f32>,
        samples_y: Vec<f32>,
    ) -> Option<Self> {
        if cols < 2 || rows < 2 {
            return None;
        }
        if samples_x.len() != cols * rows || samples_y.len() != cols * rows {
            return None;
        }
        if samples_x
            .iter()
            .chain(samples_y.iter())
            .any(|value| !value.is_finite())
        {
            return None;
        }
        Some(Self {
            cols,
            rows,
            samples_x: samples_x.iter().map(|v| v.clamp(0.0, 1.0)).collect(),
            samples_y: samples_y.iter().map(|v| v.clamp(0.0, 1.0)).collect(),
        })
    }

    pub fn map(&self, x_frac: f32, y_frac: f32) -> (f32, f32) {
        let x = x_frac.clamp(0.0, 1.0);
        let y = y_frac.clamp(0.0, 1.0);
        let gx = x * (self.cols - 1) as f32;
        let gy = y * (self.rows - 1) as f32;
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(self.cols - 1);
        let y1 = (y0 + 1).min(self.rows - 1);
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;
        let sample = |samples: &[f32], col: usize, row: usize| samples[row * self.cols + col];
        let bilinear = |samples: &[f32]| {
            let top = sample(samples, x0, y0) * (1.0 - tx) + sample(samples, x1, y0) * tx;
            let bottom = sample(samples, x0, y1) * (1.0 - tx) + sample(samples, x1, y1) * tx;
            top * (1.0 - ty) + bottom * ty
        };
        (bilinear(&self.samples_x), bilinear(&self.samples_y))
    }
}

/// Estimate a conservative 2D book-curve correction from a rectified preview.
///
/// Horizontal gutter compression is inferred from a dark central band. The
/// vertical component reuses the text-row warp when enough text is present.
/// `gutter` is an optional normalized x position; when omitted, a central
/// fold is assumed and rejected unless the dark-band evidence is strong.
pub fn estimate_mesh_warp(
    gray: &GrayImage,
    gutter: Option<f32>,
    strength: f32,
) -> Option<MeshWarp> {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return None;
    }
    let column_warp = estimate_column_warp(gray);
    let (w, h) = gray.dimensions();
    let cols = 33usize;
    let rows = 17usize;
    let fold = gutter.unwrap_or(0.5).clamp(0.12, 0.88);

    let band_width = (w as f32 * 0.035).max(3.0);
    let band = band_width.round().max(1.0) as u32;
    let y0 = (h / 8).max(1);
    let y1 = h.saturating_sub(y0).max(y0 + 1);
    let mut darkness = vec![0f32; w as usize];
    for x in 0..w {
        let mut sum = 0f32;
        for y in y0..y1 {
            let value = gray.get_pixel(x, y)[0] as f32;
            if value < 110.0 {
                sum += (110.0 - value) / 110.0;
            }
        }
        darkness[x as usize] = sum / (y1 - y0) as f32;
    }
    smooth_in_place(&mut darkness, band as usize / 2 + 1);
    let centre = (fold * w as f32).round().clamp(1.0, w as f32 - 2.0) as u32;
    let side = (w as f32 * 0.09).round().max(4.0) as u32;
    let left_x = centre.saturating_sub(side);
    let right_x = (centre + side).min(w - 1);
    let gutter_dark = darkness[centre as usize];
    let side_dark = (darkness[left_x as usize] + darkness[right_x as usize]) * 0.5;
    let evidence = gutter_dark - side_dark;

    let has_fold = evidence > 0.035;
    let mut samples_x = Vec::with_capacity(cols * rows);
    let mut samples_y = Vec::with_capacity(cols * rows);
    for row in 0..rows {
        let v = row as f32 / (rows - 1) as f32;
        for col in 0..cols {
            let u = col as f32 / (cols - 1) as f32;
            let fade = smoothstep(0.0, 0.16, u) * smoothstep(0.0, 0.16, 1.0 - u);
            let y_source = column_warp
                .as_ref()
                .map(|warp| warp.map_y_frac(u, v))
                .unwrap_or(v);
            let vertical = v + (y_source - v) * strength;

            let mut horizontal = u;
            if has_fold {
                let distance = (u - fold).abs();
                let width = 0.30f32;
                if distance < width {
                    let profile = (1.0 - distance / width).cos();
                    let signed = if u < fold { -1.0 } else { 1.0 };
                    let amount = 0.055 * evidence.min(0.28) / 0.28;
                    horizontal += signed * profile * amount * strength * fade;
                }
            }
            samples_x.push(horizontal.clamp(0.0, 1.0));
            samples_y.push(vertical.clamp(0.0, 1.0));
        }
    }

    let moved = samples_x
        .iter()
        .zip(samples_y.iter())
        .enumerate()
        .any(|(index, (x, y))| {
            let u = (index % cols) as f32 / (cols - 1) as f32;
            let v = (index / cols) as f32 / (rows - 1) as f32;
            (x - u).abs() > 1e-3 || (y - v).abs() > 1e-3
        });
    if !moved {
        return None;
    }
    Some(MeshWarp {
        cols,
        rows,
        samples_x,
        samples_y,
    })
}

impl ColumnWarp {
    pub fn map_y_frac(&self, x_frac: f32, y_frac: f32) -> f32 {
        let gx = (x_frac.clamp(0.0, 1.0) * (STRIPS - 1) as f32).min((STRIPS - 1) as f32);
        let x0 = gx.floor() as usize;
        let x1 = (x0 + 1).min(STRIPS - 1);
        let tx = gx - x0 as f32;

        let gy = (y_frac.clamp(0.0, 1.0) * (NODES - 1) as f32).min((NODES - 1) as f32);
        let y0 = gy.floor() as usize;
        let y1 = (y0 + 1).min(NODES - 1);
        let ty = gy - y0 as f32;

        let a = self.grid[x0 * NODES + y0] * (1.0 - ty) + self.grid[x0 * NODES + y1] * ty;
        let b = self.grid[x1 * NODES + y0] * (1.0 - ty) + self.grid[x1 * NODES + y1] * ty;
        a * (1.0 - tx) + b * tx
    }

    pub fn max_deviation(&self) -> f32 {
        self.max_deviation
    }
}

/// Estimate a dewarp field from a rectified grayscale preview.
///
/// Returns `None` when the page already looks flat, when there is not enough
/// text to track, or when the result would be too aggressive.
pub fn estimate_column_warp(gray: &GrayImage) -> Option<ColumnWarp> {
    let (w, h) = gray.dimensions();
    if w < 120 || h < 200 {
        return None;
    }
    let hf = h as f32;
    let threshold = imageproc::contrast::otsu_level(gray).clamp(40, 210);

    let strips = STRIPS;
    let mut profiles = vec![vec![0.0f32; h as usize]; strips];
    let mut ink_fraction = vec![0.0f32; strips];
    for s in 0..strips {
        let x0 = s * w as usize / strips;
        let x1 = ((s + 1) * w as usize / strips).max(x0 + 1);
        let inv = 1.0 / (x1 - x0) as f32;
        let mut ink = 0u32;
        for y in 0..h as usize {
            let mut count = 0u32;
            for x in x0..x1 {
                if gray.get_pixel(x as u32, y as u32)[0] < threshold {
                    count += 1;
                }
            }
            ink += count;
            profiles[s][y] = count as f32 * inv;
        }
        ink_fraction[s] = ink as f32 / (h as f32 * (x1 - x0) as f32);
        smooth_in_place(&mut profiles[s], 2);
    }

    let reference = median_profile(&profiles);
    let ref_peaks = find_peaks(&reference, h);
    if ref_peaks.len() < 4 {
        return None;
    }

    let mut nodes: Vec<Option<[f32; NODES]>> = vec![None; strips];
    let mut quality = vec![0.0f32; strips];
    for s in 0..strips {
        if ink_fraction[s] < 0.004 {
            continue;
        }
        let peaks = find_peaks(&profiles[s], h);
        if peaks.len() < 4 {
            continue;
        }
        let pairs = align_peaks(&ref_peaks, &peaks, h);
        if pairs.len() < 5 {
            continue;
        }
        let span = pairs.last().unwrap().1 - pairs.first().unwrap().1;
        if span < hf * 0.15 {
            continue;
        }
        nodes[s] = Some(build_nodes(&pairs, hf));
        quality[s] = pairs.len() as f32;
    }

    let valid = nodes.iter().filter(|n| n.is_some()).count();
    if valid < strips / 4 {
        return None;
    }

    // Smooth across strips, weighted by match quality, and fill gaps.
    let mut grid = vec![0.0f32; strips * NODES];
    let mut max_deviation = 0.0f32;
    for s in 0..strips {
        let window = 3i32;
        for k in 0..NODES {
            let identity = k as f32 / (NODES - 1) as f32;
            let mut sum = 0.0f32;
            let mut weight = 0.0f32;
            for d in -window..=window {
                let ns = s as i32 + d;
                if ns < 0 || ns >= strips as i32 {
                    continue;
                }
                if let Some(values) = &nodes[ns as usize] {
                    let wgt = quality[ns as usize] * gaussian(d as f32 / 1.6);
                    sum += values[k] * wgt;
                    weight += wgt;
                }
            }
            let value = if weight > 0.0 { sum / weight } else { identity };
            // Taper to identity at the left/right paper edges so the page
            // outline stays straight.
            let x = s as f32 / (strips - 1) as f32;
            let edge = smoothstep(0.0, 0.06, x) * smoothstep(0.0, 0.06, 1.0 - x);
            let value = identity + (value.clamp(0.0, 1.0) - identity) * edge;
            grid[s * NODES + k] = value;
            max_deviation = max_deviation.max((value - identity).abs());
        }
        // Keep the mapping strictly increasing along y.
        for k in 1..NODES {
            if grid[s * NODES + k] <= grid[s * NODES + k - 1] {
                grid[s * NODES + k] = grid[s * NODES + k - 1] + 0.0005;
            }
        }
    }

    if max_deviation < 0.0035 {
        return None;
    }
    Some(ColumnWarp {
        grid,
        max_deviation,
    })
}

fn median_profile(profiles: &[Vec<f32>]) -> Vec<f32> {
    let h = profiles[0].len();
    let mut out = vec![0.0f32; h];
    let mut column = Vec::with_capacity(profiles.len());
    for y in 0..h {
        column.clear();
        column.extend(profiles.iter().map(|p| p[y]));
        column.sort_by(|a, b| a.total_cmp(b));
        out[y] = column[column.len() / 2];
    }
    smooth_in_place(&mut out, 2);
    out
}

fn smooth_in_place(values: &mut [f32], radius: usize) {
    if values.len() < 3 || radius == 0 {
        return;
    }
    let original = values.to_vec();
    let len = original.len();
    for i in 0..len {
        let lo = i.saturating_sub(radius);
        let hi = (i + radius).min(len - 1);
        let mut sum = 0.0;
        for v in &original[lo..=hi] {
            sum += *v;
        }
        values[i] = sum / (hi - lo + 1) as f32;
    }
}

fn find_peaks(profile: &[f32], height: u32) -> Vec<f32> {
    let max = profile.iter().copied().fold(0.0f32, f32::max);
    if max <= 0.0 {
        return Vec::new();
    }
    let average = profile.iter().sum::<f32>() / profile.len() as f32;
    let min_distance = (height as f32 / 140.0).max(4.0);
    let mut peaks: Vec<(f32, f32)> = Vec::new();
    for y in 2..profile.len() - 2 {
        let value = profile[y];
        if value <= profile[y - 1]
            || value < profile[y + 1]
            || value < max * 0.12
            || value < average * 1.15
        {
            continue;
        }
        let denominator = profile[y - 1] - 2.0 * value + profile[y + 1];
        let offset = if denominator.abs() > 1e-6 {
            (0.5 * (profile[y - 1] - profile[y + 1]) / denominator).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        peaks.push((y as f32 + offset, value));
    }
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut filtered: Vec<(f32, f32)> = Vec::new();
    for peak in peaks {
        if let Some(last) = filtered.last_mut()
            && peak.0 - last.0 < min_distance
        {
            if peak.1 > last.1 {
                *last = peak;
            }
            continue;
        }
        filtered.push(peak);
    }
    filtered.into_iter().map(|(p, _)| p).collect()
}

/// Dynamic-programming alignment of ordered row positions. Allows gaps so a
/// folded panel can be shifted by several rows without derailing the rest.
fn align_peaks(reference: &[f32], peaks: &[f32], height: u32) -> Vec<(f32, f32)> {
    let n = reference.len();
    let m = peaks.len();
    let sigma = height as f32 * 0.012;
    let skip = 0.55f32;
    let limit = height as f32 * 0.09;
    let mut cost = vec![vec![f32::INFINITY; m + 1]; n + 1];
    let mut choice = vec![vec![0u8; m + 1]; n + 1];
    cost[0][0] = 0.0;
    for i in 0..=n {
        for j in 0..=m {
            let current = cost[i][j];
            if !current.is_finite() {
                continue;
            }
            if i < n {
                let value = current + skip;
                if value < cost[i + 1][j] {
                    cost[i + 1][j] = value;
                    choice[i + 1][j] = 1;
                }
            }
            if j < m {
                let value = current + skip;
                if value < cost[i][j + 1] {
                    cost[i][j + 1] = value;
                    choice[i][j + 1] = 2;
                }
            }
            if i < n && j < m {
                let dy = peaks[j] - reference[i];
                if dy.abs() <= limit {
                    let value = current + (dy * dy) / (2.0 * sigma * sigma);
                    if value < cost[i + 1][j + 1] {
                        cost[i + 1][j + 1] = value;
                        choice[i + 1][j + 1] = 3;
                    }
                }
            }
        }
    }
    let mut pairs = Vec::new();
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        match choice[i][j] {
            3 => {
                pairs.push((reference[i - 1], peaks[j - 1]));
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            2 => j -= 1,
            _ => break,
        }
    }
    pairs.reverse();
    pairs
}

fn build_nodes(pairs: &[(f32, f32)], height: f32) -> [f32; NODES] {
    let mut points: Vec<(f32, f32)> = Vec::with_capacity(pairs.len() + 2);
    points.push((0.0, 0.0));
    for (ref_y, src_y) in pairs {
        points.push((ref_y / height, src_y / height));
    }
    points.push((1.0, 1.0));
    // Ensure strictly increasing coordinates (endpoints may duplicate).
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    points.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-4);

    let mut nodes = [0.0f32; NODES];
    for k in 0..NODES {
        let t = k as f32 / (NODES - 1) as f32;
        let mut idx = 0;
        while idx + 1 < points.len() && points[idx + 1].0 < t {
            idx += 1;
        }
        let (x0, y0) = points[idx];
        let (x1, y1) = if idx + 1 < points.len() {
            points[idx + 1]
        } else {
            (1.0, 1.0)
        };
        let value = if (x1 - x0).abs() < 1e-5 {
            y0
        } else {
            y0 + (t - x0) / (x1 - x0) * (y1 - y0)
        };
        nodes[k] = value;
    }
    nodes[0] = 0.0;
    nodes[NODES - 1] = 1.0;
    for k in 1..NODES {
        if nodes[k] <= nodes[k - 1] {
            nodes[k] = nodes[k - 1] + 0.0005;
        }
        // Do not let one noisy column tear the image apart.
        nodes[k] = nodes[k].clamp(0.0, 1.0);
    }
    nodes
}

fn gaussian(x: f32) -> f32 {
    (-0.5 * x * x).exp()
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn curved_page(shift: &dyn Fn(f32) -> f32) -> GrayImage {
        let (w, h) = (480, 640);
        let mut img = GrayImage::from_pixel(w, h, Luma([245]));
        for line in 0..14 {
            let base = 40.0 + line as f32 * 40.0;
            for x in 40..w - 40 {
                let dx = (x as f32 / w as f32 - 0.5) * 2.0;
                let y = (base + shift(dx)).round() as i32;
                for yy in y..(y + 8).min(h as i32) {
                    img.put_pixel(x, yy as u32, Luma([25]));
                }
            }
        }
        img
    }

    #[test]
    fn straight_page_needs_no_dewarp() {
        let img = curved_page(&|_| 0.0);
        assert!(estimate_column_warp(&img).is_none());
    }

    #[test]
    fn estimates_and_inverts_a_bowed_page() {
        // Text rows bow down in the middle by ~40 px.
        let img = curved_page(&|x| 40.0 * (1.0 - x * x));
        let warp = estimate_column_warp(&img).expect("bow should be detected");
        let middle = warp.map_y_frac(0.5, 0.5);
        assert!(warp.max_deviation() > 0.01);
        // At the middle the source is lower than the destination, at the
        // edges the map is close to identity.
        assert!(middle > 0.505);
        assert!((warp.map_y_frac(0.02, 0.5) - 0.5).abs() < 0.03);
    }

    #[test]
    fn straight_page_needs_no_mesh() {
        let img = curved_page(&|_| 0.0);
        assert!(estimate_mesh_warp(&img, None, 0.85).is_none());
    }

    #[test]
    fn estimates_mesh_for_bowed_text_page() {
        let img = curved_page(&|x| 40.0 * (1.0 - x * x));
        let warp = estimate_mesh_warp(&img, None, 0.85).expect("mesh should be detected");
        let (x, y) = warp.map(0.5, 0.5);
        assert!((x - 0.5).abs() < 0.02);
        assert!((y - 0.5).abs() > 0.005);
    }
}
