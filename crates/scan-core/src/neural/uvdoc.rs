//! UVDoc neural dewarping (Verhoeven et al., SIGGRAPH Asia 2023, MIT).
//!
//! The bundled ONNX is a grid-only export of the original MIT checkpoint
//! (`models/uvdoc/export_mit_uvdoc.py`): input RGB `/255` NCHW squished to
//! 488×712, output a 45×31 backward sampling grid in `[-1, 1]` with
//! align-corners semantics (channel 0 = source x, channel 1 = source y).
//! The grid becomes a `MeshWarp`, so the correction still shares the single
//! perspective resample.

use super::{SessionSlot, UVDOC_MIT, run_float};
use crate::dewarp::MeshWarp;
use anyhow::{Result, bail};
use image::RgbaImage;
use ndarray::Array4;
use std::time::Instant;

const INPUT_W: u32 = 488;
const INPUT_H: u32 = 712;
const GRID_ROWS: usize = 45;
const GRID_COLS: usize = 31;
/// Pages that are already flat produce small residual grids; skip those.
/// Measured on the rectified interior grid (border rings excluded): flat
/// scans and synthetic pages sit around 0.02–0.03, curved photos ≥ 0.04.
const MIN_INNER_MEAN_DEVIATION: f32 = 0.035;
/// A flat page's residual grid is a smooth low-amplitude drift; a curved
/// page concentrates real displacement in part of the sheet. The 95th
/// percentile separates the two even when the means are close.
const MIN_INNER_P95_DEVIATION: f32 = 0.05;
/// Above this the model is extrapolating far outside its training
/// distribution (e.g. synthetic line art); keep the heuristic result.
const MAX_CORNER_DEVIATION: f32 = 0.20;
/// Refuse grids that would tear the page apart.
const MAX_MEAN_DEVIATION: f32 = 0.30;
const MAX_NODE_DEVIATION: f32 = 0.55;

static SESSION: SessionSlot = SessionSlot::new();

/// Guard statistics and timing of one UVDoc attempt (architecture review
/// M5/L6), so callers can surface why a page was or was not warped.
#[derive(Clone, Copy, Debug)]
pub struct MeshStats {
    pub inner_mean: f32,
    pub inner_p95: f32,
    pub max_deviation: f32,
    pub inference_ms: u64,
    pub applied: bool,
}

struct GridOutcome {
    mesh: Option<MeshWarp>,
    inner_mean: f32,
    inner_p95: f32,
    max_deviation: f32,
}

/// Whether the bundled model file exists (does not load it).
pub fn available() -> bool {
    super::find_model_file(&UVDOC_MIT).is_some()
}

/// Estimate a neural dewarp mesh from a rectified preview, or `None` when
/// the model is unavailable, the page looks flat, or the grid is implausible.
pub fn estimate_mesh(image: &RgbaImage, strength: f32) -> Option<MeshWarp> {
    estimate_mesh_report(image, strength).0
}

/// Like [`estimate_mesh`], but also reports guard statistics and inference
/// time. `None` stats mean no inference ran (strength 0, tiny image, or the
/// model/session is unavailable).
pub fn estimate_mesh_report(
    image: &RgbaImage,
    strength: f32,
) -> (Option<MeshWarp>, Option<MeshStats>) {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return (None, None);
    }
    let (width, height) = image.dimensions();
    if width < 32 || height < 32 {
        return (None, None);
    }
    let start = Instant::now();
    let result = SESSION.with(&UVDOC_MIT, 4, |session| {
        let small = image::imageops::resize(
            image,
            INPUT_W,
            INPUT_H,
            image::imageops::FilterType::Triangle,
        );
        let mut input = Array4::<f32>::zeros((1, 3, INPUT_H as usize, INPUT_W as usize));
        for (x, y, pixel) in small.enumerate_pixels() {
            for channel in 0..3 {
                input[[0, channel, y as usize, x as usize]] = pixel[channel] as f32 / 255.0;
            }
        }
        let (shape, data) = run_float(session, input)?;
        mesh_from_grid(&shape, &data, strength)
    });
    let inference_ms = start.elapsed().as_millis() as u64;
    let Some(result) = result else {
        return (None, None);
    };
    match result {
        Ok(outcome) => {
            let stats = MeshStats {
                inner_mean: outcome.inner_mean,
                inner_p95: outcome.inner_p95,
                max_deviation: outcome.max_deviation,
                inference_ms,
                applied: outcome.mesh.is_some(),
            };
            (outcome.mesh, Some(stats))
        }
        Err(error) => {
            eprintln!("UVDoc inference failed: {error:#}");
            (None, None)
        }
    }
}

fn mesh_from_grid(shape: &[i64], data: &[f32], strength: f32) -> Result<GridOutcome> {
    if shape.len() != 4
        || shape[0] != 1
        || shape[1] != 2
        || shape[2] as usize != GRID_ROWS
        || shape[3] as usize != GRID_COLS
        || data.len() != 2 * GRID_ROWS * GRID_COLS
    {
        bail!("unexpected UVDoc grid shape {shape:?}");
    }
    let mut samples_x = Vec::with_capacity(GRID_ROWS * GRID_COLS);
    let mut samples_y = Vec::with_capacity(GRID_ROWS * GRID_COLS);
    let mut inner_deviations = Vec::with_capacity((GRID_ROWS - 6) * (GRID_COLS - 6));
    let mut deviation_max = 0.0f32;
    for row in 0..GRID_ROWS {
        let v = row as f32 / (GRID_ROWS - 1) as f32;
        for col in 0..GRID_COLS {
            let u = col as f32 / (GRID_COLS - 1) as f32;
            let index = row * GRID_COLS + col;
            let gx = data[index];
            let gy = data[GRID_ROWS * GRID_COLS + index];
            if !gx.is_finite() || !gy.is_finite() {
                bail!("non-finite UVDoc grid sample");
            }
            let source_x = (gx + 1.0) * 0.5;
            let source_y = (gy + 1.0) * 0.5;
            let x = u + (source_x - u) * strength;
            let y = v + (source_y - v) * strength;
            let deviation = (x - u).abs().max((y - v).abs());
            deviation_max = deviation_max.max(deviation);
            let border = row == 0 || row == GRID_ROWS - 1 || col == 0 || col == GRID_COLS - 1;
            if border && deviation > MAX_CORNER_DEVIATION {
                return Ok(GridOutcome {
                    mesh: None,
                    inner_mean: 0.0,
                    inner_p95: 0.0,
                    max_deviation: deviation,
                });
            }
            if row >= 3 && row < GRID_ROWS - 3 && col >= 3 && col < GRID_COLS - 3 {
                inner_deviations.push(deviation);
            }
            samples_x.push(x.clamp(0.0, 1.0));
            samples_y.push(y.clamp(0.0, 1.0));
        }
    }
    inner_deviations.sort_by(f32::total_cmp);
    let inner_mean = inner_deviations.iter().sum::<f32>() / inner_deviations.len().max(1) as f32;
    let inner_p95 = inner_deviations
        .get((inner_deviations.len() as f32 * 0.95) as usize)
        .copied()
        .unwrap_or(0.0);
    if inner_mean < MIN_INNER_MEAN_DEVIATION
        || inner_p95 < MIN_INNER_P95_DEVIATION
        || inner_mean > MAX_MEAN_DEVIATION
        || deviation_max > MAX_NODE_DEVIATION
    {
        return Ok(GridOutcome {
            mesh: None,
            inner_mean,
            inner_p95,
            max_deviation: deviation_max,
        });
    }
    let mesh = MeshWarp::from_samples(GRID_COLS, GRID_ROWS, samples_x, samples_y)
        .ok_or_else(|| anyhow::anyhow!("invalid UVDoc mesh samples"))?;
    Ok(GridOutcome {
        mesh: Some(mesh),
        inner_mean,
        inner_p95,
        max_deviation: deviation_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_grid() -> Vec<f32> {
        let mut data = vec![0.0f32; 2 * GRID_ROWS * GRID_COLS];
        for row in 0..GRID_ROWS {
            for col in 0..GRID_COLS {
                let index = row * GRID_COLS + col;
                data[index] = col as f32 / (GRID_COLS - 1) as f32 * 2.0 - 1.0;
                data[GRID_ROWS * GRID_COLS + index] =
                    row as f32 / (GRID_ROWS - 1) as f32 * 2.0 - 1.0;
            }
        }
        data
    }

    fn shape() -> Vec<i64> {
        vec![1, 2, GRID_ROWS as i64, GRID_COLS as i64]
    }

    #[test]
    fn identity_grid_is_skipped() {
        let outcome = mesh_from_grid(&shape(), &identity_grid(), 1.0).expect("valid shape");
        assert!(outcome.mesh.is_none());
        assert!(outcome.inner_mean < MIN_INNER_MEAN_DEVIATION);
    }

    #[test]
    fn bowed_grid_maps_middle_down() {
        let mut data = identity_grid();
        for row in 0..GRID_ROWS {
            let v = row as f32 / (GRID_ROWS - 1) as f32;
            for col in 0..GRID_COLS {
                let u = col as f32 / (GRID_COLS - 1) as f32;
                let bow = 0.08 * (1.0 - (2.0 * u - 1.0).powi(2));
                data[row * GRID_COLS + col] = u * 2.0 - 1.0;
                data[GRID_ROWS * GRID_COLS + row * GRID_COLS + col] =
                    ((v + bow).clamp(0.0, 1.0)) * 2.0 - 1.0;
            }
        }
        let outcome = mesh_from_grid(&shape(), &data, 1.0).expect("valid shape");
        assert!(outcome.inner_mean >= MIN_INNER_MEAN_DEVIATION);
        assert!(outcome.inner_p95 >= MIN_INNER_P95_DEVIATION);
        let mesh = outcome.mesh.expect("bow should be accepted");
        let (x, y) = mesh.map(0.5, 0.5);
        assert!((x - 0.5).abs() < 0.01);
        assert!(y > 0.55, "y={y}");
        let (edge_x, edge_y) = mesh.map(0.0, 0.5);
        assert!((edge_x - 0.0).abs() < 0.01);
        assert!((edge_y - 0.5).abs() < 0.01);
    }

    #[test]
    fn strength_scales_the_correction() {
        let mut data = identity_grid();
        for row in 0..GRID_ROWS {
            for col in 0..GRID_COLS {
                let u = col as f32 / (GRID_COLS - 1) as f32;
                let bow = 0.24 * (1.0 - (2.0 * u - 1.0).powi(2));
                data[GRID_ROWS * GRID_COLS + row * GRID_COLS + col] += bow;
            }
        }
        let full = mesh_from_grid(&shape(), &data, 1.0).unwrap().mesh.unwrap();
        let half = mesh_from_grid(&shape(), &data, 0.5).unwrap().mesh.unwrap();
        let (_, y_full) = full.map(0.5, 0.5);
        let (_, y_half) = half.map(0.5, 0.5);
        assert!((y_full - 0.62).abs() < 0.01, "y_full={y_full}");
        assert!((y_half - 0.56).abs() < 0.01, "y_half={y_half}");
    }

    #[test]
    fn explosive_grid_is_rejected() {
        let mut data = identity_grid();
        for value in &mut data {
            *value *= 3.0;
        }
        let outcome = mesh_from_grid(&shape(), &data, 1.0).unwrap();
        assert!(outcome.mesh.is_none());
        assert!(outcome.max_deviation > MAX_CORNER_DEVIATION);
    }

    #[test]
    fn wrong_shape_is_an_error() {
        assert!(mesh_from_grid(&[1, 3, 45, 31], &identity_grid(), 1.0).is_err());
    }

    /// Requires the bundled model; run with `--ignored`.
    #[test]
    #[ignore = "needs models/uvdoc weights"]
    fn demo_book_spread_produces_a_mesh() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/book_spread.jpg");
        let image = crate::image_io::load_rgba(&path).expect("testdata spread");
        let mesh = estimate_mesh(&image, 1.0).expect("curved spread should dewarp");
        let (x, y) = mesh.map(0.5, 0.5);
        assert!((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y));
    }
}
