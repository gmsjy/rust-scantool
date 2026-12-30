//! PP-OCRv6 OCR adapter.
//!
//! The OCR result of a page is a list of line-level words with quadrilateral
//! boxes. Coordinates are in the input image's pixel space (top-left origin),
//! which matches `process_image` output and makes PDF text-layer placement
//! straightforward.

use crate::geom::{Point, Quad};
use anyhow::{Context, Result};
use image::{RgbImage, RgbaImage};
use oar_ocr::prelude::{OAROCR, OAROCRBuilder, PpOcrV6Size};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OcrModel {
    V6Tiny,
    V6Small,
    V6Medium,
}

impl Default for OcrModel {
    fn default() -> Self {
        Self::V6Small
    }
}

impl OcrModel {
    fn size(self) -> PpOcrV6Size {
        match self {
            Self::V6Tiny => PpOcrV6Size::Tiny,
            Self::V6Small => PpOcrV6Size::Small,
            Self::V6Medium => PpOcrV6Size::Medium,
        }
    }

    fn dir_name(self) -> &'static str {
        match self {
            Self::V6Tiny => "ppocrv6-tiny",
            Self::V6Small => "ppocrv6-small",
            Self::V6Medium => "ppocrv6-medium",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrWord {
    pub text: String,
    pub quad: Quad,
    pub confidence: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OcrPage {
    pub words: Vec<OcrWord>,
}

impl OcrPage {
    pub fn text(&self) -> String {
        self.words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

/// Build a PP-OCRv6 pipeline and recognize pages.
pub struct PaddleOcr {
    engine: OAROCR,
}

/// Initialize the process-wide ONNX Runtime environment shared by OCR and
/// the neural helpers. Call once at startup; later calls return the same
/// environment. Keeps environment ownership explicit (architecture review H4).
pub fn init_onnx_environment() -> Result<()> {
    oar_ocr_core::core::inference::initialize_ort_environment()
        .map(|_| ())
        .map_err(|error| anyhow::anyhow!("ONNX Runtime environment: {error}"))
}

impl PaddleOcr {
    pub fn new(model: OcrModel) -> Result<Self> {
        let builder = if let Some(dir) = local_model_dir(model) {
            OAROCRBuilder::new(
                dir.join("det.onnx"),
                dir.join("rec.onnx"),
                dir.join("dict.txt"),
            )
        } else {
            OAROCRBuilder::pp_ocrv6(model.size())
        };
        let engine = builder
            .return_word_box(true)
            .build()
            .context("build PP-OCRv6 pipeline")?;
        Ok(Self { engine })
    }

    /// Process-wide engine cache (architecture review M3): building the
    /// PP-OCRv6 pipeline loads tens of MB of weights, so exports and page
    /// OCR jobs share one engine per model instead of rebuilding per job.
    /// The mutex serializes recognition; the ORT environment is shared.
    pub fn shared(model: OcrModel) -> Result<Arc<Mutex<Self>>> {
        type EngineSlot = Mutex<Option<Result<Arc<Mutex<PaddleOcr>>, String>>>;
        static TINY: EngineSlot = Mutex::new(None);
        static SMALL: EngineSlot = Mutex::new(None);
        static MEDIUM: EngineSlot = Mutex::new(None);
        let slot: &EngineSlot = match model {
            OcrModel::V6Tiny => &TINY,
            OcrModel::V6Small => &SMALL,
            OcrModel::V6Medium => &MEDIUM,
        };
        let mut guard = slot.lock().unwrap_or_else(|poison| poison.into_inner());
        if let Some(cached) = guard.as_ref() {
            return cached
                .clone()
                .map_err(|error| anyhow::anyhow!("OCR engine unavailable: {error}"));
        }
        let built = Self::new(model)
            .map(|engine| Arc::new(Mutex::new(engine)))
            .map_err(|error| format!("{error:#}"));
        *guard = Some(built.clone());
        built.map_err(|error| anyhow::anyhow!("OCR engine unavailable: {error}"))
    }

    /// Recognize through the shared engine (see [`PaddleOcr::shared`]).
    pub fn recognize_shared(model: OcrModel, image: &RgbaImage) -> Result<OcrPage> {
        let engine = Self::shared(model)?;
        let engine = engine.lock().unwrap_or_else(|poison| poison.into_inner());
        engine.recognize(image)
    }

    pub fn recognize(&self, image: &RgbaImage) -> Result<OcrPage> {
        let rgb: RgbImage = image::DynamicImage::ImageRgba8(image.clone()).into_rgb8();
        let results = self.engine.predict(vec![rgb]).context("run PP-OCRv6")?;
        let result = results.into_iter().next().context("OCR returned no page")?;
        let mut words = Vec::new();
        for region in result.text_regions {
            let Some(text) = region.text.as_deref() else {
                continue;
            };
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            let confidence = region.confidence.unwrap_or(0.0);
            let quad = quad_from_points(&region.bounding_box.points);
            words.push(OcrWord {
                text: text.to_string(),
                quad,
                confidence,
            });
        }
        words.sort_by(|a, b| {
            let ay = a.quad.points.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            let by = b.quad.points.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            ay.total_cmp(&by).then_with(|| {
                let ax = a.quad.points.iter().map(|p| p.x).fold(f32::MAX, f32::min);
                let bx = b.quad.points.iter().map(|p| p.x).fold(f32::MAX, f32::min);
                ax.total_cmp(&bx)
            })
        });
        Ok(OcrPage { words })
    }
}

/// Look for a bundled model under `SCANTOOL_OCR_DIR`, the executable folder,
/// or `models/` in the current working directory.
fn local_model_dir(model: OcrModel) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Some(dir) = std::env::var_os("SCANTOOL_OCR_DIR") {
        roots.push(PathBuf::from(dir));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        roots.push(parent.join("models"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join("models"));
    }
    for root in roots {
        let dir = root.join(model.dir_name());
        if dir.join("det.onnx").is_file()
            && dir.join("rec.onnx").is_file()
            && dir.join("dict.txt").is_file()
        {
            return Some(dir);
        }
    }
    None
}

fn quad_from_points(points: &[oar_ocr::processors::Point]) -> Quad {
    if points.is_empty() {
        return Quad::new([
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
        ]);
    }
    if points.len() >= 4 {
        return Quad::new([
            Point::new(points[0].x, points[0].y),
            Point::new(points[1].x, points[1].y),
            Point::new(points[2].x, points[2].y),
            Point::new(points[3].x, points[3].y),
        ]);
    }
    let min_x = points.iter().map(|p| p.x).fold(f32::MAX, f32::min);
    let min_y = points.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    let max_x = points.iter().map(|p| p.x).fold(f32::MIN, f32::max);
    let max_y = points.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    Quad::new([
        Point::new(min_x, min_y),
        Point::new(max_x, min_y),
        Point::new(max_x, max_y),
        Point::new(min_x, max_y),
    ])
}

/// Attach OCR text to an export page. Returns `None` when OCR is disabled.
pub fn recognize_export_image(image: &RgbaImage, model: OcrModel) -> Result<Option<Arc<OcrPage>>> {
    Ok(Some(Arc::new(PaddleOcr::recognize_shared(model, image)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_page_joins_words_with_newlines() {
        let page = OcrPage {
            words: vec![
                OcrWord {
                    text: "hello".into(),
                    quad: Quad::full(1.0, 1.0),
                    confidence: 0.9,
                },
                OcrWord {
                    text: "world".into(),
                    quad: Quad::full(1.0, 1.0),
                    confidence: 0.8,
                },
            ],
        };
        assert_eq!(page.text(), "hello\nworld");
        assert!(!page.is_empty());
    }

    #[test]
    fn empty_page_is_empty() {
        assert!(OcrPage::default().is_empty());
    }

    #[test]
    fn model_dirs_are_stable() {
        assert_eq!(OcrModel::V6Tiny.dir_name(), "ppocrv6-tiny");
        assert_eq!(OcrModel::V6Small.dir_name(), "ppocrv6-small");
    }
}
