//! Non-destructive scan project serialization.
//!
//! A project stores source image paths plus all per-page edits, so a book can
//! be resumed across sessions without duplicating images or baking changes
//! into the originals.

use crate::geom::Quad;
use crate::layout::{FitMode, Padding, PageSize};
use crate::ocr::{OcrModel, OcrPage};
use crate::pipeline::{CropMode, DeskewMode, EnhanceOptions};
use crate::scene::SceneKind;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const PROJECT_VERSION: u32 = 1;

fn default_mesh_strength() -> f32 {
    0.85
}

/// Provenance of the stored page quad (architecture review M6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuadSource {
    #[default]
    Classic,
    Neural,
    Manual,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImagePageState {
    pub path: PathBuf,
    pub quad: Quad,
    #[serde(default)]
    pub quad_source: QuadSource,
    #[serde(default)]
    pub quad_confidence: Option<f32>,
    pub deskew: DeskewMode,
    pub crop: CropMode,
    pub enhance: EnhanceOptions,
    pub dewarp: bool,
    #[serde(default)]
    pub gutter: Option<f32>,
    #[serde(default = "default_mesh_strength")]
    pub mesh_strength: f32,
    #[serde(default)]
    pub neural_dewarp: bool,
    #[serde(default)]
    pub scene: SceneKind,
    #[serde(default)]
    pub scene_confidence: f32,
    #[serde(default)]
    pub scene_applied: bool,
    #[serde(default)]
    pub page_size: PageSize,
    #[serde(default)]
    pub fit: FitMode,
    #[serde(default)]
    pub padding: Padding,
    #[serde(default)]
    pub ocr_page: Option<OcrPage>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdfPageState {
    pub path: PathBuf,
    pub page_number: usize,
    pub rotation: i32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PageState {
    Image(ImagePageState),
    Pdf(PdfPageState),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputPreset {
    High,
    Balanced,
    Small,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bookmark {
    pub title: String,
    /// One-based page number in the final export order.
    pub page: usize,
    /// Stable id of the bookmarked page (architecture review M2). `None`
    /// for legacy projects; the app rebinds those by position on load.
    #[serde(default)]
    pub page_id: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub version: u32,
    pub name: String,
    pub preset: OutputPreset,
    pub lossless: bool,
    pub grayscale: bool,
    pub g4: bool,
    #[serde(default)]
    pub ocr: bool,
    #[serde(default)]
    pub ocr_model: OcrModel,
    pub pages: Vec<PageState>,
    pub bookmarks: Vec<Bookmark>,
}

impl Project {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            version: PROJECT_VERSION,
            name: name.into(),
            preset: OutputPreset::Balanced,
            lossless: false,
            grayscale: false,
            g4: false,
            ocr: false,
            ocr_model: OcrModel::default(),
            pages: Vec::new(),
            bookmarks: Vec::new(),
        }
    }

    /// Load a project. Relative paths are resolved against the project file's
    /// parent directory so moving a project folder together with its scans works.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut project = Self::load_raw(path)?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        for page in &mut project.pages {
            match page {
                PageState::Image(p) => {
                    if p.path.is_relative() {
                        p.path = base.join(&p.path);
                    }
                }
                PageState::Pdf(p) => {
                    if p.path.is_relative() {
                        p.path = base.join(&p.path);
                    }
                }
            }
        }
        Ok(project)
    }

    /// Load without resolving relative paths (used to inspect stored form).
    pub fn load_raw(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes =
            std::fs::read(path).with_context(|| format!("read project {}", path.display()))?;
        let project: Project = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse project {}", path.display()))?;
        if project.version != PROJECT_VERSION {
            anyhow::bail!(
                "unsupported project version {} (expected {})",
                project.version,
                PROJECT_VERSION
            );
        }
        Ok(project)
    }

    /// Save a project. Source paths are stored relative to the project file
    /// when possible, so the folder stays portable.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        let mut stored = self.clone();
        for page in &mut stored.pages {
            let source = match page {
                PageState::Image(p) => &mut p.path,
                PageState::Pdf(p) => &mut p.path,
            };
            if let Ok(relative) = source.strip_prefix(base) {
                *source = relative.to_path_buf();
            }
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create project folder {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(&stored).context("encode project")?;
        std::fs::write(path, json).with_context(|| format!("write project {}", path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Point;
    use crate::ocr::OcrWord;
    use tempfile::TempDir;

    fn sample_project(source: PathBuf) -> Project {
        let mut project = Project::new("Test Book");
        project.pages.push(PageState::Image(ImagePageState {
            path: source,
            quad: Quad::new([
                Point::new(0.0, 0.0),
                Point::new(1.0, 0.0),
                Point::new(1.0, 1.0),
                Point::new(0.0, 1.0),
            ]),
            quad_source: QuadSource::Neural,
            quad_confidence: Some(0.91),
            deskew: DeskewMode::Auto,
            crop: CropMode::Auto,
            enhance: EnhanceOptions::default(),
            dewarp: true,
            gutter: None,
            mesh_strength: 0.85,
            neural_dewarp: false,
            scene: SceneKind::IdCard,
            scene_confidence: 0.98,
            scene_applied: true,
            page_size: PageSize::IdCard,
            fit: FitMode::Contain,
            padding: Padding::uniform(1.0),
            ocr_page: Some(OcrPage {
                words: vec![OcrWord {
                    text: "姓名".into(),
                    quad: Quad::full(1.0, 1.0),
                    confidence: 0.97,
                }],
            }),
        }));
        project
    }

    #[test]
    fn project_roundtrip_preserves_edits() {
        let temp = TempDir::new().unwrap();
        let source = temp.path().join("page-001.jpg");
        let path = temp.path().join("book.scanproj.json");
        let project = sample_project(source);
        project.save(&path).unwrap();
        let loaded = Project::load(&path).unwrap();
        assert_eq!(loaded, project);
    }

    #[test]
    fn project_paths_resolve_against_project_folder() {
        let temp = TempDir::new().unwrap();
        let scan_dir = temp.path().join("scans");
        std::fs::create_dir_all(&scan_dir).unwrap();
        let project = sample_project(scan_dir.join("page-001.jpg"));
        let project_path = temp.path().join("book.scanproj.json");
        project.save(&project_path).unwrap();

        let saved = Project::load_raw(&project_path).unwrap();
        match &saved.pages[0] {
            PageState::Image(page) => {
                assert_eq!(page.path, PathBuf::from("scans/page-001.jpg"));
            }
            _ => panic!("expected image page"),
        }

        let loaded = Project::load(&project_path).unwrap();
        assert_eq!(loaded, project);
    }

    #[test]
    fn rejects_unknown_version() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("bad.json");
        std::fs::write(&path, r#"{"version":99,"name":"x","preset":"Small","lossless":false,"grayscale":false,"g4":false,"pages":[]}"#).unwrap();
        assert!(Project::load(&path).is_err());
    }

    #[test]
    fn bookmarks_survive_roundtrip() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("book.scanproj.json");
        let mut project = sample_project(temp.path().join("page-001.jpg"));
        project.bookmarks.push(crate::project::Bookmark {
            title: "第一章".into(),
            page: 1,
            page_id: Some(7),
        });
        project.save(&path).unwrap();
        let loaded = Project::load(&path).unwrap();
        assert_eq!(loaded.bookmarks, project.bookmarks);
    }

    #[test]
    fn old_projects_load_with_new_fields_defaulted() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("old.json");
        std::fs::write(
            &path,
            r#"{
                "version": 1,
                "name": "Old",
                "preset": "Balanced",
                "lossless": false,
                "grayscale": false,
                "g4": false,
                "pages": [{
                    "Image": {
                        "path": "page.jpg",
                        "quad": {"points":[
                            {"x":0.0,"y":0.0},
                            {"x":1.0,"y":0.0},
                            {"x":1.0,"y":1.0},
                            {"x":0.0,"y":1.0}
                        ]},
                        "deskew": "Auto",
                        "crop": "Auto",
                        "enhance": {"shadow":0.5,"color":0.0,"contrast":0.0,"sharpen":0.0},
                        "dewarp": true
                    }
                }],
                "bookmarks": []
            }"#,
        )
        .unwrap();
        let project = Project::load(&path).unwrap();
        let PageState::Image(page) = &project.pages[0] else {
            panic!("expected image page");
        };
        assert_eq!(page.scene, SceneKind::Generic);
        assert!(!page.scene_applied);
        assert_eq!(page.page_size, PageSize::Auto);
        assert_eq!(page.fit, FitMode::Contain);
        assert!(page.padding.is_zero());
        assert!(page.ocr_page.is_none());
    }
}
