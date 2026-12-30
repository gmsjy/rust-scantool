//! Document scene presets and lightweight automatic classification.

use crate::layout::{FitMode, PageSize};
use crate::pipeline::{CropMode, EnhanceOptions};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SceneKind {
    IdCard,
    Passport,
    Contract,
    Book,
    ExamPaper,
    Invoice,
    #[default]
    Generic,
}

impl SceneKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::IdCard => "身份证",
            Self::Passport => "护照",
            Self::Contract => "合同",
            Self::Book => "书籍",
            Self::ExamPaper => "试卷",
            Self::Invoice => "发票",
            Self::Generic => "通用",
        }
    }

    pub fn template(self) -> SceneTemplate {
        match self {
            Self::IdCard => SceneTemplate {
                page_size: PageSize::IdCard,
                fit: FitMode::Contain,
                crop: CropMode::Auto,
                enhance: EnhanceOptions {
                    shadow: 0.72,
                    color: 0.2,
                    contrast: 0.18,
                    sharpen: 0.28,
                },
                dewarp: false,
            },
            Self::Passport => SceneTemplate {
                page_size: PageSize::Passport,
                fit: FitMode::Contain,
                crop: CropMode::Auto,
                enhance: EnhanceOptions {
                    shadow: 0.62,
                    color: 0.16,
                    contrast: 0.16,
                    sharpen: 0.2,
                },
                dewarp: false,
            },
            Self::Contract => SceneTemplate {
                page_size: PageSize::A4,
                fit: FitMode::Contain,
                crop: CropMode::Auto,
                enhance: EnhanceOptions {
                    shadow: 0.62,
                    color: 0.2,
                    contrast: 0.25,
                    sharpen: 0.35,
                },
                dewarp: false,
            },
            Self::Book => SceneTemplate {
                page_size: PageSize::Auto,
                fit: FitMode::Contain,
                crop: CropMode::Auto,
                enhance: EnhanceOptions {
                    shadow: 0.75,
                    color: 0.3,
                    contrast: 0.24,
                    sharpen: 0.3,
                },
                dewarp: true,
            },
            Self::ExamPaper => SceneTemplate {
                page_size: PageSize::A4,
                fit: FitMode::Contain,
                crop: CropMode::Auto,
                enhance: EnhanceOptions {
                    shadow: 0.78,
                    color: 0.12,
                    contrast: 0.18,
                    sharpen: 0.42,
                },
                dewarp: false,
            },
            Self::Invoice => SceneTemplate {
                page_size: PageSize::A4Landscape,
                fit: FitMode::Contain,
                crop: CropMode::Auto,
                enhance: EnhanceOptions {
                    shadow: 0.55,
                    color: 0.12,
                    contrast: 0.2,
                    sharpen: 0.3,
                },
                dewarp: false,
            },
            Self::Generic => SceneTemplate {
                page_size: PageSize::Auto,
                fit: FitMode::Contain,
                crop: CropMode::Auto,
                enhance: EnhanceOptions::default(),
                dewarp: true,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneTemplate {
    pub page_size: PageSize,
    pub fit: FitMode,
    pub crop: CropMode,
    pub enhance: EnhanceOptions,
    pub dewarp: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneGuess {
    pub kind: SceneKind,
    pub confidence: f32,
}

/// Classify using filename hints and page aspect ratio.
///
/// OCR keyword classification is intentionally separate: it can run after a
/// page has been recognized without making import depend on a large model.
pub fn classify_scene(filename: &str, width: u32, height: u32) -> SceneGuess {
    let name = filename.to_ascii_lowercase();
    let aspect = if height == 0 {
        1.0
    } else {
        width as f32 / height as f32
    };
    let has = |terms: &[&str]| terms.iter().any(|term| name.contains(term));

    if has(&["身份证", "idcard", "id-card", "id_card"]) {
        return SceneGuess {
            kind: SceneKind::IdCard,
            confidence: 0.98,
        };
    }
    if has(&["护照", "passport"]) {
        return SceneGuess {
            kind: SceneKind::Passport,
            confidence: 0.98,
        };
    }
    if has(&["发票", "invoice", "fapiao"]) {
        return SceneGuess {
            kind: SceneKind::Invoice,
            confidence: 0.96,
        };
    }
    if has(&["合同", "contract", "协议", "agreement"]) {
        return SceneGuess {
            kind: SceneKind::Contract,
            confidence: 0.95,
        };
    }
    if has(&["试卷", "考卷", "exam", "worksheet", "test-paper", "答题"]) {
        return SceneGuess {
            kind: SceneKind::ExamPaper,
            confidence: 0.94,
        };
    }
    if has(&["书籍", "书本", "book", "chapter"]) && aspect > 0.7 {
        return SceneGuess {
            kind: SceneKind::Book,
            confidence: 0.86,
        };
    }
    if (1.50..1.70).contains(&aspect) {
        return SceneGuess {
            kind: SceneKind::IdCard,
            confidence: 0.56,
        };
    }
    if (1.33..1.48).contains(&aspect) {
        return SceneGuess {
            kind: SceneKind::Passport,
            confidence: 0.52,
        };
    }
    SceneGuess {
        kind: SceneKind::Generic,
        confidence: 0.3,
    }
}

pub fn classify_scene_text(text: &str) -> Option<SceneGuess> {
    let lower = text.to_ascii_lowercase();
    let has = |terms: &[&str]| terms.iter().any(|term| lower.contains(term));
    if has(&[
        "姓名",
        "班级",
        "学号",
        "得分",
        "答题",
        "试卷",
        "考卷",
        "exam",
        "worksheet",
    ]) && has(&[
        "题目", "选择", "填空", "计算", "解答", "答案", "score", "question",
    ]) {
        return Some(SceneGuess {
            kind: SceneKind::ExamPaper,
            confidence: 0.9,
        });
    }
    if has(&["invoice", "发票号码", "价税合计", "tax id"]) {
        return Some(SceneGuess {
            kind: SceneKind::Invoice,
            confidence: 0.94,
        });
    }
    if lower.contains("p<") && lower.contains("<<") {
        return Some(SceneGuess {
            kind: SceneKind::Passport,
            confidence: 0.92,
        });
    }
    if has(&["合同", "甲方", "乙方", "contract", "agreement"]) {
        return Some(SceneGuess {
            kind: SceneKind::Contract,
            confidence: 0.9,
        });
    }
    if has(&[
        "试卷",
        "考卷",
        "姓名",
        "班级",
        "学号",
        "得分",
        "答题",
        "exam",
        "worksheet",
    ]) {
        return Some(SceneGuess {
            kind: SceneKind::ExamPaper,
            confidence: 0.88,
        });
    }
    if has(&["身份证", "公民身份号码"]) {
        return Some(SceneGuess {
            kind: SceneKind::IdCard,
            confidence: 0.92,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_templates_are_detected() {
        assert_eq!(
            classify_scene("身份证正面.jpg", 1600, 1000).kind,
            SceneKind::IdCard
        );
        assert_eq!(
            classify_scene("2026-发票.pdf", 2000, 1200).kind,
            SceneKind::Invoice
        );
        assert_eq!(
            classify_scene("contract-scan.png", 1600, 2200).kind,
            SceneKind::Contract
        );
        assert_eq!(
            classify_scene("语文试卷_第1页.jpg", 1600, 2200).kind,
            SceneKind::ExamPaper
        );
    }

    #[test]
    fn generic_aspect_is_not_applied_automatically() {
        let guess = classify_scene("IMG_001.jpg", 1600, 1000);
        assert!(guess.confidence < 0.75);
    }

    #[test]
    fn ocr_keywords_refine_classification() {
        let guess = classify_scene_text("价税合计 100.00 发票号码 1234").unwrap();
        assert_eq!(guess.kind, SceneKind::Invoice);
        assert!(guess.confidence > 0.9);
        let guess = classify_scene_text("姓名 班级 学号 得分 选择题 请在答题区域内作答").unwrap();
        assert_eq!(guess.kind, SceneKind::ExamPaper);
    }
}
