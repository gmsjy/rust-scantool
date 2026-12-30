pub(crate) use anyhow::Result;
pub(crate) use gpui::{
    Bounds, Context, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PathPromptOptions, Pixels,
    RenderImage, SharedString, point, px, size,
};
pub(crate) use image::{RgbaImage, imageops};
pub(crate) use scan_core::detect::{detect_document_quad, detect_document_quad_roi};
pub(crate) use scan_core::geom::{Point, Quad, resize_long_edge};
pub(crate) use scan_core::image_io::{encode_jpeg, load_rgba};
pub(crate) use scan_core::layout::{FitMode, Padding, PageSize};
pub(crate) use scan_core::ocr::{OcrModel, OcrPage, PaddleOcr, init_onnx_environment};
pub(crate) use scan_core::pdf::{
    ExportCancelled, ExportPage, PdfBookmark, RasterEncoding, build_pdf_with_progress, inspect_pdf,
    is_scanned_pdf_page, optimize_pdf,
};
pub(crate) use scan_core::pipeline::{
    CropMode, DeskewMode, EnhanceOptions, ScanOptions, process_image, process_image_scaled,
};
pub(crate) use scan_core::project::{
    ImagePageState, OutputPreset, PageState, PdfPageState, Project, QuadSource as StoredQuadSource,
};
pub(crate) use scan_core::quality::measure_sharpness;
pub(crate) use scan_core::render::{pdf_page_count, render_pdf_page};
pub(crate) use scan_core::scene::{SceneKind, classify_scene, classify_scene_text};
pub(crate) use scan_core::spread::detect_spread_split;
pub(crate) use std::cell::RefCell;
pub(crate) use std::cmp::Ordering;
pub(crate) use std::collections::BTreeSet;
pub(crate) use std::path::{Path, PathBuf};
pub(crate) use std::rc::Rc;
pub(crate) use std::sync::Arc;

mod edit;
mod export;
mod import;
mod ocr;
mod pages;
mod project;
mod render;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Corners,
    Result,
    Compare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PageId(u64);

/// Where the current page quad came from (architecture review M6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuadSource {
    #[default]
    Classic,
    Neural,
    Manual,
}

impl QuadSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Classic => "传统检测",
            Self::Neural => "神经模型",
            Self::Manual => "手动调整",
        }
    }

    fn to_stored(self) -> StoredQuadSource {
        match self {
            Self::Classic => StoredQuadSource::Classic,
            Self::Neural => StoredQuadSource::Neural,
            Self::Manual => StoredQuadSource::Manual,
        }
    }

    fn from_stored(source: StoredQuadSource) -> Self {
        match source {
            StoredQuadSource::Classic => Self::Classic,
            StoredQuadSource::Neural => Self::Neural,
            StoredQuadSource::Manual => Self::Manual,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OcrState {
    Idle,
    Running,
    Ready,
    Failed(String),
}

impl OcrState {
    pub fn label(&self) -> &str {
        match self {
            Self::Idle => "未识别",
            Self::Running => "识别中…",
            Self::Ready => "已完成",
            Self::Failed(_) => "识别失败",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    High,
    Balanced,
    Small,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnhanceKind {
    Mesh,
    Shadow,
    Color,
    Contrast,
    Sharpen,
}

impl EnhanceKind {
    fn field(self, options: &mut EnhanceOptions) -> &mut f32 {
        match self {
            Self::Mesh => unreachable!("mesh strength is stored on ImagePage"),
            Self::Shadow => &mut options.shadow,
            Self::Color => &mut options.color,
            Self::Contrast => &mut options.contrast,
            Self::Sharpen => &mut options.sharpen,
        }
    }
}

impl Preset {
    pub fn label(self) -> &'static str {
        match self {
            Self::High => "高质量",
            Self::Balanced => "均衡",
            Self::Small => "小体积",
        }
    }

    pub fn jpeg_quality(self) -> u8 {
        match self {
            Self::High => 95,
            Self::Balanced => 90,
            Self::Small => 82,
        }
    }

    pub fn target_dpi(self) -> f32 {
        match self {
            Self::High => 400.0,
            Self::Balanced => 300.0,
            Self::Small => 220.0,
        }
    }
}

#[derive(Clone)]
pub struct ImagePage {
    pub id: PageId,
    pub path: PathBuf,
    pub original: Arc<RgbaImage>,
    pub preview_src: Arc<RgbaImage>,
    pub source_gpu: Arc<RenderImage>,
    pub quad: Quad,
    pub quad_source: QuadSource,
    pub quad_confidence: Option<f32>,
    pub deskew: DeskewMode,
    pub detected_deg: f32,
    pub crop: CropMode,
    pub enhance: EnhanceOptions,
    pub dewarp: bool,
    pub dewarped: bool,
    pub gutter: Option<f32>,
    pub mesh_strength: f32,
    pub neural_dewarp: bool,
    pub neural_dewarp_pending: bool,
    pub neural_ms: u64,
    pub neural_mesh_stats: Option<scan_core::neural::uvdoc::MeshStats>,
    pub preview_generation: u64,
    pub result_gpu: Option<Arc<RenderImage>>,
    pub result_size: (u32, u32),
    pub result_dpi: f32,
    pub estimate_bytes: u64,
    pub sharpness: f32,
    pub scene: SceneKind,
    pub scene_confidence: f32,
    pub scene_applied: bool,
    pub page_size: PageSize,
    pub fit: FitMode,
    pub padding: Padding,
    pub ocr_page: Option<Arc<OcrPage>>,
    pub ocr_state: OcrState,
    pub ocr_generation: u64,
}

impl ImagePage {
    pub fn options(&self, dpi: f32) -> ScanOptions {
        ScanOptions {
            quad: Some(self.quad),
            auto_detect: false,
            deskew: self.deskew,
            crop: self.crop,
            enhance: self.enhance,
            dewarp: self.dewarp,
            gutter: self.gutter,
            mesh_strength: self.mesh_strength,
            neural_dewarp: self.neural_dewarp,
            dpi,
            page_size: self.page_size,
            fit: self.fit,
            padding: self.padding,
        }
    }

    pub fn displayed_angle(&self) -> f32 {
        match self.deskew {
            DeskewMode::Off => 0.0,
            DeskewMode::Manual(tenths) => tenths as f32 / 10.0,
            DeskewMode::Auto => self.detected_deg,
        }
    }
}

#[derive(Clone)]
pub struct PdfPage {
    pub id: PageId,
    pub path: PathBuf,
    pub page_number: usize,
    /// Rotation stored in the source page; already applied to `preview`.
    pub base_rotation: i32,
    /// Extra clockwise rotation chosen by the user, written on export.
    pub rotation: i32,
    pub preview: Arc<RgbaImage>,
    pub preview_gpu: Arc<RenderImage>,
    pub width_pt: f32,
    pub height_pt: f32,
}

impl PdfPage {
    pub fn total_rotation(&self) -> i32 {
        (self.base_rotation + self.rotation).rem_euclid(360)
    }

    /// Page width/height as displayed, with 90/270 degree rotations swapped.
    pub fn display_pt_size(&self) -> (f32, f32) {
        if self.total_rotation() % 180 == 0 {
            (self.width_pt, self.height_pt)
        } else {
            (self.height_pt, self.width_pt)
        }
    }
}

#[derive(Clone)]
pub enum PageItem {
    Image(Box<ImagePage>),
    Pdf(Box<PdfPage>),
}

impl PageItem {
    pub fn id(&self) -> PageId {
        match self {
            Self::Image(page) => page.id,
            Self::Pdf(page) => page.id,
        }
    }

    pub fn title(&self) -> String {
        match self {
            Self::Image(p) => p
                .path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "图片".into()),
            Self::Pdf(p) => format!(
                "{} · 第 {} 页",
                p.path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "PDF".into()),
                p.page_number
            ),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Image(_) => "图片",
            Self::Pdf(_) => "PDF",
        }
    }

    pub fn thumb(&self) -> Arc<RenderImage> {
        match self {
            Self::Image(p) => p.source_gpu.clone(),
            Self::Pdf(p) => p.preview_gpu.clone(),
        }
    }

    pub fn preview_dims(&self) -> (f32, f32) {
        match self {
            Self::Image(p) => (p.preview_src.width() as f32, p.preview_src.height() as f32),
            Self::Pdf(p) => (p.preview.width() as f32, p.preview.height() as f32),
        }
    }
}

pub struct ScanApp {
    pub pages: Vec<PageItem>,
    pub selected: usize,
    pub selection: BTreeSet<PageId>,
    pub view: ViewMode,
    pub preview_bounds: Rc<RefCell<Bounds<Pixels>>>,
    pub dragging_corner: Option<usize>,
    pub local_detect: bool,
    pub roi_start: Option<Point>,
    pub roi_end: Option<Point>,
    pub candidate_quad: Option<Quad>,
    pub status: SharedString,
    pub error: Option<SharedString>,
    pub preset: Preset,
    pub lossless: bool,
    pub grayscale: bool,
    pub g4: bool,
    pub ocr: bool,
    pub ocr_model: OcrModel,
    pub busy: bool,
    pub project_path: Option<PathBuf>,
    pub bookmarks: Vec<scan_core::project::Bookmark>,
    next_page_id: u64,
    preview_generation: u64,
    pub export_progress: Option<Arc<std::sync::atomic::AtomicUsize>>,
    pub export_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    pub export_total: usize,
    export_generation: u64,
}

impl ScanApp {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let mut app = Self {
            pages: Vec::new(),
            selected: 0,
            selection: BTreeSet::new(),
            view: ViewMode::Corners,
            preview_bounds: Rc::new(RefCell::new(Bounds {
                origin: point(px(0.0), px(0.0)),
                size: size(px(0.0), px(0.0)),
            })),
            dragging_corner: None,
            local_detect: false,
            roi_start: None,
            roi_end: None,
            candidate_quad: None,
            next_page_id: 1,
            status: "添加扫描图片或 PDF 开始".into(),
            error: None,
            preset: Preset::Balanced,
            lossless: false,
            grayscale: false,
            g4: false,
            ocr: false,
            ocr_model: OcrModel::default(),
            busy: false,
            project_path: None,
            bookmarks: Vec::new(),
            preview_generation: 0,
            export_progress: None,
            export_cancel: None,
            export_total: 0,
            export_generation: 0,
        };
        // Own the process-wide ONNX Runtime environment explicitly before
        // any OCR or neural session is created (see architecture review H4).
        if let Err(error) = init_onnx_environment() {
            eprintln!("ONNX Runtime environment init failed: {error}");
        }
        let args: Vec<PathBuf> = std::env::args_os()
            .skip(1)
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .collect();
        if !args.is_empty() {
            app.import_paths(args, cx);
        }
        app
    }

    fn allocate_page_id(&mut self) -> PageId {
        let id = PageId(self.next_page_id);
        self.next_page_id = self.next_page_id.saturating_add(1);
        id
    }

    pub fn selected_item(&self) -> Option<&PageItem> {
        self.pages.get(self.selected)
    }

    pub fn selected_image(&self) -> Option<&ImagePage> {
        match self.pages.get(self.selected) {
            Some(PageItem::Image(p)) => Some(p),
            _ => None,
        }
    }

    pub fn selected_pdf(&self) -> Option<&PdfPage> {
        match self.pages.get(self.selected) {
            Some(PageItem::Pdf(p)) => Some(p),
            _ => None,
        }
    }

    fn page_index(&self, id: PageId) -> Option<usize> {
        self.pages.iter().position(|page| page.id() == id)
    }
}

pub fn render_image(img: &RgbaImage) -> Arc<RenderImage> {
    let mut bgra = img.clone();
    for p in bgra.pixels_mut() {
        p.0.swap(0, 2);
    }
    let frame = image::Frame::new(bgra);
    Arc::new(RenderImage::new(smallvec::smallvec![frame]))
}

pub fn fit_rect(bounds: Bounds<Pixels>, iw: f32, ih: f32) -> Bounds<Pixels> {
    let bw = pf(bounds.size.width);
    let bh = pf(bounds.size.height);
    let bx = pf(bounds.origin.x);
    let by = pf(bounds.origin.y);
    let scale = (bw / iw.max(1.0)).min(bh / ih.max(1.0)).max(0.0001);
    let w = iw * scale;
    let h = ih * scale;
    Bounds {
        origin: point(px(bx + (bw - w) * 0.5), px(by + (bh - h) * 0.5)),
        size: size(px(w), px(h)),
    }
}

pub fn pf(p: Pixels) -> f32 {
    p.into()
}

fn rotate_preview(image: &RgbaImage, degrees: i32) -> RgbaImage {
    match degrees.rem_euclid(360) {
        90 => imageops::rotate90(image),
        180 => imageops::rotate180(image),
        270 => imageops::rotate270(image),
        _ => image.clone(),
    }
}

/// Whether a normalized quad still describes the whole frame, i.e. the
/// classical detector found no page and fell back.
fn quad_is_full_frame(quad: Quad) -> bool {
    const EPS: f32 = 0.005;
    let full = Quad::full(1.0, 1.0);
    quad.points
        .iter()
        .zip(full.points)
        .all(|(a, b)| (a.x - b.x).abs() < EPS && (a.y - b.y).abs() < EPS)
}

/// A tilted page whose corner sits exactly on the image border usually
/// means the classical contour was clipped by the frame.
fn quad_looks_suspicious(quad: Quad) -> bool {
    const EDGE: f32 = 0.004;
    let on_border = quad
        .points
        .iter()
        .any(|p| p.x < EDGE || p.y < EDGE || p.x > 1.0 - EDGE || p.y > 1.0 - EDGE);
    if !on_border {
        return false;
    }
    let top_tilt = (quad.points[1].y - quad.points[0].y).abs();
    let bottom_tilt = (quad.points[2].y - quad.points[3].y).abs();
    let left_tilt = (quad.points[3].x - quad.points[0].x).abs();
    let right_tilt = (quad.points[2].x - quad.points[1].x).abs();
    top_tilt.max(bottom_tilt).max(left_tilt).max(right_tilt) > 0.02
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn is_pdf(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("pdf"))
        .unwrap_or(false)
}

fn collect_scan_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_scan_files(&path, out);
        } else if is_scan_file(&path) {
            out.push(path);
        }
    }
}

fn is_scan_file(path: &Path) -> bool {
    if is_pdf(path) {
        return true;
    }
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("jpg" | "jpeg" | "png" | "tif" | "tiff" | "bmp" | "webp")
    )
}

fn natural_cmp(a: &Path, b: &Path) -> Ordering {
    let a_name = a.to_string_lossy().to_lowercase();
    let b_name = b.to_string_lossy().to_lowercase();
    let mut a_chars = a_name.chars().peekable();
    let mut b_chars = b_name.chars().peekable();
    loop {
        match (a_chars.peek(), b_chars.peek()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(&ac), Some(&bc)) => {
                if ac.is_ascii_digit() && bc.is_ascii_digit() {
                    let mut a_num = String::new();
                    let mut b_num = String::new();
                    while let Some(&digit) = a_chars.peek() {
                        if !digit.is_ascii_digit() {
                            break;
                        }
                        a_num.push(digit);
                        a_chars.next();
                    }
                    while let Some(&digit) = b_chars.peek() {
                        if !digit.is_ascii_digit() {
                            break;
                        }
                        b_num.push(digit);
                        b_chars.next();
                    }
                    let a_value: u128 = a_num.parse().unwrap_or(0);
                    let b_value: u128 = b_num.parse().unwrap_or(0);
                    match a_value.cmp(&b_value) {
                        Ordering::Equal => {}
                        order => return order,
                    }
                } else {
                    match ac.cmp(&bc) {
                        Ordering::Equal => {
                            a_chars.next();
                            b_chars.next();
                        }
                        order => return order,
                    }
                }
            }
        }
    }
}
