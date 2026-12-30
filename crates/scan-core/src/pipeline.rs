use crate::crop::{Rect, auto_crop, crop_rgba};
use crate::detect::{detect_document_quad, detect_skew_deg};
use crate::dewarp::{ColumnWarp, MeshWarp, estimate_column_warp, estimate_mesh_warp};
use crate::geom::{Homography, resize_long_edge, warp_rgba, warp_rgba_with_inverse};
pub use crate::geom::{Point, Quad};
use crate::layout::{FitMode, Padding, PageSize, fit_page_to_spec_padded_scaled, pad_image};
use anyhow::Result;
use image::{GrayImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeskewMode {
    Off,
    Auto,
    Manual(i32), // tenths of a degree, positive = CCW correction
}

impl Default for DeskewMode {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CropMode {
    Off,
    Auto,
    Margin(f32), // millimetres
}

impl Default for CropMode {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct EnhanceOptions {
    /// Remove uneven illumination and shadows, 0.0..=1.0.
    pub shadow: f32,
    /// Neutralize a paper colour cast, 0.0..=1.0.
    pub color: f32,
    /// Expand tonal contrast around the paper background, 0.0..=1.0.
    pub contrast: f32,
    /// Recover edge definition with an unsharp mask, 0.0..=1.0.
    pub sharpen: f32,
}

#[derive(Deserialize)]
struct EnhanceOptionsWire {
    #[serde(default)]
    background_whiten: Option<bool>,
    #[serde(default)]
    strength: Option<f32>,
    #[serde(default)]
    shadow: Option<f32>,
    #[serde(default)]
    color: Option<f32>,
    #[serde(default)]
    contrast: Option<f32>,
    #[serde(default)]
    sharpen: Option<f32>,
}

impl<'de> Deserialize<'de> for EnhanceOptions {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = EnhanceOptionsWire::deserialize(deserializer)?;
        if let Some(shadow) = wire.shadow {
            return Ok(Self {
                shadow,
                color: wire.color.unwrap_or_default(),
                contrast: wire.contrast.unwrap_or_default(),
                sharpen: wire.sharpen.unwrap_or_default(),
            }
            .clamped());
        }
        // Version-1 projects had one background-whitening toggle. Preserve
        // their exact look instead of silently enabling the new stages.
        if wire.background_whiten == Some(false) {
            return Ok(Self {
                shadow: 0.0,
                color: 0.0,
                contrast: 0.0,
                sharpen: 0.0,
            });
        }
        Ok(Self {
            shadow: wire.strength.unwrap_or_else(default_shadow),
            color: 0.0,
            contrast: 0.0,
            sharpen: 0.0,
        }
        .clamped())
    }
}

fn default_shadow() -> f32 {
    0.75
}

fn default_color() -> f32 {
    0.35
}

fn default_contrast() -> f32 {
    0.25
}

fn default_sharpen() -> f32 {
    0.35
}

impl Default for EnhanceOptions {
    fn default() -> Self {
        Self {
            shadow: default_shadow(),
            color: default_color(),
            contrast: default_contrast(),
            sharpen: default_sharpen(),
        }
    }
}

impl EnhanceOptions {
    pub fn is_enabled(self) -> bool {
        self.shadow > 0.0 || self.color > 0.0 || self.contrast > 0.0 || self.sharpen > 0.0
    }

    fn clamped(self) -> Self {
        Self {
            shadow: self.shadow.clamp(0.0, 1.0),
            color: self.color.clamp(0.0, 1.0),
            contrast: self.contrast.clamp(0.0, 1.0),
            sharpen: self.sharpen.clamp(0.0, 1.0),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScanOptions {
    /// Normalized page corners. `None` means auto-detect (or full frame).
    pub quad: Option<Quad>,
    pub auto_detect: bool,
    pub deskew: DeskewMode,
    pub crop: CropMode,
    pub enhance: EnhanceOptions,
    /// Straighten bowed/folded book pages using detected text rows.
    pub dewarp: bool,
    /// Normalized x position of a book gutter/fold used by mesh flattening.
    pub gutter: Option<f32>,
    /// Strength of the book-curve mesh correction, 0.0..=1.0.
    pub mesh_strength: f32,
    /// Try the UVDoc neural mesh when the text-row heuristic finds nothing.
    /// Requires the bundled model; silently ignored when it is missing.
    #[serde(default)]
    pub neural_dewarp: bool,
    pub dpi: f32,
    #[serde(default)]
    pub page_size: PageSize,
    #[serde(default)]
    pub fit: FitMode,
    #[serde(default)]
    pub padding: Padding,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            quad: None,
            auto_detect: true,
            deskew: DeskewMode::Auto,
            crop: CropMode::Auto,
            enhance: EnhanceOptions::default(),
            dewarp: true,
            gutter: None,
            mesh_strength: 0.85,
            neural_dewarp: false,
            dpi: 300.0,
            page_size: PageSize::Auto,
            fit: FitMode::Contain,
            padding: Padding::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PageResult {
    pub image: RgbaImage,
    pub quad: Quad,
    pub deskew_deg: f32,
    pub crop: Rect,
    pub output_dpi: f32,
    /// Resolution scale used for this run; 1.0 is the export-quality render.
    pub render_scale: f32,
    pub warped_size: (u32, u32),
    pub dewarped: bool,
    pub mesh_dewarped: bool,
    pub dewarp_strength: f32,
    /// Time spent in UVDoc inference for this run, 0 when it did not run.
    pub neural_ms: u64,
    /// UVDoc guard statistics, present whenever the model produced a grid
    /// (even one the guards rejected).
    pub neural_mesh_stats: Option<crate::neural::uvdoc::MeshStats>,
}

/// Mutable state passed through the ordered scan pipeline.
pub struct PipelineState<'a> {
    pub source: &'a RgbaImage,
    pub options: &'a ScanOptions,
    pub render_scale: f32,
    pub quad: Option<Quad>,
    pub deskew_deg: f32,
    pub base_size: (u32, u32),
    pub homography: Option<Homography>,
    pub rotation: Option<Homography>,
    pub out_size: (u32, u32),
    pub dewarp: Option<ColumnWarp>,
    pub mesh: Option<MeshWarp>,
    pub neural_ms: u64,
    pub neural_mesh_stats: Option<crate::neural::uvdoc::MeshStats>,
    pub image: Option<RgbaImage>,
    pub crop: Option<Rect>,
    pub output_dpi: f32,
}

impl<'a> PipelineState<'a> {
    fn new(source: &'a RgbaImage, options: &'a ScanOptions, render_scale: f32) -> Self {
        Self {
            source,
            options,
            render_scale,
            quad: None,
            deskew_deg: 0.0,
            base_size: (0, 0),
            homography: None,
            rotation: None,
            out_size: (0, 0),
            dewarp: None,
            mesh: None,
            neural_ms: 0,
            neural_mesh_stats: None,
            image: None,
            crop: None,
            output_dpi: options.dpi,
        }
    }

    pub fn image_mut(&mut self) -> Result<&mut RgbaImage> {
        self.image
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("pipeline stage requires a rasterised page"))
    }
}

/// One independently ordered operation in the scan pipeline.
pub trait PipelineStage {
    fn name(&self) -> &'static str;
    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()>;
}

pub struct GeometryStage;
pub struct ResampleStage;
pub struct ShadowStage;
pub struct ColorStage;
pub struct ContrastStage;
pub struct SharpenStage;
pub struct CropStage;
pub struct PageFitStage;

/// Composable scan pipeline. The default order is geometry, resampling, the
/// four independent enhancement stages, then cropping. Callers can insert or
/// remove any stage by name.
pub struct ScanPipeline {
    stages: Vec<Box<dyn PipelineStage>>,
}

impl Default for ScanPipeline {
    fn default() -> Self {
        Self {
            stages: vec![
                Box::new(GeometryStage),
                Box::new(ResampleStage),
                Box::new(ShadowStage),
                Box::new(ColorStage),
                Box::new(ContrastStage),
                Box::new(SharpenStage),
                Box::new(CropStage),
                Box::new(PageFitStage),
            ],
        }
    }
}

impl ScanPipeline {
    pub fn with_stage(mut self, stage: impl PipelineStage + 'static) -> Self {
        self.stages.push(Box::new(stage));
        self
    }

    pub fn insert_stage_before(&mut self, name: &str, stage: impl PipelineStage + 'static) -> bool {
        let Some(index) = self.stages.iter().position(|stage| stage.name() == name) else {
            return false;
        };
        self.stages.insert(index, Box::new(stage));
        true
    }

    pub fn remove_stage(&mut self, name: &str) -> bool {
        let Some(index) = self.stages.iter().position(|stage| stage.name() == name) else {
            return false;
        };
        self.stages.remove(index);
        true
    }

    pub fn stage_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.stages.iter().map(|stage| stage.name())
    }

    pub fn run(
        &self,
        source: &RgbaImage,
        options: &ScanOptions,
        render_scale: f32,
    ) -> Result<PageResult> {
        let mut state = PipelineState::new(source, options, render_scale.clamp(0.01, 1.0));
        for stage in &self.stages {
            stage.apply(&mut state)?;
        }
        Ok(PageResult {
            image: state
                .image
                .ok_or_else(|| anyhow::anyhow!("pipeline produced no image"))?,
            quad: state
                .quad
                .ok_or_else(|| anyhow::anyhow!("pipeline produced no page quad"))?,
            deskew_deg: state.deskew_deg,
            crop: state
                .crop
                .ok_or_else(|| anyhow::anyhow!("pipeline produced no crop"))?,
            output_dpi: state.output_dpi,
            render_scale: state.render_scale,
            warped_size: state.out_size,
            dewarped: state.dewarp.is_some(),
            mesh_dewarped: state.mesh.is_some(),
            dewarp_strength: state
                .dewarp
                .as_ref()
                .map(ColumnWarp::max_deviation)
                .unwrap_or(0.0),
            neural_ms: state.neural_ms,
            neural_mesh_stats: state.neural_mesh_stats,
        })
    }
}

/// Run the full, single-resample image pipeline.
pub fn process_image(source: &RgbaImage, options: &ScanOptions) -> Result<PageResult> {
    process_image_scaled(source, options, 1.0)
}

/// Run the same pipeline at a reduced output scale.
///
/// Geometry, physical crop margins and enhancement parameters are computed
/// from the source image, then only the destination raster is scaled. A
/// preview is therefore a faithful low-resolution render of the export
/// instead of an independently tuned pipeline.
pub fn process_image_scaled(
    source: &RgbaImage,
    options: &ScanOptions,
    render_scale: f32,
) -> Result<PageResult> {
    ScanPipeline::default().run(source, options, render_scale)
}

impl PipelineStage for GeometryStage {
    fn name(&self) -> &'static str {
        "geometry"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let source = state.source;
        let options = state.options;
        let (src_w, src_h) = source.dimensions();
        if src_w == 0 || src_h == 0 {
            anyhow::bail!("empty image");
        }

        let quad = match options.quad {
            Some(q) => q,
            None if options.auto_detect => detect_document_quad(source)
                .map(|q| Quad::normalized(q.points, src_w, src_h))
                .unwrap_or_else(|| Quad::full(1.0, 1.0)),
            None => Quad::full(1.0, 1.0),
        };
        let quad_px = quad.to_pixels(src_w, src_h);
        let (full_w, full_h) = Quad::new(quad_px).dest_size();
        let base_w = ((full_w as f32 * state.render_scale).round() as u32).max(8);
        let base_h = ((full_h as f32 * state.render_scale).round() as u32).max(8);
        let homography = Homography::from_quad_to_rect(quad_px, base_w, base_h)
            .ok_or_else(|| anyhow::anyhow!("degenerate page quadrilateral"))?;

        let angle = match options.deskew {
            DeskewMode::Off => 0.0,
            DeskewMode::Manual(tenths) => tenths as f32 / 10.0,
            DeskewMode::Auto => {
                let preview_scale = (760.0 / base_w.max(base_h) as f32).min(1.0);
                let pw = ((base_w as f32 * preview_scale).round() as u32).max(16);
                let ph = ((base_h as f32 * preview_scale).round() as u32).max(16);
                let preview_h = homography.then(&Homography::scale(preview_scale));
                let preview = warp_rgba(source, &preview_h, pw, ph, Rgba([255; 4]));
                let gray: GrayImage = image::DynamicImage::ImageRgba8(preview).to_luma8();
                let deg = detect_skew_deg(&gray);
                if deg.abs() < 0.15 || deg.abs() > 4.0 {
                    0.0
                } else {
                    deg
                }
            }
        };

        let (rotation, out_w, out_h) = rotation_plan(angle, base_w, base_h);
        let total = homography.then(&rotation);
        let (dewarp, mesh) = if options.dewarp {
            let preview_scale = (900.0 / out_w.max(out_h) as f32).min(1.0);
            let pw = ((out_w as f32 * preview_scale).round() as u32).max(16);
            let ph = ((out_h as f32 * preview_scale).round() as u32).max(16);
            let preview_h = total.then(&Homography::scale(preview_scale));
            let preview = warp_rgba(source, &preview_h, pw, ph, Rgba([255; 4]));
            let gray = image::DynamicImage::ImageRgba8(preview.clone()).to_luma8();
            let mesh = estimate_mesh_warp(&gray, options.gutter, options.mesh_strength);
            let mut mesh = mesh;
            if mesh.is_none() && options.neural_dewarp {
                let (neural_mesh, stats) =
                    crate::neural::uvdoc::estimate_mesh_report(&preview, options.mesh_strength);
                mesh = neural_mesh;
                if let Some(stats) = stats {
                    state.neural_ms = stats.inference_ms;
                    state.neural_mesh_stats = Some(stats);
                }
            }
            let column = if mesh.is_some() {
                None
            } else {
                estimate_column_warp(&gray)
            };
            (column, mesh)
        } else {
            (None, None)
        };

        state.quad = Some(quad);
        state.deskew_deg = angle;
        state.base_size = (base_w, base_h);
        state.homography = Some(homography);
        state.rotation = Some(rotation);
        state.out_size = (out_w, out_h);
        state.dewarp = dewarp;
        state.mesh = mesh;
        Ok(())
    }
}

impl PipelineStage for ResampleStage {
    fn name(&self) -> &'static str {
        "resample"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let homography = state
            .homography
            .ok_or_else(|| anyhow::anyhow!("resample requires geometry"))?;
        let rotation = state
            .rotation
            .ok_or_else(|| anyhow::anyhow!("resample requires rotation"))?;
        let (out_w, out_h) = state.out_size;
        let image = if let Some(mesh) = &state.mesh {
            let Some(inv_persp) = homography.inverse() else {
                anyhow::bail!("degenerate page quadrilateral");
            };
            let Some(inv_rot) = rotation.inverse() else {
                anyhow::bail!("degenerate rotation");
            };
            let out_wf = out_w as f32;
            let out_hf = out_h as f32;
            warp_rgba_with_inverse(state.source, out_w, out_h, Rgba([255; 4]), |dest| {
                let (mx, my) = mesh.map(dest.x / out_wf, dest.y / out_hf);
                let base = inv_rot.transform(Point::new(mx * out_wf, my * out_hf));
                inv_persp.transform(base)
            })
        } else if let Some(field) = &state.dewarp {
            let Some(inv_persp) = homography.inverse() else {
                anyhow::bail!("degenerate page quadrilateral");
            };
            let Some(inv_rot) = rotation.inverse() else {
                anyhow::bail!("degenerate rotation");
            };
            let out_wf = out_w as f32;
            let out_hf = out_h as f32;
            warp_rgba_with_inverse(state.source, out_w, out_h, Rgba([255; 4]), |dest| {
                let mapped_y = field.map_y_frac(dest.x / out_wf, dest.y / out_hf) * out_hf;
                let base = inv_rot.transform(Point::new(dest.x, mapped_y));
                inv_persp.transform(base)
            })
        } else {
            let total = homography.then(&rotation);
            warp_rgba(state.source, &total, out_w, out_h, Rgba([255; 4]))
        };
        state.image = Some(image);
        Ok(())
    }
}

impl PipelineStage for ShadowStage {
    fn name(&self) -> &'static str {
        "shadow"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let strength = state.options.enhance.clamped().shadow;
        if strength > 0.0 {
            remove_shadow(state.image_mut()?, strength);
        }
        Ok(())
    }
}

impl PipelineStage for ColorStage {
    fn name(&self) -> &'static str {
        "color"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let strength = state.options.enhance.clamped().color;
        if strength > 0.0 {
            correct_color(state.image_mut()?, strength);
        }
        Ok(())
    }
}

impl PipelineStage for ContrastStage {
    fn name(&self) -> &'static str {
        "contrast"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let strength = state.options.enhance.clamped().contrast;
        if strength > 0.0 {
            adjust_contrast(state.image_mut()?, strength);
        }
        Ok(())
    }
}

impl PipelineStage for SharpenStage {
    fn name(&self) -> &'static str {
        "sharpen"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let strength = state.options.enhance.clamped().sharpen;
        if strength > 0.0 {
            unsharp_mask(state.image_mut()?, strength);
        }
        Ok(())
    }
}

impl PipelineStage for CropStage {
    fn name(&self) -> &'static str {
        "crop"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let (out_w, out_h) = state.out_size;
        let margin_px = crop_margin_px(state.options.crop, state.options.dpi, state.render_scale);
        let crop_mode = state.options.crop;
        let image = state.image_mut()?;
        let crop = match crop_mode {
            CropMode::Off => Rect::full(out_w, out_h),
            _ => auto_crop(image, margin_px).unwrap_or(Rect::full(out_w, out_h)),
        };
        if !crop.is_full(out_w, out_h) {
            *image = crop_rgba(image, crop);
        }
        state.crop = Some(crop);
        Ok(())
    }
}

impl PipelineStage for PageFitStage {
    fn name(&self) -> &'static str {
        "page-fit"
    }

    fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
        let page_size = state.options.page_size;
        let fit = state.options.fit;
        let target_dpi = state.options.dpi;
        let render_scale = state.render_scale;
        let padding = state.options.padding.clamped();
        let image = state
            .image
            .take()
            .ok_or_else(|| anyhow::anyhow!("page-fit requires a rasterised page"))?;

        let (image, output_dpi) = if page_size.dimensions_mm().is_none() {
            // `Auto` keeps the processed page's own ratio and density. No
            // upscale and no letterboxing; physical size follows target DPI.
            let image = if padding.is_zero() {
                image
            } else {
                pad_image(&image, padding, target_dpi * render_scale)
            };
            (image, target_dpi)
        } else {
            fit_page_to_spec_padded_scaled(image, target_dpi, page_size, fit, padding, render_scale)
        };
        state.image = Some(image);
        state.output_dpi = output_dpi;
        Ok(())
    }
}

pub fn crop_margin_px(mode: CropMode, export_dpi: f32, render_scale: f32) -> u32 {
    let effective_dpi = export_dpi * render_scale.clamp(0.01, 1.0);
    match mode {
        CropMode::Off => 0,
        CropMode::Auto => (effective_dpi * 2.0 / 25.4).round() as u32,
        CropMode::Margin(mm) => (effective_dpi * mm / 25.4).round() as u32,
    }
}

fn rotation_plan(angle: f32, width: u32, height: u32) -> (Homography, u32, u32) {
    if angle.abs() < 0.01 {
        return (Homography::identity(), width, height);
    }
    let rotation = Homography::rotate_ccw_expanded(angle, width, height);
    let corners = [
        Point::new(0.0, 0.0),
        Point::new(width as f32, 0.0),
        Point::new(width as f32, height as f32),
        Point::new(0.0, height as f32),
    ];
    let mut max_x = 0.0f32;
    let mut max_y = 0.0f32;
    for corner in corners {
        let mapped = rotation.transform(corner);
        max_x = max_x.max(mapped.x);
        max_y = max_y.max(mapped.y);
    }
    (
        rotation,
        (max_x.ceil() as u32).max(8),
        (max_y.ceil() as u32).max(8),
    )
}

pub fn enhance_page(image: &mut RgbaImage, options: EnhanceOptions) {
    remove_shadow(image, options.shadow);
    correct_color(image, options.color);
    adjust_contrast(image, options.contrast);
    unsharp_mask(image, options.sharpen);
}

/// Legacy entry point retained for callers that only need shadow removal.
pub fn whiten_background(image: &mut RgbaImage, strength: f32) {
    remove_shadow(image, strength);
}

/// Estimate illumination from a heavily downscaled copy, then divide it out.
pub fn remove_shadow(image: &mut RgbaImage, strength: f32) {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return;
    }
    let (w, h) = image.dimensions();
    let small = resize_long_edge(image, 420);
    let gray: GrayImage = image::DynamicImage::ImageRgba8(small.clone()).to_luma8();
    let radius = (gray.width().min(gray.height()) as f32 * 0.06).clamp(6.0, 30.0);
    let blurred = imageproc::filter::gaussian_blur_f32(&gray, radius);
    let background = image::imageops::resize(&blurred, w, h, image::imageops::FilterType::Triangle);

    for (x, y, pixel) in image.enumerate_pixels_mut() {
        let bg = background.get_pixel(x, y)[0] as f32;
        if bg < 32.0 {
            continue;
        }
        let gain = (255.0 / bg).clamp(1.0, 3.2);
        let gain = 1.0 + (gain - 1.0) * strength;
        pixel[0] = (pixel[0] as f32 * gain).round().clamp(0.0, 255.0) as u8;
        pixel[1] = (pixel[1] as f32 * gain).round().clamp(0.0, 255.0) as u8;
        pixel[2] = (pixel[2] as f32 * gain).round().clamp(0.0, 255.0) as u8;
    }
}

/// Neutralize a paper colour cast using bright, low-saturation pixels.
pub fn correct_color(image: &mut RgbaImage, strength: f32) {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return;
    }
    let (w, h) = image.dimensions();
    let step = ((w.max(h) as usize) / 480).max(1);
    let mut samples = Vec::new();
    for y in (0..h as usize).step_by(step) {
        for x in (0..w as usize).step_by(step) {
            let p = image.get_pixel(x as u32, y as u32);
            let max = p[0].max(p[1]).max(p[2]);
            let min = p[0].min(p[1]).min(p[2]);
            let luma = (299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32) / 1000;
            if luma >= 170 && max.saturating_sub(min) <= 58 {
                samples.push([p[0], p[1], p[2]]);
            }
        }
    }
    if samples.len() < 64 {
        return;
    }
    samples.sort_by_key(|p| 299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32);
    let start = samples.len() * 6 / 10;
    let selected = &samples[start..];
    let mut mean = [0.0f32; 3];
    for p in selected {
        for c in 0..3 {
            mean[c] += p[c] as f32;
        }
    }
    for value in &mut mean {
        *value /= selected.len() as f32;
    }
    let neutral = mean.iter().sum::<f32>() / 3.0;
    if neutral < 1.0 {
        return;
    }
    let gains = mean.map(|channel| (neutral / channel.max(1.0)).clamp(0.75, 1.4));
    let gains = gains.map(|gain| 1.0 + (gain - 1.0) * strength);
    for pixel in image.pixels_mut() {
        for c in 0..3 {
            pixel[c] = (pixel[c] as f32 * gains[c]).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Apply a restrained S-curve around mid-grey.
pub fn adjust_contrast(image: &mut RgbaImage, strength: f32) {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return;
    }
    let factor = 1.0 + 0.45 * strength;
    for pixel in image.pixels_mut() {
        for c in 0..3 {
            let value = pixel[c] as f32 / 255.0;
            let adjusted = (value - 0.5) * factor + 0.5;
            pixel[c] = (adjusted * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Luminance-only unsharp mask to avoid coloured halos around glyphs.
pub fn unsharp_mask(image: &mut RgbaImage, strength: f32) {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return;
    }
    let amount = 0.3 + 0.9 * strength;
    let gray: GrayImage = image::DynamicImage::ImageRgba8(image.clone()).to_luma8();
    let blurred = imageproc::filter::gaussian_blur_f32(&gray, 1.0);
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        let source = gray.get_pixel(x, y)[0] as f32;
        let detail = source - blurred.get_pixel(x, y)[0] as f32;
        if detail.abs() < 1.0 {
            continue;
        }
        let target = (source + detail * amount).clamp(0.0, 255.0);
        let ratio = if source > 4.0 { target / source } else { 1.0 };
        for c in 0..3 {
            pixel[c] = (pixel[c] as f32 * ratio).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Convert to JPEG-friendly grayscale while keeping the original luminance.
pub fn to_gray_rgba(image: &RgbaImage) -> RgbaImage {
    let mut out = image.clone();
    for pixel in out.pixels_mut() {
        let y = (299 * pixel[0] as u32 + 587 * pixel[1] as u32 + 114 * pixel[2] as u32) / 1000;
        pixel[0] = y as u8;
        pixel[1] = y as u8;
        pixel[2] = y as u8;
    }
    out
}

/// A4 in inches, the reference box used to convert pixels into page size.
pub const A4_WIDTH_IN: f32 = 8.27;
pub const A4_HEIGHT_IN: f32 = 11.69;

/// Work out the final pixel size and page DPI.
///
/// The page always fits inside the reference box at its native density, and
/// is capped at `target_dpi`; pixels are never invented (no upscaling) because
/// resampling a scan upwards only adds blur and file size.
pub fn capped_page_size(
    width: u32,
    height: u32,
    target_dpi: f32,
    max_width_in: f32,
    max_height_in: f32,
) -> (u32, u32, f32) {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let fit_dpi = (w / max_width_in.max(0.1)).max(h / max_height_in.max(0.1));
    let dpi = target_dpi.max(1.0).min(fit_dpi);
    if dpi >= fit_dpi * 0.999 {
        return (width, height, fit_dpi);
    }
    let scale = dpi / fit_dpi;
    (
        ((w * scale).round() as u32).max(1),
        ((h * scale).round() as u32).max(1),
        dpi,
    )
}

/// Downsample to the page/DPI budget with one Lanczos pass when needed.
pub fn fit_page_resolution(
    image: RgbaImage,
    target_dpi: f32,
    max_width_in: f32,
    max_height_in: f32,
) -> (RgbaImage, f32) {
    let (w, h) = image.dimensions();
    let (nw, nh, dpi) = capped_page_size(w, h, target_dpi, max_width_in, max_height_in);
    if nw == w && nh == h {
        return (image, dpi);
    }
    let resized = image::imageops::resize(&image, nw, nh, image::imageops::FilterType::Lanczos3);
    (resized, dpi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::sharpness_score;
    use image::Rgba;

    fn page_with_bars() -> RgbaImage {
        let mut img = RgbaImage::from_pixel(600, 800, Rgba([250, 250, 248, 255]));
        for y in (100..700).step_by(45) {
            for x in 70..530 {
                for dy in 0..5 {
                    img.put_pixel(x, y + dy, Rgba([25, 25, 25, 255]));
                }
            }
        }
        img
    }

    #[test]
    fn full_page_without_rotation_is_stable() {
        let opts = ScanOptions {
            quad: None,
            auto_detect: false,
            deskew: DeskewMode::Off,
            crop: CropMode::Off,
            ..Default::default()
        };
        let out = process_image(&page_with_bars(), &opts).unwrap();
        assert_eq!(out.image.dimensions(), (600, 800));
        assert_eq!(out.deskew_deg, 0.0);
    }

    #[test]
    fn preview_uses_scaled_export_geometry() {
        let opts = ScanOptions {
            auto_detect: false,
            deskew: DeskewMode::Off,
            crop: CropMode::Auto,
            enhance: EnhanceOptions {
                shadow: 0.0,
                color: 0.0,
                contrast: 0.0,
                sharpen: 0.0,
            },
            ..Default::default()
        };
        let full = process_image(&page_with_bars(), &opts).unwrap();
        let preview = process_image_scaled(&page_with_bars(), &opts, 0.5).unwrap();
        assert!((preview.image.width() as f32 - full.image.width() as f32 * 0.5).abs() <= 1.0);
        assert!((preview.image.height() as f32 - full.image.height() as f32 * 0.5).abs() <= 1.0);
        let full_crop = (
            full.crop.x as f32 / full.warped_size.0 as f32,
            full.crop.y as f32 / full.warped_size.1 as f32,
            full.crop.width as f32 / full.warped_size.0 as f32,
            full.crop.height as f32 / full.warped_size.1 as f32,
        );
        let preview_crop = (
            preview.crop.x as f32 / preview.warped_size.0 as f32,
            preview.crop.y as f32 / preview.warped_size.1 as f32,
            preview.crop.width as f32 / preview.warped_size.0 as f32,
            preview.crop.height as f32 / preview.warped_size.1 as f32,
        );
        for (a, b) in [full_crop.0, full_crop.1, full_crop.2, full_crop.3]
            .into_iter()
            .zip([
                preview_crop.0,
                preview_crop.1,
                preview_crop.2,
                preview_crop.3,
            ])
        {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }
        assert_eq!(crop_margin_px(CropMode::Margin(2.0), 300.0, 1.0), 24);
        assert_eq!(crop_margin_px(CropMode::Margin(2.0), 300.0, 0.5), 12);
    }

    #[test]
    fn pipeline_stages_are_ordered_and_composable() {
        struct CornerMark;
        impl PipelineStage for CornerMark {
            fn name(&self) -> &'static str {
                "corner-mark"
            }

            fn apply(&self, state: &mut PipelineState<'_>) -> Result<()> {
                state.image_mut()?.put_pixel(0, 0, Rgba([1, 2, 3, 255]));
                Ok(())
            }
        }

        let mut pipeline = ScanPipeline::default();
        assert_eq!(
            pipeline.stage_names().collect::<Vec<_>>(),
            [
                "geometry", "resample", "shadow", "color", "contrast", "sharpen", "crop",
                "page-fit"
            ]
        );
        assert!(pipeline.insert_stage_before("crop", CornerMark));
        let opts = ScanOptions {
            auto_detect: false,
            deskew: DeskewMode::Off,
            crop: CropMode::Off,
            enhance: EnhanceOptions {
                shadow: 0.0,
                color: 0.0,
                contrast: 0.0,
                sharpen: 0.0,
            },
            ..Default::default()
        };
        let out = pipeline.run(&page_with_bars(), &opts, 1.0).unwrap();
        assert_eq!(out.image.get_pixel(0, 0), &Rgba([1, 2, 3, 255]));
        assert!(pipeline.remove_stage("corner-mark"));
    }

    #[test]
    fn enhancement_stages_have_independent_strength() {
        let mut image = page_with_bars();
        let sharpness_before = sharpness_score(&image);
        unsharp_mask(&mut image, 1.0);
        assert!(sharpness_score(&image) > sharpness_before);

        let mut untouched = page_with_bars();
        let before = untouched.clone();
        remove_shadow(&mut untouched, 0.0);
        correct_color(&mut untouched, 0.0);
        adjust_contrast(&mut untouched, 0.0);
        unsharp_mask(&mut untouched, 0.0);
        assert_eq!(untouched, before);
    }

    #[test]
    fn legacy_enhance_settings_keep_their_original_look() {
        let enabled: EnhanceOptions =
            serde_json::from_str(r#"{"background_whiten":true,"strength":0.6}"#).unwrap();
        assert!((enabled.shadow - 0.6).abs() < 1e-6);
        assert_eq!(enabled.color, 0.0);
        assert_eq!(enabled.contrast, 0.0);
        assert_eq!(enabled.sharpen, 0.0);

        let disabled: EnhanceOptions =
            serde_json::from_str(r#"{"background_whiten":false,"strength":0.6}"#).unwrap();
        assert!(!disabled.is_enabled());
    }

    #[test]
    fn auto_crop_trims_white_border() {
        let opts = ScanOptions {
            auto_detect: false,
            deskew: DeskewMode::Off,
            crop: CropMode::Auto,
            ..Default::default()
        };
        let out = process_image(&page_with_bars(), &opts).unwrap();
        assert!(out.image.width() < 600);
        assert!(out.image.height() < 800);
        assert!(out.image.width() > 400);
    }

    #[test]
    fn page_size_caps_dpi_without_upscaling() {
        let (w, h, dpi) = capped_page_size(2480, 3508, 300.0, A4_WIDTH_IN, A4_HEIGHT_IN);
        assert_eq!((w, h), (2480, 3508));
        assert!((dpi - 300.0).abs() < 1.0);

        let (w, h, dpi) = capped_page_size(2480, 3508, 150.0, A4_WIDTH_IN, A4_HEIGHT_IN);
        assert_eq!((w, h), (1240, 1754));
        assert!((dpi - 150.0).abs() < 1.0);

        let (w, h, dpi) = capped_page_size(1000, 1414, 600.0, A4_WIDTH_IN, A4_HEIGHT_IN);
        assert_eq!((w, h), (1000, 1414));
        assert!(dpi < 130.0);
    }

    #[test]
    fn explicit_page_size_and_padding_are_applied_consistently() {
        let opts = ScanOptions {
            quad: None,
            auto_detect: false,
            deskew: DeskewMode::Off,
            crop: CropMode::Off,
            enhance: EnhanceOptions {
                shadow: 0.0,
                color: 0.0,
                contrast: 0.0,
                sharpen: 0.0,
            },
            dewarp: false,
            gutter: None,
            mesh_strength: 0.85,
            neural_dewarp: false,
            dpi: 300.0,
            page_size: PageSize::IdCard,
            fit: FitMode::Contain,
            padding: Padding::uniform(1.0),
        };
        let full = process_image(&page_with_bars(), &opts).unwrap();
        assert_eq!(full.image.dimensions(), (1011, 638));
        assert!((full.output_dpi - 300.0).abs() < 1e-6);

        let preview = process_image_scaled(&page_with_bars(), &opts, 0.5).unwrap();
        assert_eq!(preview.image.dimensions(), (506, 319));
        assert!((preview.output_dpi - 300.0).abs() < 1e-6);
    }
}
