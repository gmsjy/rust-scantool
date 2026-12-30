//! Physical page sizes, fitting policy and canvas padding.

use crate::pipeline::{A4_HEIGHT_IN, A4_WIDTH_IN, fit_page_resolution};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PageSize {
    /// Keep the processed page's own aspect ratio and pixel size.
    Auto,
    A4,
    A4Landscape,
    A5,
    Letter,
    IdCard,
    Passport,
    Custom {
        width_mm: f32,
        height_mm: f32,
    },
}

impl Default for PageSize {
    fn default() -> Self {
        Self::Auto
    }
}

impl PageSize {
    pub fn dimensions_mm(self) -> Option<(f32, f32)> {
        match self {
            Self::Auto => None,
            Self::A4 => Some((210.0, 297.0)),
            Self::A4Landscape => Some((297.0, 210.0)),
            Self::A5 => Some((148.0, 210.0)),
            Self::Letter => Some((215.9, 279.4)),
            Self::IdCard => Some((85.6, 54.0)),
            Self::Passport => Some((125.0, 88.0)),
            Self::Custom {
                width_mm,
                height_mm,
            } => Some((width_mm.clamp(10.0, 1000.0), height_mm.clamp(10.0, 1000.0))),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "原始比例",
            Self::A4 => "A4",
            Self::A4Landscape => "A4 横向",
            Self::A5 => "A5",
            Self::Letter => "Letter",
            Self::IdCard => "身份证",
            Self::Passport => "护照",
            Self::Custom { .. } => "自定义",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitMode {
    #[default]
    Contain,
    Cover,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Padding {
    pub left_mm: f32,
    pub right_mm: f32,
    pub top_mm: f32,
    pub bottom_mm: f32,
}

impl Padding {
    pub fn uniform(mm: f32) -> Self {
        let mm = mm.max(0.0);
        Self {
            left_mm: mm,
            right_mm: mm,
            top_mm: mm,
            bottom_mm: mm,
        }
    }

    pub fn is_zero(self) -> bool {
        self.left_mm <= 0.0 && self.right_mm <= 0.0 && self.top_mm <= 0.0 && self.bottom_mm <= 0.0
    }

    pub fn clamped(self) -> Self {
        Self {
            left_mm: self.left_mm.clamp(0.0, 100.0),
            right_mm: self.right_mm.clamp(0.0, 100.0),
            top_mm: self.top_mm.clamp(0.0, 100.0),
            bottom_mm: self.bottom_mm.clamp(0.0, 100.0),
        }
    }

    pub fn pixels(self, dpi: f32) -> (u32, u32, u32, u32) {
        let scale = dpi.max(1.0) / 25.4;
        (
            (self.left_mm * scale).round() as u32,
            (self.right_mm * scale).round() as u32,
            (self.top_mm * scale).round() as u32,
            (self.bottom_mm * scale).round() as u32,
        )
    }
}

pub fn pad_image(image: &RgbaImage, padding: Padding, dpi: f32) -> RgbaImage {
    let padding = padding.clamped();
    if padding.is_zero() {
        return image.clone();
    }
    let (left, right, top, bottom) = padding.pixels(dpi);
    let width = image.width().saturating_add(left).saturating_add(right);
    let height = image.height().saturating_add(top).saturating_add(bottom);
    let mut out = RgbaImage::from_pixel(width.max(1), height.max(1), Rgba([255; 4]));
    image::imageops::replace(&mut out, image, left as i64, top as i64);
    out
}

/// Fit the processed page into its configured physical page.
pub fn fit_page_to_spec(
    image: RgbaImage,
    target_dpi: f32,
    page_size: PageSize,
    fit: FitMode,
) -> (RgbaImage, f32) {
    fit_page_to_spec_scaled(image, target_dpi, page_size, fit, 1.0)
}

pub fn target_page_pixels(
    page_size: PageSize,
    target_dpi: f32,
    render_scale: f32,
) -> Option<(u32, u32)> {
    let (width_mm, height_mm) = page_size.dimensions_mm()?;
    let dpi = target_dpi.max(1.0) * render_scale.clamp(0.01, 1.0);
    Some((
        ((width_mm / 25.4) * dpi).round().clamp(8.0, 30_000.0) as u32,
        ((height_mm / 25.4) * dpi).round().clamp(8.0, 30_000.0) as u32,
    ))
}

pub fn fit_page_to_spec_scaled(
    image: RgbaImage,
    target_dpi: f32,
    page_size: PageSize,
    fit: FitMode,
    render_scale: f32,
) -> (RgbaImage, f32) {
    let Some((width_mm, height_mm)) = page_size.dimensions_mm() else {
        return fit_page_resolution(image, target_dpi, A4_WIDTH_IN, A4_HEIGHT_IN);
    };
    let dpi = target_dpi.max(1.0);
    let (target_w, target_h) = target_page_pixels(page_size, target_dpi, render_scale)
        .unwrap_or_else(|| {
            (
                ((width_mm / 25.4) * dpi).round() as u32,
                ((height_mm / 25.4) * dpi).round() as u32,
            )
        });
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return (
            RgbaImage::from_pixel(target_w, target_h, Rgba([255; 4])),
            dpi,
        );
    }
    let scale = match fit {
        FitMode::Contain => (target_w as f32 / w as f32).min(target_h as f32 / h as f32),
        FitMode::Cover => (target_w as f32 / w as f32).max(target_h as f32 / h as f32),
    };
    let scaled_w = ((w as f32 * scale).round() as u32).max(1);
    let scaled_h = ((h as f32 * scale).round() as u32).max(1);
    let scaled = image::imageops::resize(
        &image,
        scaled_w,
        scaled_h,
        image::imageops::FilterType::Lanczos3,
    );
    match fit {
        FitMode::Contain => {
            let mut page = RgbaImage::from_pixel(target_w, target_h, Rgba([255; 4]));
            let x = (target_w as i64 - scaled_w as i64) / 2;
            let y = (target_h as i64 - scaled_h as i64) / 2;
            image::imageops::replace(&mut page, &scaled, x, y);
            (page, dpi)
        }
        FitMode::Cover => {
            let x = (scaled_w - target_w) / 2;
            let y = (scaled_h - target_h) / 2;
            (
                image::imageops::crop_imm(&scaled, x, y, target_w, target_h).to_image(),
                dpi,
            )
        }
    }
}

/// Fit into a fixed physical page while keeping manual padding inside that
/// page. The content is scaled into the page rectangle minus the requested
/// white margins, so the exported MediaBox stays exactly the selected size.
pub fn fit_page_to_spec_padded_scaled(
    image: RgbaImage,
    target_dpi: f32,
    page_size: PageSize,
    fit: FitMode,
    padding: Padding,
    render_scale: f32,
) -> (RgbaImage, f32) {
    let padding = padding.clamped();
    if padding.is_zero() {
        return fit_page_to_spec_scaled(image, target_dpi, page_size, fit, render_scale);
    }
    let Some((width_mm, height_mm)) = page_size.dimensions_mm() else {
        return fit_page_to_spec_scaled(image, target_dpi, page_size, fit, render_scale);
    };
    let dpi = target_dpi.max(1.0);
    let (target_w, target_h) = target_page_pixels(page_size, target_dpi, render_scale)
        .unwrap_or_else(|| {
            (
                ((width_mm / 25.4) * dpi).round() as u32,
                ((height_mm / 25.4) * dpi).round() as u32,
            )
        });
    let (left, right, top, bottom) = padding.pixels(dpi * render_scale.clamp(0.01, 1.0));
    let inner_w = target_w.saturating_sub(left.saturating_add(right)).max(1);
    let inner_h = target_h.saturating_sub(top.saturating_add(bottom)).max(1);
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return (
            RgbaImage::from_pixel(target_w, target_h, Rgba([255; 4])),
            dpi,
        );
    }
    let scale = match fit {
        FitMode::Contain => (inner_w as f32 / w as f32).min(inner_h as f32 / h as f32),
        FitMode::Cover => (inner_w as f32 / w as f32).max(inner_h as f32 / h as f32),
    };
    let scaled_w = ((w as f32 * scale).round() as u32).max(1);
    let scaled_h = ((h as f32 * scale).round() as u32).max(1);
    let scaled = image::imageops::resize(
        &image,
        scaled_w,
        scaled_h,
        image::imageops::FilterType::Lanczos3,
    );
    let mut page = RgbaImage::from_pixel(target_w, target_h, Rgba([255; 4]));
    match fit {
        FitMode::Contain => {
            let x = left as i64 + (inner_w as i64 - scaled_w as i64) / 2;
            let y = top as i64 + (inner_h as i64 - scaled_h as i64) / 2;
            image::imageops::replace(&mut page, &scaled, x, y);
        }
        FitMode::Cover => {
            let x = (scaled_w.saturating_sub(inner_w)) / 2;
            let y = (scaled_h.saturating_sub(inner_h)) / 2;
            let cropped = image::imageops::crop_imm(
                &scaled,
                x,
                y,
                inner_w.min(scaled_w),
                inner_h.min(scaled_h),
            )
            .to_image();
            image::imageops::replace(&mut page, &cropped, left as i64, top as i64);
        }
    }
    (page, dpi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_card_contain_pads_to_exact_aspect() {
        let source = RgbaImage::from_pixel(800, 800, Rgba([20, 30, 40, 255]));
        let (page, dpi) = fit_page_to_spec(source, 300.0, PageSize::IdCard, FitMode::Contain);
        assert_eq!(page.dimensions(), (1011, 638));
        assert_eq!(page.get_pixel(0, 0), &Rgba([255; 4]));
        assert!((dpi - 300.0).abs() < 1e-6);
    }

    #[test]
    fn cover_fills_target_without_white_bars() {
        let source = RgbaImage::from_pixel(1000, 500, Rgba([20, 30, 40, 255]));
        let (page, _) = fit_page_to_spec(source, 300.0, PageSize::A4, FitMode::Cover);
        assert_eq!(page.dimensions(), (2480, 3508));
        assert_eq!(page.get_pixel(0, 0), &Rgba([20, 30, 40, 255]));
    }

    #[test]
    fn padding_is_independent_per_side() {
        let source = RgbaImage::from_pixel(100, 100, Rgba([9, 8, 7, 255]));
        let padded = pad_image(
            &source,
            Padding {
                left_mm: 1.0,
                right_mm: 2.0,
                top_mm: 3.0,
                bottom_mm: 4.0,
            },
            254.0,
        );
        assert_eq!(padded.width(), 130);
        assert_eq!(padded.height(), 170);
        assert_eq!(padded.get_pixel(0, 0), &Rgba([255; 4]));
        assert_eq!(padded.get_pixel(10, 30), &Rgba([9, 8, 7, 255]));
    }

    #[test]
    fn padding_stays_inside_a_fixed_page() {
        let source = RgbaImage::from_pixel(800, 800, Rgba([20, 30, 40, 255]));
        let (page, _) = fit_page_to_spec_padded_scaled(
            source,
            300.0,
            PageSize::IdCard,
            FitMode::Contain,
            Padding::uniform(2.0),
            1.0,
        );
        assert_eq!(page.dimensions(), (1011, 638));
        assert_eq!(page.get_pixel(0, 0), &Rgba([255; 4]));
        assert_eq!(page.get_pixel(1010, 637), &Rgba([255; 4]));
        assert_eq!(page.get_pixel(505, 319), &Rgba([20, 30, 40, 255]));
    }
}
