use anyhow::{Context, Result};
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings, render};
use image::RgbaImage;
use std::path::Path;

pub fn pdf_page_count(path: impl AsRef<Path>) -> Result<usize> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("read PDF {}", path.as_ref().display()))?;
    let pdf = Pdf::new(bytes).map_err(|e| anyhow::anyhow!("parse PDF: {e:?}"))?;
    Ok(pdf.pages().len())
}

/// Render one page (1-based) to RGBA, fitted into `max_px`.
pub fn render_pdf_page(
    path: impl AsRef<Path>,
    page_number: usize,
    max_px: u32,
) -> Result<RgbaImage> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("read PDF {}", path.as_ref().display()))?;
    render_pdf_page_bytes(&bytes, page_number, max_px)
}

pub fn render_pdf_page_bytes(bytes: &[u8], page_number: usize, max_px: u32) -> Result<RgbaImage> {
    let pdf = Pdf::new(bytes.to_vec()).map_err(|e| anyhow::anyhow!("parse PDF: {e:?}"))?;
    let pages = pdf.pages();
    let index = page_number
        .checked_sub(1)
        .context("page numbers are 1-based")?;
    let page = pages
        .get(index)
        .with_context(|| format!("page {page_number} out of range"))?;
    let (w, h) = page.render_dimensions();
    let longest = w.max(h).max(1.0);
    let scale = (max_px as f32 / longest).clamp(0.05, 8.0);
    let cache = RenderCache::new();
    let interpreter = InterpreterSettings::default();
    let render_settings = RenderSettings::default();
    let pixmap_settings = PixmapSettings {
        x_scale: scale,
        y_scale: scale,
        bg_color: WHITE,
    };
    let pixmap = render(
        page,
        &cache,
        &interpreter,
        &render_settings,
        &pixmap_settings,
    );
    let png = pixmap
        .into_png()
        .map_err(|e| anyhow::anyhow!("encode rendered page: {e:?}"))?;
    Ok(image::load_from_memory(&png)?.into_rgba8())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::{RasterEncoding, RasterPage, images_to_pdf};
    use image::Rgba;

    #[test]
    fn renders_a_generated_pdf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page.pdf");
        let mut img = RgbaImage::from_pixel(200, 280, Rgba([255, 255, 255, 255]));
        for y in 40..240 {
            for x in 20..180 {
                img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
            }
        }
        images_to_pdf(
            &[RasterPage {
                image: img,
                dpi: 200.0,
                encoding: RasterEncoding::Jpeg(90),
            }],
            &path,
        )
        .unwrap();
        assert_eq!(pdf_page_count(&path).unwrap(), 1);
        let rendered = render_pdf_page(&path, 1, 300).unwrap();
        assert!(rendered.width() > 0);
        assert!(rendered.pixels().any(|p| p[0] < 100));
    }
}
