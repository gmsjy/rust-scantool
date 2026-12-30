use anyhow::{Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, RgbaImage};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter};
use std::path::Path;

pub fn load_rgba(path: impl AsRef<Path>) -> Result<RgbaImage> {
    let path = path.as_ref();
    let img = image::ImageReader::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("guess format {}", path.display()))?
        .decode()
        .with_context(|| format!("decode {}", path.display()))?
        .into_rgba8();
    Ok(apply_exif_orientation(path, img))
}

fn apply_exif_orientation(path: &Path, img: RgbaImage) -> RgbaImage {
    let Ok(file) = File::open(path) else {
        return img;
    };
    let mut reader = BufReader::new(file);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) else {
        return img;
    };
    let orientation = exif
        .get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .unwrap_or(1);
    match orientation {
        2 => image::imageops::flip_horizontal(&img),
        3 => image::imageops::rotate180(&img),
        4 => image::imageops::flip_vertical(&img),
        5 => image::imageops::flip_horizontal(&image::imageops::rotate90(&img)),
        6 => image::imageops::rotate90(&img),
        7 => image::imageops::flip_vertical(&image::imageops::rotate90(&img)),
        8 => image::imageops::rotate270(&img),
        _ => img,
    }
}

pub fn encode_jpeg(image: &RgbaImage, quality: u8) -> Result<Vec<u8>> {
    let rgb = DynamicImage::ImageRgba8(image.clone()).into_rgb8();
    let mut bytes = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut bytes, quality.clamp(1, 100));
    encoder.encode_image(&rgb)?;
    Ok(bytes)
}

pub fn encode_png(image: &RgbaImage, dpi: f32) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, image.width(), image.height());
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let ppu = (dpi.max(1.0) / 0.0254).round() as u32;
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: ppu,
            yppu: ppu,
            unit: png::Unit::Meter,
        }));
        let mut writer = encoder.write_header()?;
        writer.write_image_data(image.as_raw())?;
    }
    Ok(bytes)
}

pub fn save_png(path: impl AsRef<Path>, image: &RgbaImage, dpi: f32) -> Result<()> {
    let bytes = encode_png(image, dpi)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

pub fn save_jpeg(path: impl AsRef<Path>, image: &RgbaImage, quality: u8) -> Result<()> {
    let bytes = encode_jpeg(image, quality)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Save an output image with a lossless or high-quality encode.
pub fn save_image(
    path: impl AsRef<Path>,
    image: &RgbaImage,
    dpi: f32,
    jpeg_quality: u8,
) -> Result<()> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => save_jpeg(path, image, jpeg_quality),
        _ => save_png(path, image, dpi),
    }
}

pub fn write_bytes(path: impl AsRef<Path>, bytes: &[u8]) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)?;
    let mut writer = BufWriter::new(file);
    std::io::Write::write_all(&mut writer, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn jpeg_roundtrip_keeps_size() {
        let img = RgbaImage::from_pixel(64, 48, Rgba([30, 60, 90, 255]));
        let bytes = encode_jpeg(&img, 92).unwrap();
        let decoded = image::load_from_memory(&bytes).unwrap().into_rgba8();
        assert_eq!(decoded.dimensions(), (64, 48));
        assert!(bytes.len() > 100);
    }

    #[test]
    fn png_has_phys_chunk() {
        let img = RgbaImage::from_pixel(10, 10, Rgba([1, 2, 3, 255]));
        let bytes = encode_png(&img, 300.0).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("pHYs"));
    }
}
