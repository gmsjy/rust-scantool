//! Objective image-quality measurements used by regression tests and the UI.

use image::{GrayImage, RgbaImage};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SharpnessMetrics {
    /// Mean squared Sobel gradient. Higher values indicate more edge energy.
    pub tenengrad: f32,
    /// Variance of the 4-neighbour Laplacian. Sensitive to fine text edges.
    pub laplacian_variance: f32,
}

pub fn measure_sharpness(image: &RgbaImage) -> SharpnessMetrics {
    let gray: GrayImage = image::DynamicImage::ImageRgba8(image.clone()).to_luma8();
    let (w, h) = gray.dimensions();
    if w < 3 || h < 3 {
        return SharpnessMetrics::default();
    }

    let mut gradient_sum = 0.0f64;
    let mut gradient_count = 0u64;
    let mut laplacian_sum = 0.0f64;
    let mut laplacian_square_sum = 0.0f64;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at = |dx: i32, dy: i32| -> f64 {
                gray.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32)[0] as f64
            };
            let gx =
                -at(-1, -1) + at(1, -1) - 2.0 * at(-1, 0) + 2.0 * at(1, 0) - at(-1, 1) + at(1, 1);
            let gy =
                -at(-1, -1) - 2.0 * at(0, -1) - at(1, -1) + at(-1, 1) + 2.0 * at(0, 1) + at(1, 1);
            gradient_sum += gx * gx + gy * gy;
            gradient_count += 1;

            let centre = at(0, 0);
            let laplacian = at(-1, 0) + at(1, 0) + at(0, -1) + at(0, 1) - 4.0 * centre;
            laplacian_sum += laplacian;
            laplacian_square_sum += laplacian * laplacian;
        }
    }

    let count = gradient_count.max(1) as f64;
    let laplacian_mean = laplacian_sum / count;
    SharpnessMetrics {
        tenengrad: (gradient_sum / count) as f32,
        laplacian_variance: (laplacian_square_sum / count - laplacian_mean * laplacian_mean) as f32,
    }
}

pub fn sharpness_score(image: &RgbaImage) -> f32 {
    measure_sharpness(image).tenengrad
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn text_like_page() -> RgbaImage {
        let mut image = RgbaImage::from_pixel(480, 640, Rgba([245, 245, 240, 255]));
        for y in (60..580).step_by(36) {
            for x in 50..430 {
                for dy in 0..7 {
                    image.put_pixel(x, y + dy, Rgba([25, 25, 25, 255]));
                }
            }
        }
        image
    }

    #[test]
    fn sharp_edges_score_higher_than_blurred_ones() {
        let sharp = text_like_page();
        let blurred = imageproc::filter::gaussian_blur_f32(
            &image::DynamicImage::ImageRgba8(sharp.clone()).to_luma8(),
            3.0,
        );
        let mut blurred_rgba = sharp.clone();
        for (x, y, pixel) in blurred_rgba.enumerate_pixels_mut() {
            let value = blurred.get_pixel(x, y)[0];
            *pixel = Rgba([value, value, value, 255]);
        }
        assert!(sharpness_score(&sharp) > sharpness_score(&blurred_rgba) * 2.0);
    }

    #[test]
    fn flat_page_has_zero_gradient() {
        let flat = RgbaImage::from_pixel(64, 64, Rgba([220, 220, 220, 255]));
        assert_eq!(sharpness_score(&flat), 0.0);
    }
}
