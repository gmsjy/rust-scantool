//! Background preview rendering and display helpers.

use super::*;

impl ScanApp {
    /// Re-render a page preview on the background executor.
    ///
    /// Every request bumps the page's generation; when a result arrives it
    /// is applied only if it is still the newest request for that page, so
    /// rapid edits coalesce to the latest parameters instead of queueing a
    /// backlog of stale renders. Options are the only input: results never
    /// write parameters back (architecture review H1/H2/M4).
    pub fn refresh_image(&mut self, index: usize, cx: &mut Context<Self>) {
        let dpi = self.preset.target_dpi();
        let jpeg_quality = self.preset.jpeg_quality();
        let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
            return;
        };
        self.preview_generation = self.preview_generation.saturating_add(1);
        let generation = self.preview_generation;
        page.preview_generation = generation;
        let id = page.id;
        let original = page.original.clone();
        let options = page.options(dpi);
        let orig_dims = page.original.dimensions();
        let preview_dims = page.preview_src.dimensions();
        let render_scale = (preview_dims.0 as f32 / orig_dims.0.max(1) as f32)
            .min(preview_dims.1 as f32 / orig_dims.1.max(1) as f32)
            .clamp(0.01, 1.0);
        let executor = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let outcome = executor
                .spawn(async move {
                    let result = process_image_scaled(&original, &options, render_scale)?;
                    let (preview_w, preview_h) = result.image.dimensions();
                    let jpeg_bytes = encode_jpeg(&result.image, jpeg_quality)
                        .map(|bytes| bytes.len() as f64)
                        .unwrap_or(0.0);
                    let out_w = (preview_w as f64 / render_scale as f64).round().max(1.0) as u32;
                    let out_h = (preview_h as f64 / render_scale as f64).round().max(1.0) as u32;
                    let pixel_ratio = (out_w as f64 * out_h as f64)
                        / (preview_w as f64 * preview_h as f64).max(1.0);
                    let estimate = (jpeg_bytes * pixel_ratio).round() as u64;
                    let sharpness = measure_sharpness(&result.image).tenengrad;
                    anyhow::Ok((result, out_w, out_h, estimate, sharpness))
                })
                .await;
            this.update(cx, |app, cx| {
                let Some(index) = app.page_index(id) else {
                    return;
                };
                let Some(PageItem::Image(page)) = app.pages.get(index) else {
                    return;
                };
                if page.preview_generation != generation {
                    return;
                }
                match outcome {
                    Ok((result, out_w, out_h, estimate, sharpness)) => {
                        let gpu = render_image(&result.image);
                        if let Some(PageItem::Image(page)) = app.pages.get_mut(index) {
                            page.result_gpu = Some(gpu);
                            page.result_size = (out_w, out_h);
                            page.result_dpi = result.output_dpi;
                            page.detected_deg = result.deskew_deg;
                            page.estimate_bytes = estimate;
                            page.dewarped = result.dewarped;
                            page.sharpness = sharpness;
                            page.neural_ms = result.neural_ms;
                            page.neural_mesh_stats = result.neural_mesh_stats;
                            if page.neural_dewarp_pending {
                                page.neural_dewarp_pending = false;
                                app.status = match result.neural_mesh_stats {
                                    Some(stats) if stats.applied => format!(
                                        "神经展平已生效（{} ms，内部形变均值 {:.3}）",
                                        stats.inference_ms, stats.inner_mean
                                    )
                                    .into(),
                                    Some(stats) => format!(
                                        "神经展平：弯曲证据不足保持原样（内部均值 {:.3} / p95 {:.3}，{} ms）",
                                        stats.inner_mean, stats.inner_p95, stats.inference_ms
                                    )
                                    .into(),
                                    None => "神经展平：本页由文本行方法处理或模型未运行".into(),
                                };
                            }
                        }
                    }
                    Err(error) => {
                        if let Some(PageItem::Image(page)) = app.pages.get_mut(index) {
                            page.neural_dewarp_pending = false;
                        }
                        app.error = Some(format!("预览失败: {error:#}").into());
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }
    pub fn preview_rect(&self) -> Option<Bounds<Pixels>> {
        let (w, h) = self.selected_item()?.preview_dims();
        let bounds = *self.preview_bounds.borrow();
        if pf(bounds.size.width) <= 1.0 || pf(bounds.size.height) <= 1.0 {
            return None;
        }
        Some(fit_rect(bounds, w, h))
    }
    pub fn page_label(&self) -> String {
        if self.pages.is_empty() {
            "0 / 0".into()
        } else {
            format!("{} / {}", self.selected + 1, self.pages.len())
        }
    }
    pub fn selected_details(&self) -> String {
        match self.selected_item() {
            Some(PageItem::Image(p)) => format!(
                "{}×{} px @{:.0}dpi · {} / {} · 清晰度 {:.0} · 倾斜 {:+.1}° · OCR {} · {}{}",
                p.result_size.0,
                p.result_size.1,
                p.result_dpi,
                p.scene.label(),
                p.page_size.label(),
                p.sharpness,
                p.displayed_angle(),
                p.ocr_state.label(),
                if p.dewarped {
                    "曲面已展平 · "
                } else {
                    ""
                },
                if self.lossless {
                    "无损 Flate".to_string()
                } else if self.grayscale {
                    format!("灰度 JPEG 约 {} KB", p.estimate_bytes * 62 / 100 / 1024)
                } else {
                    format!("JPEG 约 {} KB", p.estimate_bytes / 1024)
                }
            ),
            Some(PageItem::Pdf(p)) => format!(
                "{:.0}×{:.0} pt · 旋转 {}°",
                p.display_pt_size().0,
                p.display_pt_size().1,
                p.total_rotation()
            ),
            None => "暂无页面".into(),
        }
    }
}
