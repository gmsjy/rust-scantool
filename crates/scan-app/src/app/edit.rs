//! Per-page editing: quad, deskew, crop, enhance, scene, rotation.

use super::*;

impl ScanApp {
    pub fn auto_detect(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        self.candidate_quad = None;
        let Some(PageItem::Image(page)) = self.pages.get(index) else {
            return;
        };
        let new_quad = detect_document_quad(&page.original)
            .map(|q| Quad::normalized(q.points, page.original.width(), page.original.height()))
            .unwrap_or_else(|| Quad::full(1.0, 1.0));
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.quad = new_quad;
            page.quad_source = QuadSource::Classic;
            page.quad_confidence = None;
            page.deskew = DeskewMode::Auto;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        self.status = "已自动检测页面边缘".into();
        self.maybe_neural_detect(index, cx);
        cx.notify();
    }
    /// Rescue a failed classical detection with the bundled DocAligner model.
    ///
    /// Runs when the classical result fell back to the full frame, or when
    /// it looks suspicious (a corner pinned to the image border while the
    /// page is tilted). A confident neural quad replaces the classical one;
    /// otherwise the classical result is kept. Inference is background work.
    pub(super) fn maybe_neural_detect(&mut self, index: usize, cx: &mut Context<Self>) {
        if !scan_core::neural::docaligner::available() {
            return;
        }
        let Some(PageItem::Image(page)) = self.pages.get(index) else {
            return;
        };
        let full_frame = quad_is_full_frame(page.quad);
        if !full_frame && !quad_looks_suspicious(page.quad) {
            return;
        }
        self.neural_redetect(index, cx);
    }
    /// Explicit neural re-detection (architecture review M6): always runs
    /// DocAligner, regardless of how suspicious the classical quad looks.
    pub fn neural_redetect_selected(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        if !scan_core::neural::docaligner::available() {
            self.error =
                Some("神经四角模型不可用：需要 models/docaligner/docaligner-lcnet100.onnx".into());
            cx.notify();
            return;
        }
        if !matches!(self.pages.get(index), Some(PageItem::Image(_))) {
            return;
        }
        self.neural_redetect(index, cx);
    }
    fn neural_redetect(&mut self, index: usize, cx: &mut Context<Self>) {
        let Some(PageItem::Image(page)) = self.pages.get(index) else {
            return;
        };
        let full_frame = quad_is_full_frame(page.quad);
        let id = page.id;
        let preview = page.preview_src.clone();
        let classical = page.quad;
        self.status = if full_frame {
            "传统边缘检测未找到纸张，正在用神经模型识别四角…".into()
        } else {
            "传统四角可疑，正在用神经模型复核…".into()
        };
        let executor = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let detected = executor
                .spawn(async move {
                    let start = std::time::Instant::now();
                    let scored = scan_core::neural::docaligner::detect_quad_scored(&preview).map(
                        |(quad, confidence)| {
                            (
                                Quad::normalized(quad.points, preview.width(), preview.height()),
                                confidence,
                            )
                        },
                    );
                    (scored, start.elapsed().as_millis() as u64)
                })
                .await;
            this.update(cx, |app, cx| {
                let Some(index) = app.page_index(id) else {
                    return;
                };
                let Some(PageItem::Image(page)) = app.pages.get_mut(index) else {
                    return;
                };
                // The user may have dragged corners while inference ran.
                if page.quad != classical {
                    return;
                }
                match detected {
                    (Some((quad, confidence)), elapsed)
                        if confidence >= 0.6 && !quad_is_full_frame(quad) =>
                    {
                        page.quad = quad;
                        page.quad_source = QuadSource::Neural;
                        page.quad_confidence = Some(confidence);
                        page.neural_ms = elapsed;
                        app.invalidate_ocr(index);
                        app.refresh_image(index, cx);
                        app.status = format!(
                            "神经模型已识别页面四角（置信度 {:.0}%，{} ms），可继续手动微调",
                            confidence * 100.0,
                            elapsed
                        )
                        .into();
                    }
                    (result, elapsed) => {
                        page.neural_ms = elapsed;
                        if let Some((_, confidence)) = result {
                            page.quad_confidence = Some(confidence);
                        }
                        app.status = if full_frame {
                            "神经模型也未找到纸张边缘，请手动拖四点".into()
                        } else {
                            "神经复核未通过，保留传统检测结果".into()
                        };
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }
    pub fn toggle_neural_dewarp(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        if !scan_core::neural::uvdoc::available() {
            self.error = Some("未找到 UVDoc 模型（models/uvdoc/uvdoc-mit.onnx）".into());
            cx.notify();
            return;
        }
        let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
            return;
        };
        page.neural_dewarp = !page.neural_dewarp;
        let enabled = page.neural_dewarp;
        self.invalidate_ocr(index);
        if enabled {
            if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
                page.neural_dewarp_pending = true;
            }
            self.status = "正在加载神经展平模型…".into();
            cx.notify();
            self.refresh_image(index, cx);
        } else {
            self.refresh_image(index, cx);
            self.status = "已关闭神经展平".into();
            cx.notify();
        }
    }
    pub fn reset_quad(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        self.candidate_quad = None;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.quad = Quad::full(1.0, 1.0);
            page.quad_source = QuadSource::Manual;
            page.quad_confidence = None;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn set_deskew(&mut self, mode: DeskewMode, cx: &mut Context<Self>) {
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.deskew = mode;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn nudge_deskew(&mut self, tenths: i32, cx: &mut Context<Self>) {
        let index = self.selected;
        let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
            return;
        };
        let current = match page.deskew {
            DeskewMode::Manual(v) => v,
            DeskewMode::Auto => (page.detected_deg * 10.0).round() as i32,
            DeskewMode::Off => 0,
        };
        page.deskew = DeskewMode::Manual((current + tenths).clamp(-100, 100));
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn set_crop(&mut self, mode: CropMode, cx: &mut Context<Self>) {
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.crop = mode;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn nudge_enhance(&mut self, kind: EnhanceKind, delta: f32, cx: &mut Context<Self>) {
        if kind == EnhanceKind::Mesh {
            let index = self.selected;
            if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
                page.mesh_strength = (page.mesh_strength + delta).clamp(0.0, 1.0);
            }
            self.invalidate_ocr(index);
            self.refresh_image(index, cx);
            cx.notify();
            return;
        }
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            let field = kind.field(&mut page.enhance);
            *field = (*field + delta).clamp(0.0, 1.0);
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn toggle_dewarp(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.dewarp = !page.dewarp;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn rotate_image(&mut self, clockwise: bool, cx: &mut Context<Self>) {
        let index = self.selected;
        self.candidate_quad = None;
        let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
            return;
        };
        let new_original = if clockwise {
            imageops::rotate90(&*page.original)
        } else {
            imageops::rotate270(&*page.original)
        };
        let new_preview = if clockwise {
            imageops::rotate90(&*page.preview_src)
        } else {
            imageops::rotate270(&*page.preview_src)
        };
        let quad = Quad::new(page.quad.points.map(|p| {
            if clockwise {
                Point::new(1.0 - p.y, p.x)
            } else {
                Point::new(p.y, 1.0 - p.x)
            }
        }));
        page.original = Arc::new(new_original);
        page.preview_src = Arc::new(new_preview);
        let source_gpu = render_image(&page.preview_src);
        page.source_gpu = source_gpu;
        page.quad = quad;
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn rotate_pdf(&mut self, clockwise: bool, cx: &mut Context<Self>) {
        let index = self.selected;
        let Some(PageItem::Pdf(page)) = self.pages.get_mut(index) else {
            return;
        };
        let rotated = if clockwise {
            imageops::rotate90(&*page.preview)
        } else {
            imageops::rotate270(&*page.preview)
        };
        page.preview = Arc::new(rotated);
        page.preview_gpu = render_image(&page.preview);
        page.rotation = (page.rotation + if clockwise { 90 } else { 270 }).rem_euclid(360);
        self.view = ViewMode::Result;
        cx.notify();
    }
    pub fn set_preset(&mut self, preset: Preset, cx: &mut Context<Self>) {
        self.preset = preset;
        self.invalidate_all_ocr();
        let indices: Vec<usize> = self
            .pages
            .iter()
            .enumerate()
            .filter_map(|(index, page)| matches!(page, PageItem::Image(_)).then_some(index))
            .collect();
        for index in indices {
            self.refresh_image(index, cx);
        }
        cx.notify();
    }
    pub fn toggle_lossless(&mut self, cx: &mut Context<Self>) {
        self.lossless = !self.lossless;
        cx.notify();
    }
    pub fn toggle_grayscale(&mut self, cx: &mut Context<Self>) {
        self.grayscale = !self.grayscale;
        cx.notify();
    }
    pub fn toggle_g4(&mut self, cx: &mut Context<Self>) {
        self.g4 = !self.g4;
        if self.g4 {
            self.grayscale = true;
        }
        let indices: Vec<usize> = (0..self.pages.len()).collect();
        for index in indices {
            self.refresh_image(index, cx);
        }
        cx.notify();
    }
    pub fn toggle_ocr(&mut self, cx: &mut Context<Self>) {
        self.ocr = !self.ocr;
        cx.notify();
    }
    pub fn set_ocr_model(&mut self, model: OcrModel, cx: &mut Context<Self>) {
        if self.ocr_model != model {
            self.invalidate_all_ocr();
        }
        self.ocr_model = model;
        self.ocr = true;
        cx.notify();
    }
    pub fn apply_scene(&mut self, kind: SceneKind, cx: &mut Context<Self>) {
        let template = kind.template();
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.scene = kind;
            page.scene_confidence = 1.0;
            page.scene_applied = true;
            page.page_size = template.page_size;
            page.fit = template.fit;
            page.crop = template.crop;
            page.enhance = template.enhance;
            page.dewarp = template.dewarp;
            page.gutter = None;
            page.mesh_strength = 0.85;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        self.status = format!("已套用{}模板（页面尺寸、裁切、增强与展平）", kind.label()).into();
        cx.notify();
    }
    pub fn reclassify_selected(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        let Some(PageItem::Image(page)) = self.pages.get(index) else {
            self.error = Some("请先选择一张图片页".into());
            cx.notify();
            return;
        };
        let filename = page
            .path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_default();
        let mut guess = classify_scene(&filename, page.original.width(), page.original.height());
        if let Some(ocr) = &page.ocr_page
            && let Some(text_guess) = classify_scene_text(&ocr.text())
            && text_guess.confidence >= guess.confidence
        {
            guess = text_guess;
        }
        let apply = guess.confidence >= 0.75;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.scene = guess.kind;
            page.scene_confidence = guess.confidence;
            page.scene_applied = apply;
            if apply {
                let template = guess.kind.template();
                page.page_size = template.page_size;
                page.fit = template.fit;
                page.crop = template.crop;
                page.enhance = template.enhance;
                page.dewarp = template.dewarp;
                page.gutter = None;
                page.mesh_strength = 0.85;
            }
        }
        if apply {
            self.invalidate_ocr(index);
            self.refresh_image(index, cx);
            self.status = format!(
                "已自动套用{}模板（置信度 {:.0}%）",
                guess.kind.label(),
                guess.confidence * 100.0
            )
            .into();
        } else {
            self.status = format!(
                "分类建议：{}（{:.0}%），按需点击模板确认",
                guess.kind.label(),
                guess.confidence * 100.0
            )
            .into();
        }
        self.error = None;
        cx.notify();
    }
    pub fn toggle_local_detect(&mut self, cx: &mut Context<Self>) {
        self.local_detect = !self.local_detect;
        self.roi_start = None;
        self.roi_end = None;
        self.status = if self.local_detect {
            self.view = ViewMode::Corners;
            "局部重识别：在预览中拖出一个包含页面边缘的矩形".into()
        } else {
            "已退出局部重识别".into()
        };
        cx.notify();
    }
    fn local_redetect(&mut self, cx: &mut Context<Self>) {
        let (Some(start), Some(end)) = (self.roi_start.take(), self.roi_end.take()) else {
            return;
        };
        let (x0, x1) = (start.x.min(end.x), start.x.max(end.x));
        let (y0, y1) = (start.y.min(end.y), start.y.max(end.y));
        if (x1 - x0) < 0.04 || (y1 - y0) < 0.04 {
            self.error = Some("选区太小，请拖出更大的范围以包含纸张边缘".into());
            self.status = "局部重识别需要更大的选区".into();
            cx.notify();
            return;
        }
        let index = self.selected;
        let Some(PageItem::Image(page)) = self.pages.get(index) else {
            return;
        };
        match detect_document_quad_roi(&page.original, [x0, y0, x1, y1]) {
            Some(quad) => {
                self.candidate_quad = Some(quad);
                self.error = None;
                self.status =
                    "局部重识别得到候选四点（黄色）；尚未改变页面，请选择采用或放弃".into();
            }
            None => {
                self.error = Some("选区内未检测到清晰页面边缘，请扩大范围或换一处重试".into());
                self.status = "局部重识别失败".into();
            }
        }
        cx.notify();
    }
    pub fn adopt_candidate(&mut self, cx: &mut Context<Self>) {
        let Some(quad) = self.candidate_quad.take() else {
            return;
        };
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.quad = quad;
            page.quad_source = QuadSource::Classic;
            page.quad_confidence = None;
            page.deskew = DeskewMode::Auto;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        self.status = "已采用候选四点，可继续拖动角点微调".into();
        cx.notify();
    }
    pub fn discard_candidate(&mut self, cx: &mut Context<Self>) {
        self.candidate_quad = None;
        self.status = "已放弃候选四点，页面保持不变".into();
        cx.notify();
    }
    pub fn on_preview_mouse_down(&mut self, event: &MouseDownEvent, cx: &mut Context<Self>) {
        if self.view != ViewMode::Corners {
            return;
        }
        let Some(rect) = self.preview_rect() else {
            self.status = "预览区域尚未就绪，请稍后再试".into();
            cx.notify();
            return;
        };
        if self.local_detect {
            let nx =
                ((pf(event.position.x) - pf(rect.origin.x)) / pf(rect.size.width)).clamp(0.0, 1.0);
            let ny =
                ((pf(event.position.y) - pf(rect.origin.y)) / pf(rect.size.height)).clamp(0.0, 1.0);
            let corner = Point::new(nx, ny);
            self.roi_start = Some(corner);
            self.roi_end = Some(corner);
            self.dragging_corner = None;
            self.status = "拖出选区，松开后在该区域重新识别页面边缘".into();
            cx.notify();
            return;
        }
        let Some(PageItem::Image(page)) = self.pages.get(self.selected) else {
            return;
        };
        let mut best = None;
        for (i, p) in page.quad.points.iter().enumerate() {
            let screen = point(
                px(pf(rect.origin.x) + p.x * pf(rect.size.width)),
                px(pf(rect.origin.y) + p.y * pf(rect.size.height)),
            );
            let dx = pf(screen.x) - pf(event.position.x);
            let dy = pf(screen.y) - pf(event.position.y);
            if dx * dx + dy * dy < 34.0 * 34.0 {
                best = Some(i);
                break;
            }
        }
        self.dragging_corner = best;
        if best.is_some() {
            self.status = "拖动角点，松开后更新预览".into();
        } else {
            self.status = "请点在蓝色角点附近再拖动".into();
        }
        cx.notify();
    }
    pub fn start_corner_drag(&mut self, corner: usize, cx: &mut Context<Self>) {
        if self.view != ViewMode::Corners || self.local_detect || self.selected_image().is_none() {
            return;
        }
        self.dragging_corner = Some(corner);
        self.status = "拖动角点，松开后更新预览".into();
        cx.notify();
    }
    pub fn on_preview_mouse_move(&mut self, event: &MouseMoveEvent) {
        if self.local_detect && self.roi_start.is_some() {
            let Some(rect) = self.preview_rect() else {
                return;
            };
            let nx =
                ((pf(event.position.x) - pf(rect.origin.x)) / pf(rect.size.width)).clamp(0.0, 1.0);
            let ny =
                ((pf(event.position.y) - pf(rect.origin.y)) / pf(rect.size.height)).clamp(0.0, 1.0);
            self.roi_end = Some(Point::new(nx, ny));
            return;
        }
        let Some(corner) = self.dragging_corner else {
            return;
        };
        let Some(rect) = self.preview_rect() else {
            return;
        };
        let nx = ((pf(event.position.x) - pf(rect.origin.x)) / pf(rect.size.width)).clamp(0.0, 1.0);
        let ny =
            ((pf(event.position.y) - pf(rect.origin.y)) / pf(rect.size.height)).clamp(0.0, 1.0);
        let index = self.selected;
        {
            let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
                return;
            };
            let old = page.quad.points[corner];
            if (old.x - nx).abs() < 0.001 && (old.y - ny).abs() < 0.001 {
                return;
            }
            // Keep each handle on its own side of the opposite corner so a
            // careless drag cannot fold the page into a bow-tie.
            let opposite = page.quad.points[(corner + 2) % 4];
            let (nx, ny) = match corner {
                0 => (nx.min(opposite.x - 0.01), ny.min(opposite.y - 0.01)),
                1 => (nx.max(opposite.x + 0.01), ny.min(opposite.y - 0.01)),
                2 => (nx.max(opposite.x + 0.01), ny.max(opposite.y + 0.01)),
                _ => (nx.min(opposite.x - 0.01), ny.max(opposite.y + 0.01)),
            };
            page.quad.points[corner] = Point::new(nx.clamp(0.0, 1.0), ny.clamp(0.0, 1.0));
            page.quad_source = QuadSource::Manual;
            page.quad_confidence = None;
        }
    }
    pub fn on_preview_mouse_up(&mut self, _event: &MouseUpEvent, cx: &mut Context<Self>) {
        if self.local_detect && self.roi_start.is_some() {
            self.local_redetect(cx);
            return;
        }
        if self.dragging_corner.take().is_some() {
            self.invalidate_ocr(self.selected);
            self.refresh_image(self.selected, cx);
            cx.notify();
        }
    }
}
