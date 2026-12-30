//! Page-level OCR jobs and cache invalidation.

use super::*;

impl ScanApp {
    pub(super) fn invalidate_ocr(&mut self, index: usize) {
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.ocr_page = None;
            page.ocr_state = OcrState::Idle;
            page.ocr_generation = page.ocr_generation.saturating_add(1);
        }
    }
    pub(super) fn invalidate_all_ocr(&mut self) {
        let indices: Vec<usize> = (0..self.pages.len()).collect();
        for index in indices {
            self.invalidate_ocr(index);
        }
    }
    pub fn ocr_current_page(&mut self, cx: &mut Context<Self>) {
        let Some(PageItem::Image(page)) = self.pages.get(self.selected) else {
            self.error = Some("请先选择一张图片页".into());
            cx.notify();
            return;
        };
        let ids = vec![page.id];
        self.start_ocr(ids, cx);
    }
    pub fn ocr_selected_pages(&mut self, cx: &mut Context<Self>) {
        if self.selection.is_empty() {
            self.error = Some("请先在左侧勾选要识别的页面".into());
            cx.notify();
            return;
        }
        let ids: Vec<PageId> = self
            .pages
            .iter()
            .filter_map(|page| match page {
                PageItem::Image(page) if self.selection.contains(&page.id) => Some(page.id),
                _ => None,
            })
            .collect();
        if ids.is_empty() {
            self.error = Some("选中的页面里没有可识别的图片页（PDF 页保留原文字层）".into());
            cx.notify();
            return;
        }
        self.start_ocr(ids, cx);
    }
    fn start_ocr(&mut self, ids: Vec<PageId>, cx: &mut Context<Self>) {
        if self.busy {
            self.error = Some("正在导出，请稍后再识别".into());
            cx.notify();
            return;
        }
        let model = self.ocr_model;
        let dpi = self.preset.target_dpi();
        let mut jobs = Vec::new();
        for index in 0..self.pages.len() {
            let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
                continue;
            };
            if !ids.contains(&page.id) {
                continue;
            }
            page.ocr_generation = page.ocr_generation.saturating_add(1);
            page.ocr_state = OcrState::Running;
            page.ocr_page = None;
            jobs.push((
                page.id,
                page.ocr_generation,
                page.original.clone(),
                page.options(dpi),
            ));
        }
        if jobs.is_empty() {
            return;
        }
        self.ocr = true;
        self.error = None;
        self.status = format!("正在识别 {} 页…", jobs.len()).into();
        let executor = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let results = executor
                .spawn(async move {
                    let mut out = Vec::new();
                    for (id, generation, original, options) in jobs {
                        let result = process_image(&original, &options)
                            .and_then(|page| PaddleOcr::recognize_shared(model, &page.image));
                        out.push((id, generation, result));
                    }
                    out
                })
                .await;
            this.update(cx, |app, cx| {
                let mut done = 0usize;
                let mut failed = 0usize;
                for (id, generation, result) in results {
                    let Some(index) = app.page_index(id) else {
                        continue;
                    };
                    let Some(PageItem::Image(page)) = app.pages.get_mut(index) else {
                        continue;
                    };
                    if page.ocr_generation != generation {
                        continue;
                    }
                    match result {
                        Ok(ocr_page) => {
                            if !page.scene_applied {
                                if let Some(guess) = classify_scene_text(&ocr_page.text()) {
                                    page.scene = guess.kind;
                                    page.scene_confidence = guess.confidence;
                                    page.scene_applied = false;
                                }
                            }
                            page.ocr_page = Some(Arc::new(ocr_page));
                            page.ocr_state = OcrState::Ready;
                            done += 1;
                        }
                        Err(error) => {
                            page.ocr_page = None;
                            page.ocr_state = OcrState::Failed(format!("{error:#}"));
                            failed += 1;
                        }
                    }
                }
                app.status = if failed == 0 {
                    format!("OCR 完成：{done} 页，可导出可搜索 PDF").into()
                } else {
                    format!("OCR 完成 {done} 页，失败 {failed} 页").into()
                };
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }
    pub fn clear_ocr_current(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        self.invalidate_ocr(index);
        self.status = "已清除当前页 OCR 缓存".into();
        cx.notify();
    }
    pub fn clear_ocr_selected(&mut self, cx: &mut Context<Self>) {
        if self.selection.is_empty() {
            self.error = Some("请先在左侧勾选要清除 OCR 的页面".into());
            cx.notify();
            return;
        }
        let ids = self.selection.clone();
        for index in 0..self.pages.len() {
            if ids.contains(&self.pages[index].id()) {
                self.invalidate_ocr(index);
            }
        }
        self.status = "已清除选中页 OCR 缓存".into();
        cx.notify();
    }
    pub(super) fn has_running_ocr(&self) -> bool {
        self.pages.iter().any(|page| match page {
            PageItem::Image(page) => page.ocr_state == OcrState::Running,
            PageItem::Pdf(_) => false,
        })
    }
}
