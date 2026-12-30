//! Page list operations: selection, order, split, layout, bulk apply.

use super::*;

impl ScanApp {
    pub fn select_page(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.pages.len() {
            return;
        }
        self.candidate_quad = None;
        self.selected = index;
        self.view = match &self.pages[index] {
            PageItem::Image(_) => ViewMode::Corners,
            PageItem::Pdf(_) => ViewMode::Result,
        };
        cx.notify();
    }
    pub fn move_page(&mut self, index: usize, delta: isize, cx: &mut Context<Self>) {
        let target = index as isize + delta;
        if target < 0 || target as usize >= self.pages.len() {
            return;
        }
        self.pages.swap(index, target as usize);
        self.selected = target as usize;
        cx.notify();
    }
    pub fn delete_page(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.pages.len() {
            return;
        }
        let id = self.pages[index].id();
        self.selection.remove(&id);
        self.bookmarks.retain(|b| b.page_id != Some(id.0));
        self.candidate_quad = None;
        self.pages.remove(index);
        self.selected = self.selected.min(self.pages.len().saturating_sub(1));
        cx.notify();
    }
    pub fn split_selected_spread(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        let split = {
            let Some(PageItem::Image(page)) = self.pages.get(index) else {
                self.error = Some("请先选择一张图片".into());
                cx.notify();
                return;
            };
            let preview = image::DynamicImage::ImageRgba8((*page.preview_src).clone()).to_luma8();
            detect_spread_split(&preview, page.quad)
                .or_else(|| detect_spread_split(&preview, Quad::full(1.0, 1.0)))
        };
        let Some(split) = split else {
            self.error = Some("未检测到双页书脊；请用四点手动校正左页或右页".into());
            self.status = "未检测到跨页".into();
            cx.notify();
            return;
        };
        let PageItem::Image(page) = &self.pages[index] else {
            return;
        };
        let mut left = (**page).clone();
        left.quad = split.left;
        left.quad_source = QuadSource::Classic;
        left.quad_confidence = None;
        left.gutter = Some(split.gutter);
        left.source_gpu = render_image(&left.preview_src);
        left.ocr_page = None;
        left.ocr_state = OcrState::Idle;
        left.ocr_generation = left.ocr_generation.saturating_add(1);
        let mut right = (**page).clone();
        right.quad = split.right;
        right.quad_source = QuadSource::Classic;
        right.quad_confidence = None;
        right.gutter = None;
        right.source_gpu = render_image(&right.preview_src);
        right.ocr_page = None;
        right.ocr_state = OcrState::Idle;
        right.ocr_generation = right.ocr_generation.saturating_add(1);
        let old_id = page.id;
        left.id = self.allocate_page_id();
        right.id = self.allocate_page_id();
        for bookmark in &mut self.bookmarks {
            if bookmark.page_id == Some(old_id.0) {
                bookmark.page_id = Some(left.id.0);
            }
        }
        self.selection.remove(&old_id);
        self.pages.remove(index);
        self.pages.insert(index, PageItem::Image(Box::new(left)));
        self.pages
            .insert(index + 1, PageItem::Image(Box::new(right)));
        self.selected = index;
        self.refresh_image(index, cx);
        self.refresh_image(index + 1, cx);
        self.error = None;
        self.status = format!("已拆分为左右两页，书脊位置 {:.0}%", split.gutter * 100.0).into();
        cx.notify();
    }
    pub fn apply_settings_to_all_images(&mut self, cx: &mut Context<Self>) {
        let template = {
            let Some(PageItem::Image(page)) = self.pages.get(self.selected) else {
                self.error = Some("请先选择一张图片作为模板".into());
                cx.notify();
                return;
            };
            (
                page.deskew,
                page.crop,
                page.enhance,
                page.dewarp,
                page.page_size,
                page.fit,
                page.padding,
                page.scene,
                page.scene_applied,
                page.gutter,
                page.mesh_strength,
                page.neural_dewarp,
            )
        };
        for page in &mut self.pages {
            if let PageItem::Image(image) = page {
                image.deskew = template.0;
                image.crop = template.1;
                image.enhance = template.2;
                image.dewarp = template.3;
                image.page_size = template.4;
                image.fit = template.5;
                image.padding = template.6;
                image.scene = template.7;
                image.scene_applied = template.8;
                image.gutter = template.9;
                image.mesh_strength = template.10;
                image.neural_dewarp = template.11;
            }
        }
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
        self.status = "已将当前场景/页面/裁剪/增强设置应用到所有图片".into();
        cx.notify();
    }
    pub fn apply_settings_to_selected_images(&mut self, cx: &mut Context<Self>) {
        let Some(PageItem::Image(template_page)) = self.pages.get(self.selected) else {
            self.error = Some("请先选择一张图片作为模板".into());
            cx.notify();
            return;
        };
        if self.selection.is_empty() {
            self.error = Some("请先在左侧勾选目标页面".into());
            cx.notify();
            return;
        }
        let template = (
            template_page.deskew,
            template_page.crop,
            template_page.enhance,
            template_page.dewarp,
            template_page.page_size,
            template_page.fit,
            template_page.padding,
            template_page.scene,
            template_page.scene_applied,
            template_page.gutter,
            template_page.mesh_strength,
            template_page.neural_dewarp,
        );
        let ids = self.selection.clone();
        let mut indices = Vec::new();
        for (index, page) in self.pages.iter_mut().enumerate() {
            if !ids.contains(&page.id()) {
                continue;
            }
            if let PageItem::Image(image) = page {
                image.deskew = template.0;
                image.crop = template.1;
                image.enhance = template.2;
                image.dewarp = template.3;
                image.page_size = template.4;
                image.fit = template.5;
                image.padding = template.6;
                image.scene = template.7;
                image.scene_applied = template.8;
                image.gutter = template.9;
                image.mesh_strength = template.10;
                image.neural_dewarp = template.11;
                indices.push(index);
            }
        }
        for index in &indices {
            self.invalidate_ocr(*index);
        }
        for index in &indices {
            self.refresh_image(*index, cx);
        }
        self.status = format!("已将当前设置应用到选中的 {} 张图片", indices.len()).into();
        cx.notify();
    }
    pub fn set_page_size(&mut self, page_size: PageSize, cx: &mut Context<Self>) {
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.page_size = page_size;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        self.status = format!("页面尺寸：{}", page_size.label()).into();
        cx.notify();
    }
    pub fn set_fit(&mut self, fit: FitMode, cx: &mut Context<Self>) {
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.fit = fit;
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        self.status = match fit {
            FitMode::Contain => "完整显示：不足的页面区域补白，不裁切内容".into(),
            FitMode::Cover => "填满页面：超出比例的内容会被裁切".into(),
        };
        cx.notify();
    }
    pub fn nudge_page_mm(&mut self, delta_w: f32, delta_h: f32, cx: &mut Context<Self>) {
        let index = self.selected;
        let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
            return;
        };
        let (width_mm, height_mm) = page.page_size.dimensions_mm().unwrap_or_else(|| {
            let dpi = page.result_dpi.max(1.0);
            (
                page.result_size.0 as f32 / dpi * 25.4,
                page.result_size.1 as f32 / dpi * 25.4,
            )
        });
        page.page_size = PageSize::Custom {
            width_mm: (width_mm + delta_w).clamp(20.0, 1000.0),
            height_mm: (height_mm + delta_h).clamp(20.0, 1000.0),
        };
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        self.status = "已调整自定义页面尺寸".into();
        cx.notify();
    }
    pub fn nudge_padding(&mut self, side: usize, delta_mm: f32, cx: &mut Context<Self>) {
        let index = self.selected;
        let Some(PageItem::Image(page)) = self.pages.get_mut(index) else {
            return;
        };
        let field = match side {
            0 => &mut page.padding.left_mm,
            1 => &mut page.padding.right_mm,
            2 => &mut page.padding.top_mm,
            _ => &mut page.padding.bottom_mm,
        };
        *field = (*field + delta_mm).clamp(0.0, 100.0);
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        cx.notify();
    }
    pub fn reset_padding(&mut self, cx: &mut Context<Self>) {
        let index = self.selected;
        if let Some(PageItem::Image(page)) = self.pages.get_mut(index) {
            page.padding = Padding::default();
        }
        self.invalidate_ocr(index);
        self.refresh_image(index, cx);
        self.status = "已清除手动补边".into();
        cx.notify();
    }
    pub fn toggle_selection(&mut self, id: PageId, cx: &mut Context<Self>) {
        if !self.selection.remove(&id) {
            self.selection.insert(id);
        }
        cx.notify();
    }
    pub fn clear_selection(&mut self, cx: &mut Context<Self>) {
        self.selection.clear();
        cx.notify();
    }
    pub fn select_all_images(&mut self, cx: &mut Context<Self>) {
        self.selection = self
            .pages
            .iter()
            .filter_map(|page| match page {
                PageItem::Image(page) => Some(page.id),
                PageItem::Pdf(_) => None,
            })
            .collect();
        cx.notify();
    }
    pub fn delete_selected_pages(&mut self, cx: &mut Context<Self>) {
        if self.selection.is_empty() {
            self.error = Some("请先勾选要删除的页面".into());
            cx.notify();
            return;
        }
        let ids = self.selection.clone();
        self.pages.retain(|page| !ids.contains(&page.id()));
        self.selection.clear();
        self.selected = self.selected.min(self.pages.len().saturating_sub(1));
        self.status = format!("已删除 {} 页，剩余 {} 页", ids.len(), self.pages.len()).into();
        cx.notify();
    }
}
