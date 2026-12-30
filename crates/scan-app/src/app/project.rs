//! Project save / load and bookmarks.

use super::*;

impl ScanApp {
    pub fn bookmark_selected_page(&mut self, cx: &mut Context<Self>) {
        let page = self.selected + 1;
        let Some(item) = self.selected_item() else {
            return;
        };
        let page_id = item.id().0;
        let title = self
            .selected_item()
            .map(|item| item.title())
            .unwrap_or_else(|| format!("第 {page} 页"));
        let title = title
            .rsplit_once('.')
            .map(|(stem, _)| stem)
            .unwrap_or(&title)
            .to_string();
        if self.bookmarks.iter().any(|b| b.page_id == Some(page_id)) {
            self.status = format!("第 {page} 页已有书签").into();
        } else {
            self.bookmarks.push(scan_core::project::Bookmark {
                title,
                page,
                page_id: Some(page_id),
            });
            self.status = format!("已在第 {page} 页添加书签").into();
        }
        cx.notify();
    }
    pub fn clear_bookmarks(&mut self, cx: &mut Context<Self>) {
        self.bookmarks.clear();
        self.status = "已清空书签".into();
        cx.notify();
    }
    pub fn project_from_state(&self) -> Project {
        let mut project = Project::new(
            self.project_path
                .as_ref()
                .and_then(|p| p.file_stem())
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "未命名书稿".into()),
        );
        project.preset = match self.preset {
            Preset::High => OutputPreset::High,
            Preset::Balanced => OutputPreset::Balanced,
            Preset::Small => OutputPreset::Small,
        };
        project.lossless = self.lossless;
        project.grayscale = self.grayscale;
        project.g4 = self.g4;
        project.ocr = self.ocr;
        project.ocr_model = self.ocr_model;
        project.pages = self
            .pages
            .iter()
            .map(|page| match page {
                PageItem::Image(p) => PageState::Image(ImagePageState {
                    path: p.path.clone(),
                    quad: p.quad,
                    quad_source: p.quad_source.to_stored(),
                    quad_confidence: p.quad_confidence,
                    deskew: p.deskew,
                    crop: p.crop,
                    enhance: p.enhance,
                    dewarp: p.dewarp,
                    gutter: p.gutter,
                    mesh_strength: p.mesh_strength,
                    neural_dewarp: p.neural_dewarp,
                    scene: p.scene,
                    scene_confidence: p.scene_confidence,
                    scene_applied: p.scene_applied,
                    page_size: p.page_size,
                    fit: p.fit,
                    padding: p.padding,
                    ocr_page: p.ocr_page.as_deref().cloned(),
                }),
                PageItem::Pdf(p) => PageState::Pdf(PdfPageState {
                    path: p.path.clone(),
                    page_number: p.page_number,
                    rotation: p.rotation,
                }),
            })
            .collect();
        project.bookmarks = self.export_bookmarks();
        project
    }
    /// Bookmarks with positions recomputed from stable page ids, sorted in
    /// current page order. Legacy position-only bookmarks keep their number
    /// as a fallback; bookmarks whose page no longer exists are dropped.
    pub(super) fn export_bookmarks(&self) -> Vec<scan_core::project::Bookmark> {
        let mut bookmarks: Vec<scan_core::project::Bookmark> = self
            .bookmarks
            .iter()
            .filter_map(|bookmark| {
                let mut bookmark = bookmark.clone();
                match bookmark.page_id {
                    Some(id) => {
                        let index = self.page_index(PageId(id))?;
                        bookmark.page = index + 1;
                    }
                    None => {
                        if bookmark.page == 0 || bookmark.page > self.pages.len() {
                            return None;
                        }
                    }
                }
                Some(bookmark)
            })
            .collect();
        bookmarks.sort_by_key(|bookmark| bookmark.page);
        bookmarks
    }
    pub fn load_project_state(&mut self, project: Project, path: PathBuf, cx: &mut Context<Self>) {
        self.preset = match project.preset {
            OutputPreset::High => Preset::High,
            OutputPreset::Balanced => Preset::Balanced,
            OutputPreset::Small => Preset::Small,
        };
        self.lossless = project.lossless;
        self.grayscale = project.grayscale;
        self.g4 = project.g4;
        self.ocr = project.ocr;
        self.ocr_model = project.ocr_model;
        self.pages.clear();
        self.selection.clear();
        self.selected = 0;
        self.local_detect = false;
        self.roi_start = None;
        self.roi_end = None;
        self.candidate_quad = None;
        let mut errors = Vec::new();
        for state in project.pages {
            match state {
                PageState::Image(p) => match load_rgba(&p.path) {
                    Ok(original) => {
                        let preview_src = Arc::new(resize_long_edge(&original, 1000));
                        let source_gpu = render_image(&preview_src);
                        let id = self.allocate_page_id();
                        let ocr_state = if p.ocr_page.is_some() {
                            OcrState::Ready
                        } else {
                            OcrState::Idle
                        };
                        let result_dpi = self.preset.target_dpi();
                        self.pages.push(PageItem::Image(Box::new(ImagePage {
                            id,
                            path: p.path,
                            original: Arc::new(original),
                            preview_src: preview_src.clone(),
                            source_gpu,
                            quad: p.quad,
                            quad_source: QuadSource::from_stored(p.quad_source),
                            quad_confidence: p.quad_confidence,
                            deskew: p.deskew,
                            detected_deg: 0.0,
                            crop: p.crop,
                            enhance: p.enhance,
                            dewarp: p.dewarp,
                            dewarped: false,
                            gutter: p.gutter,
                            mesh_strength: p.mesh_strength,
                            neural_dewarp: p.neural_dewarp,
                            neural_dewarp_pending: false,
                            neural_ms: 0,
                            neural_mesh_stats: None,
                            preview_generation: 0,
                            result_gpu: None,
                            result_size: (0, 0),
                            result_dpi,
                            estimate_bytes: 0,
                            sharpness: 0.0,
                            scene: p.scene,
                            scene_confidence: p.scene_confidence,
                            scene_applied: p.scene_applied,
                            page_size: p.page_size,
                            fit: p.fit,
                            padding: p.padding,
                            ocr_page: p.ocr_page.map(Arc::new),
                            ocr_state,
                            ocr_generation: 0,
                        })));
                    }
                    Err(error) => errors.push(format!("{}: {error}", p.path.display())),
                },
                PageState::Pdf(p) => {
                    match self.import_pdf_for_project(&p.path, p.page_number, p.rotation, cx) {
                        Ok(()) => {}
                        Err(error) => errors.push(format!("{}: {error}", p.path.display())),
                    }
                }
            }
        }
        self.bookmarks = project
            .bookmarks
            .iter()
            .filter_map(|bookmark| {
                let mut bookmark = bookmark.clone();
                if bookmark.page_id.is_none() {
                    let id = self.pages.get(bookmark.page.checked_sub(1)?)?.id();
                    bookmark.page_id = Some(id.0);
                }
                Some(bookmark)
            })
            .collect();
        self.project_path = Some(path);
        self.selected = 0;
        self.view = ViewMode::Corners;
        let indices: Vec<usize> = (0..self.pages.len()).collect();
        for index in indices {
            self.refresh_image(index, cx);
        }
        self.error = errors.first().cloned().map(SharedString::from);
        self.status = format!("已打开书稿，共 {} 页", self.pages.len()).into();
        cx.notify();
    }
    fn import_pdf_for_project(
        &mut self,
        path: &Path,
        page_number: usize,
        rotation: i32,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        let count = pdf_page_count(path)?;
        if page_number == 0 || page_number > count {
            anyhow::bail!("页码 {page_number} 超出范围（共 {count} 页）");
        }
        let infos = inspect_pdf(path).unwrap_or_default();
        let info = infos.get(page_number - 1);
        let base_rotation = info.map(|i| i.rotation).unwrap_or(0).rem_euclid(360) / 90 * 90;
        let preview = Arc::new(render_pdf_page(path, page_number, 900)?);
        let preview = Arc::new(rotate_preview(&preview, base_rotation));
        let id = self.allocate_page_id();
        self.pages.push(PageItem::Pdf(Box::new(PdfPage {
            id,
            path: path.to_path_buf(),
            page_number,
            base_rotation,
            rotation,
            preview_gpu: render_image(&preview),
            preview,
            width_pt: info.map(|i| i.width_pt).unwrap_or(595.0),
            height_pt: info.map(|i| i.height_pt).unwrap_or(842.0),
        })));
        let _ = cx;
        Ok(())
    }
    pub fn save_project(&mut self, cx: &mut Context<Self>) {
        let dir = self
            .project_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(|p| p.to_path_buf())
            .or_else(|| {
                self.pages.iter().find_map(|p| match p {
                    PageItem::Image(page) => page.path.parent().map(Path::to_path_buf),
                    PageItem::Pdf(page) => page.path.parent().map(Path::to_path_buf),
                })
            })
            .unwrap_or_default();
        let rx = cx.prompt_for_new_path(&dir, Some("book.scanproj.json"));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                this.update(cx, |app, cx| {
                    let project = app.project_from_state();
                    match project.save(&path) {
                        Ok(()) => {
                            app.project_path = Some(path.clone());
                            app.status = format!("已保存书稿 {}", path.display()).into();
                            app.error = None;
                        }
                        Err(error) => {
                            app.error = Some(format!("保存书稿失败: {error:#}").into());
                            app.status = "保存失败".into();
                        }
                    }
                    cx.notify();
                })
                .ok();
            }
        })
        .detach();
    }
    pub fn open_project(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("打开书稿 (.scanproj.json)".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                let Some(path) = paths.into_iter().next() else {
                    return;
                };
                let result = Project::load(&path).map(|project| (project, path));
                this.update(cx, move |app, cx| match result {
                    Ok((project, path)) => app.load_project_state(project, path, cx),
                    Err(error) => {
                        app.error = Some(format!("打开书稿失败: {error:#}").into());
                        app.status = "打开失败".into();
                        cx.notify();
                    }
                })
                .ok();
            }
        })
        .detach();
    }
}
