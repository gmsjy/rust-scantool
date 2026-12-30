//! File / folder / PDF import.

use super::*;

impl ScanApp {
    pub fn import_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        let mut errors = Vec::new();
        let before = self.pages.len();
        for path in paths {
            if path.is_dir() {
                let mut files = Vec::new();
                collect_scan_files(&path, &mut files);
                files.sort_by(|a, b| natural_cmp(a, b));
                for file in files {
                    if let Err(e) = self.import_one(&file, cx) {
                        errors.push(format!("{}: {e:#}", file.display()));
                    }
                }
            } else if is_scan_file(&path) {
                if let Err(e) = self.import_one(&path, cx) {
                    errors.push(format!("{}: {e:#}", path.display()));
                }
            }
        }
        if self.pages.len() > before {
            self.selected = before;
            self.view = ViewMode::Corners;
            self.status = format!(
                "已添加 {} 页，共 {} 页",
                self.pages.len() - before,
                self.pages.len()
            )
            .into();
        }
        self.error = errors.first().map(|e| SharedString::from(e.clone()));
        cx.notify();
    }
    fn import_one(&mut self, path: &Path, cx: &mut Context<Self>) -> Result<()> {
        if is_pdf(path) {
            self.import_pdf(path, cx)
        } else {
            self.import_image(path, cx)
        }
    }
    pub fn import_dropped_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        self.import_paths(paths, cx);
    }
    fn import_image(&mut self, path: &Path, cx: &mut Context<Self>) -> Result<()> {
        let original = Arc::new(load_rgba(path)?);
        let preview_src = Arc::new(resize_long_edge(&original, 1000));
        let detected_quad = detect_document_quad(&original)
            .map(|q| Quad::normalized(q.points, original.width(), original.height()));
        let quad_source = if detected_quad.is_some() {
            QuadSource::Classic
        } else {
            QuadSource::Manual
        };
        let detected_quad = detected_quad.unwrap_or_else(|| Quad::full(1.0, 1.0));
        let filename = path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_default();
        let guess = classify_scene(&filename, original.width(), original.height());
        let template = (guess.confidence >= 0.75).then(|| guess.kind.template());
        let defaults = SceneKind::Generic.template();
        let preview_gray = image::DynamicImage::ImageRgba8((*preview_src).clone()).to_luma8();
        let spread_candidate = guess.kind == SceneKind::Book
            || matches!(guess.kind, SceneKind::Generic | SceneKind::ExamPaper)
                && original.width() > original.height();
        let split = if spread_candidate {
            detect_spread_split(&preview_gray, detected_quad)
                .or_else(|| detect_spread_split(&preview_gray, Quad::full(1.0, 1.0)))
        } else {
            None
        };
        if let Some(split) = split {
            let mut split_guess = guess;
            if split_guess.kind != SceneKind::Book {
                split_guess.kind = SceneKind::Book;
                split_guess.confidence = split_guess
                    .confidence
                    .max(split.confidence.clamp(0.0, 0.86));
            }
            let template = (split_guess.confidence >= 0.75).then(|| split_guess.kind.template());
            self.insert_split_pages(
                path,
                &preview_src,
                &original,
                split,
                template,
                &split_guess,
                cx,
            );
            self.status = format!(
                "已自动识别跨页并拆分为左右两页，书脊位置 {:.0}%",
                split.gutter * 100.0
            )
            .into();
            return Ok(());
        }
        let id = self.allocate_page_id();
        let page = ImagePage {
            id,
            path: path.to_path_buf(),
            source_gpu: render_image(&preview_src),
            original,
            preview_src,
            quad: detected_quad,
            quad_source,
            quad_confidence: None,
            deskew: DeskewMode::Auto,
            detected_deg: 0.0,
            crop: template.map_or(defaults.crop, |template| template.crop),
            enhance: template.map_or(defaults.enhance, |template| template.enhance),
            dewarp: template.map_or(defaults.dewarp, |template| template.dewarp),
            dewarped: false,
            gutter: None,
            mesh_strength: 0.85,
            neural_dewarp: false,
            neural_dewarp_pending: false,
            neural_ms: 0,
            neural_mesh_stats: None,
            preview_generation: 0,
            result_gpu: None,
            result_size: (0, 0),
            result_dpi: self.preset.target_dpi(),
            estimate_bytes: 0,
            sharpness: 0.0,
            scene: guess.kind,
            scene_confidence: guess.confidence,
            scene_applied: template.is_some(),
            page_size: template.map_or(defaults.page_size, |template| template.page_size),
            fit: template.map_or(defaults.fit, |template| template.fit),
            padding: Padding::default(),
            ocr_page: None,
            ocr_state: OcrState::Idle,
            ocr_generation: 0,
        };
        self.pages.push(PageItem::Image(Box::new(page)));
        self.refresh_image(self.pages.len() - 1, cx);
        self.maybe_neural_detect(self.pages.len() - 1, cx);
        cx.notify();
        Ok(())
    }
    fn insert_split_pages(
        &mut self,
        path: &Path,
        preview_src: &Arc<image::RgbaImage>,
        original: &Arc<image::RgbaImage>,
        split: scan_core::spread::SpreadSplit,
        template: Option<scan_core::scene::SceneTemplate>,
        guess: &scan_core::scene::SceneGuess,
        cx: &mut Context<Self>,
    ) {
        let defaults = SceneKind::Generic.template();
        for (quad, gutter) in [(split.left, Some(split.gutter)), (split.right, None)] {
            let id = self.allocate_page_id();
            let page = ImagePage {
                id,
                path: path.to_path_buf(),
                source_gpu: render_image(preview_src),
                original: original.clone(),
                preview_src: preview_src.clone(),
                quad,
                quad_source: QuadSource::Classic,
                quad_confidence: None,
                deskew: DeskewMode::Auto,
                detected_deg: 0.0,
                crop: template.map_or(defaults.crop, |template| template.crop),
                enhance: template.map_or(defaults.enhance, |template| template.enhance),
                dewarp: template.map_or(defaults.dewarp, |template| template.dewarp),
                dewarped: false,
                gutter,
                mesh_strength: 0.85,
                neural_dewarp: false,
                neural_dewarp_pending: false,
                neural_ms: 0,
                neural_mesh_stats: None,
                preview_generation: 0,
                result_gpu: None,
                result_size: (0, 0),
                result_dpi: self.preset.target_dpi(),
                estimate_bytes: 0,
                sharpness: 0.0,
                scene: guess.kind,
                scene_confidence: guess.confidence,
                scene_applied: template.is_some(),
                page_size: template.map_or(defaults.page_size, |template| template.page_size),
                fit: template.map_or(defaults.fit, |template| template.fit),
                padding: Padding::default(),
                ocr_page: None,
                ocr_state: OcrState::Idle,
                ocr_generation: 0,
            };
            self.pages.push(PageItem::Image(Box::new(page)));
            self.refresh_image(self.pages.len() - 1, cx);
        }
        cx.notify();
    }
    fn import_pdf(&mut self, path: &Path, cx: &mut Context<Self>) -> Result<()> {
        let count = pdf_page_count(path)?;
        let infos = inspect_pdf(path).unwrap_or_default();
        for n in 1..=count {
            let preview = Arc::new(render_pdf_page(path, n, 900)?);
            let info = infos.get(n - 1);
            let base_rotation = info.map(|i| i.rotation).unwrap_or(0).rem_euclid(360) / 90 * 90;
            let preview = Arc::new(rotate_preview(&preview, base_rotation));
            let id = self.allocate_page_id();
            if is_scanned_pdf_page(path, n) {
                let original = Arc::new((*preview).clone());
                let quad = detect_document_quad(&original)
                    .map(|q| Quad::normalized(q.points, original.width(), original.height()));
                let quad_source = if quad.is_some() {
                    QuadSource::Classic
                } else {
                    QuadSource::Manual
                };
                let quad = quad.unwrap_or_else(|| Quad::full(1.0, 1.0));
                let filename = path
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_default();
                let guess = classify_scene(&filename, original.width(), original.height());
                let template = (guess.confidence >= 0.75).then(|| guess.kind.template());
                let defaults = SceneKind::Generic.template();
                self.pages.push(PageItem::Image(Box::new(ImagePage {
                    id,
                    path: path.to_path_buf(),
                    source_gpu: render_image(&preview),
                    original,
                    preview_src: preview,
                    quad,
                    quad_source,
                    quad_confidence: None,
                    deskew: DeskewMode::Auto,
                    detected_deg: base_rotation as f32,
                    crop: template.map_or(defaults.crop, |template| template.crop),
                    enhance: template.map_or(defaults.enhance, |template| template.enhance),
                    dewarp: template.map_or(defaults.dewarp, |template| template.dewarp),
                    dewarped: false,
                    gutter: None,
                    mesh_strength: 0.85,
                    neural_dewarp: false,
                    neural_dewarp_pending: false,
                    neural_ms: 0,
                    neural_mesh_stats: None,
                    preview_generation: 0,
                    result_gpu: None,
                    result_size: (0, 0),
                    result_dpi: self.preset.target_dpi(),
                    estimate_bytes: 0,
                    sharpness: 0.0,
                    scene: guess.kind,
                    scene_confidence: guess.confidence,
                    scene_applied: template.is_some(),
                    page_size: template.map_or(defaults.page_size, |template| template.page_size),
                    fit: template.map_or(defaults.fit, |template| template.fit),
                    padding: Padding::default(),
                    ocr_page: None,
                    ocr_state: OcrState::Idle,
                    ocr_generation: 0,
                })));
                self.refresh_image(self.pages.len() - 1, cx);
                continue;
            }
            self.pages.push(PageItem::Pdf(Box::new(PdfPage {
                id,
                path: path.to_path_buf(),
                page_number: n,
                base_rotation,
                rotation: 0,
                preview_gpu: render_image(&preview),
                preview,
                width_pt: info.map(|i| i.width_pt).unwrap_or(595.0),
                height_pt: info.map(|i| i.height_pt).unwrap_or(842.0),
            })));
        }
        if count > 0 {
            self.view = ViewMode::Result;
        }
        self.status = format!(
            "已导入 {} 页 PDF；扫描页已转为可校正图像页",
            self.pages.len()
        )
        .into();
        cx.notify();
        Ok(())
    }
    pub fn pick_files(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: true,
            multiple: true,
            prompt: Some("选择扫描图片 / PDF / 文件夹".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                this.update(cx, |app, cx| app.import_paths(paths, cx)).ok();
            }
        })
        .detach();
    }
    pub fn pick_folder(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("选择扫描文件夹（递归导入）".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                let Some(folder) = paths.into_iter().next() else {
                    return;
                };
                let mut files = Vec::new();
                collect_scan_files(&folder, &mut files);
                files.sort_by(|a, b| natural_cmp(a, b));
                this.update(cx, |app, cx| app.import_paths(files, cx)).ok();
            }
        })
        .detach();
    }
}
