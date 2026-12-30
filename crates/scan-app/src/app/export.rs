//! PDF export plan, progress, cancel, and PDF optimization.

use super::*;

impl ScanApp {
    pub fn pick_export(&mut self, cx: &mut Context<Self>) {
        if self.pages.is_empty() {
            self.error = Some("没有可导出的页面".into());
            cx.notify();
            return;
        }
        let dir = self
            .pages
            .iter()
            .find_map(|p| match p {
                PageItem::Image(p) => p.path.parent().map(|p| p.to_path_buf()),
                PageItem::Pdf(p) => p.path.parent().map(|p| p.to_path_buf()),
            })
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));
        let rx = cx.prompt_for_new_path(&dir, Some("scan.pdf"));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                this.update(cx, |app, cx| app.export_to(path, cx)).ok();
            }
        })
        .detach();
    }
    fn export_plan(&self) -> Vec<ExportPage> {
        let quality = self.preset.jpeg_quality();
        let encoding = if self.g4 {
            RasterEncoding::G4
        } else if self.lossless {
            RasterEncoding::Flate
        } else {
            RasterEncoding::Jpeg(quality)
        };
        self.pages
            .iter()
            .map(|p| match p {
                PageItem::Image(p) => ExportPage::Image {
                    image: p.original.clone(),
                    options: p.options(self.preset.target_dpi()),
                    encoding,
                    grayscale: self.grayscale,
                    ocr: self.ocr.then_some(self.ocr_model),
                    ocr_page: if self.ocr { p.ocr_page.clone() } else { None },
                },
                PageItem::Pdf(p) => ExportPage::Pdf {
                    path: p.path.clone(),
                    page_number: p.page_number,
                    rotation: p.rotation,
                },
            })
            .collect()
    }
    pub fn export_to(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        if self.has_running_ocr() {
            self.error = Some("OCR 正在识别，请完成后再导出，避免重复加载模型".into());
            cx.notify();
            return;
        }
        let plan = self.export_plan();
        if plan.is_empty() {
            self.error = Some("没有可导出的页面".into());
            cx.notify();
            return;
        }
        let clashes = self.pages.iter().any(|p| match p {
            PageItem::Image(p) => same_path(&p.path, &path),
            PageItem::Pdf(p) => same_path(&p.path, &path),
        });
        if clashes {
            self.error = Some("导出路径与某个源文件相同，请另存为新文件名".into());
            cx.notify();
            return;
        }
        self.busy = true;
        self.error = None;
        self.export_generation = self.export_generation.saturating_add(1);
        let generation = self.export_generation;
        let total = plan.len();
        let progress = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.export_progress = Some(progress.clone());
        self.export_cancel = Some(cancel.clone());
        self.export_total = total;
        let build_progress = progress.clone();
        let build_cancel = cancel.clone();
        self.status = format!("正在导出 PDF… 0/{total} 页").into();
        let executor = cx.background_executor().clone();
        let out = path.clone();
        let app_title = self
            .project_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "扫描书稿".into());
        let app_bookmarks: Vec<PdfBookmark> = self
            .export_bookmarks()
            .iter()
            .map(|b| PdfBookmark {
                title: b.title.clone(),
                page: b.page,
            })
            .collect();
        cx.spawn(async move |this, cx| {
            let build = executor.spawn(async move {
                let title = app_title.clone();
                let bookmarks = app_bookmarks.clone();
                build_pdf_with_progress(
                    plan,
                    out,
                    Some(&title),
                    &bookmarks,
                    Some(build_progress.as_ref()),
                    Some(build_cancel.as_ref()),
                )
            });
            let mut build = std::pin::pin!(build);
            let result = loop {
                let tick = cx
                    .background_executor()
                    .timer(std::time::Duration::from_millis(200));
                let build_future = &mut build;
                let tick_future = std::pin::pin!(tick);
                let outcome =
                    futures_lite::future::or(async move { Some(build_future.await) }, async move {
                        tick_future.await;
                        None
                    })
                    .await;
                if let Some(result) = outcome {
                    break result;
                }
                this.update(cx, |app, cx| {
                    if app.export_generation != generation {
                        return;
                    }
                    let done = progress.load(std::sync::atomic::Ordering::Relaxed);
                    app.status = if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        format!("正在取消导出… {done}/{total} 页").into()
                    } else {
                        format!("正在导出 PDF… {done}/{total} 页").into()
                    };
                    cx.notify();
                })
                .ok();
            };
            this.update(cx, |app, cx| {
                if app.export_generation != generation {
                    return;
                }
                app.busy = false;
                app.export_progress = None;
                app.export_cancel = None;
                app.export_total = 0;
                match result {
                    Ok(()) => {
                        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                        app.status =
                            format!("已导出 {}（{:.1} MB）", path.display(), size as f64 / 1e6)
                                .into();
                    }
                    Err(e) => {
                        if e.downcast_ref::<ExportCancelled>().is_some() {
                            app.status = "已取消导出，未写入文件".into();
                        } else {
                            app.error = Some(format!("导出失败: {e:#}").into());
                            app.status = "导出失败".into();
                        }
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }
    /// Ask the running export to stop after the current page (review M3).
    pub fn cancel_export(&mut self, cx: &mut Context<Self>) {
        if let Some(cancel) = &self.export_cancel {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            self.status = "正在取消导出…".into();
            cx.notify();
        }
    }
    pub fn optimize_current_pdf(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let Some(page) = self.selected_pdf() else {
            self.error = Some("请先选择一个 PDF 页面".into());
            cx.notify();
            return;
        };
        let input = page.path.clone();
        let dir = input.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let suggested = input
            .file_stem()
            .map(|s| format!("{}_optimized.pdf", s.to_string_lossy()))
            .unwrap_or_else(|| "optimized.pdf".into());
        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));
        let target_dpi = self.preset.target_dpi();
        let quality = self.preset.jpeg_quality();
        self.busy = true;
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(output))) = rx.await else {
                this.update(cx, |app, cx| {
                    app.busy = false;
                    cx.notify();
                })
                .ok();
                return;
            };
            let executor = cx.background_executor().clone();
            let input2 = input.clone();
            let output2 = output.clone();
            let result = executor
                .spawn(async move { optimize_pdf(input2, output2, target_dpi, quality) })
                .await;
            this.update(cx, |app, cx| {
                app.busy = false;
                match result {
                    Ok(report) => {
                        app.status = format!(
                            "优化完成：{:.1} MB → {:.1} MB，重编码 {} 张，跳过 {} 张",
                            report.before_bytes as f64 / 1e6,
                            report.after_bytes as f64 / 1e6,
                            report.images_reencoded,
                            report.images_skipped
                        )
                        .into();
                    }
                    Err(e) => {
                        app.error = Some(format!("优化失败: {e:#}").into());
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }
}
