//! Right per-page settings panel.

use super::*;

impl ScanApp {
    pub(super) fn right_panel(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let image = self.selected_image().cloned();
        let pdf = self.selected_pdf().cloned();

        let mut panel = div()
            .id("right-panel")
            .w(px(320.0))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap_4()
            .p_4()
            .bg(rgb(PANEL))
            .border_l_1()
            .border_color(rgb(BORDER))
            .overflow_y_scroll()
            .child(section("输出"));

        panel = panel
            .child(div().flex().gap_2().children(
                [Preset::High, Preset::Balanced, Preset::Small].map(|p| {
                    btn(
                        match p {
                            Preset::High => "preset-high",
                            Preset::Balanced => "preset-balanced",
                            Preset::Small => "preset-small",
                        },
                        p.label(),
                        self.preset == p,
                        cx,
                        move |this, cx| this.set_preset(p, cx),
                    )
                    .into_any_element()
                }),
            ))
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(toggle(
                        "toggle-lossless",
                        "无损图像流",
                        self.lossless,
                        cx,
                        |this, cx| this.toggle_lossless(cx),
                    ))
                    .child(toggle(
                        "toggle-gray",
                        "转灰度",
                        self.grayscale,
                        cx,
                        |this, cx| this.toggle_grayscale(cx),
                    ))
                    .child(toggle("toggle-g4", "黑白 G4", self.g4, cx, |this, cx| {
                        this.toggle_g4(cx)
                    })),
            )
            .child(toggle(
                "toggle-ocr",
                "OCR 可搜索 PDF",
                self.ocr,
                cx,
                |this, cx| this.toggle_ocr(cx),
            ))
            .child(
                div().flex().gap_2().children(
                    [
                        (OcrModel::V6Tiny, "OCR 快速"),
                        (OcrModel::V6Small, "OCR 均衡"),
                        (OcrModel::V6Medium, "OCR 高精度"),
                    ]
                    .map(|(model, label)| {
                        btn(
                            match model {
                                OcrModel::V6Tiny => "ocr-tiny",
                                OcrModel::V6Small => "ocr-small",
                                OcrModel::V6Medium => "ocr-medium",
                            },
                            label,
                            self.ocr_model == model,
                            cx,
                            move |this, cx| this.set_ocr_model(model, cx),
                        )
                        .into_any_element()
                    }),
                ),
            )
            .child(div().text_xs().text_color(rgb(MUTED)).child(format!(
                "JPEG q{} · 目标 {} dpi · 透视单次采样，仅编码一次",
                self.preset.jpeg_quality(),
                self.preset.target_dpi() as i32
            )))
            .child(div().h(px(1.0)).bg(rgb(BORDER)));

        if let Some(page) = image {
            let (page_w_mm, page_h_mm) = page.page_size.dimensions_mm().unwrap_or_else(|| {
                let dpi = page.result_dpi.max(1.0);
                (
                    page.result_size.0 as f32 / dpi * 25.4,
                    page.result_size.1 as f32 / dpi * 25.4,
                )
            });
            panel = panel
                .child(section("场景模板"))
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(scene_btn("scene-id", SceneKind::IdCard, &page, cx))
                        .child(scene_btn("scene-passport", SceneKind::Passport, &page, cx))
                        .child(scene_btn("scene-contract", SceneKind::Contract, &page, cx)),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(scene_btn("scene-book", SceneKind::Book, &page, cx))
                        .child(scene_btn("scene-exam", SceneKind::ExamPaper, &page, cx))
                        .child(scene_btn("scene-invoice", SceneKind::Invoice, &page, cx))
                        .child(scene_btn("scene-generic", SceneKind::Generic, &page, cx)),
                )
                .when(
                    page.scene != SceneKind::Generic && !page.scene_applied,
                    |el| {
                        el.child(div().text_xs().text_color(rgb(ACCENT)).child(format!(
                            "检测到{}（{:.0}%），未自动套用；点击对应模板确认。",
                            page.scene.label(),
                            page.scene_confidence * 100.0
                        )))
                    },
                )
                .child(btn(
                    "reclassify",
                    "按文件名 / OCR 重新分类",
                    false,
                    cx,
                    |this, cx| this.reclassify_selected(cx),
                ))
                .child(section("页面尺寸"))
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(page_size_btn(
                            "size-auto",
                            PageSize::Auto,
                            page.page_size,
                            cx,
                        ))
                        .child(page_size_btn("size-a4", PageSize::A4, page.page_size, cx))
                        .child(page_size_btn(
                            "size-a4l",
                            PageSize::A4Landscape,
                            page.page_size,
                            cx,
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(page_size_btn("size-a5", PageSize::A5, page.page_size, cx))
                        .child(page_size_btn(
                            "size-letter",
                            PageSize::Letter,
                            page.page_size,
                            cx,
                        ))
                        .child(page_size_btn(
                            "size-id",
                            PageSize::IdCard,
                            page.page_size,
                            cx,
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(page_size_btn(
                            "size-passport",
                            PageSize::Passport,
                            page.page_size,
                            cx,
                        ))
                        .child(btn(
                            "fit-contain",
                            "完整显示",
                            page.fit == FitMode::Contain,
                            cx,
                            |this, cx| this.set_fit(FitMode::Contain, cx),
                        ))
                        .child(btn(
                            "fit-cover",
                            "填满裁切",
                            page.fit == FitMode::Cover,
                            cx,
                            |this, cx| this.set_fit(FitMode::Cover, cx),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .justify_between()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(format!("{page_w_mm:.0} × {page_h_mm:.0} mm"))
                        .child("自定义尺寸 ±10mm"),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn("page-w-minus", "宽 -10", false, cx, |this, cx| {
                            this.nudge_page_mm(-10.0, 0.0, cx)
                        }))
                        .child(btn("page-w-plus", "宽 +10", false, cx, |this, cx| {
                            this.nudge_page_mm(10.0, 0.0, cx)
                        })),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn("page-h-minus", "高 -10", false, cx, |this, cx| {
                            this.nudge_page_mm(0.0, -10.0, cx)
                        }))
                        .child(btn("page-h-plus", "高 +10", false, cx, |this, cx| {
                            this.nudge_page_mm(0.0, 10.0, cx)
                        })),
                )
                .child(div().text_xs().text_color(rgb(MUTED)).child(
                    "页面尺寸决定物理纸张；目标 DPI 决定像素。填满模式会裁掉超出页面的内容。",
                ))
                .child(section("手动补边（白纸填充）"))
                .child(padding_row("pad-left", "左", 0, page.padding.left_mm, cx))
                .child(padding_row("pad-right", "右", 1, page.padding.right_mm, cx))
                .child(padding_row("pad-top", "上", 2, page.padding.top_mm, cx))
                .child(padding_row(
                    "pad-bottom",
                    "下",
                    3,
                    page.padding.bottom_mm,
                    cx,
                ))
                .child(btn("pad-reset", "清除补边", false, cx, |this, cx| {
                    this.reset_padding(cx)
                }))
                .child(section("几何与裁剪"))
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn(
                            "auto-detect",
                            "自动检测边缘",
                            true,
                            cx,
                            |this, cx| this.auto_detect(cx),
                        ))
                        .child(btn("reset-quad", "重置四点", false, cx, |this, cx| {
                            this.reset_quad(cx)
                        }))
                        .child(btn(
                            "local-detect",
                            "局部重识别",
                            self.local_detect,
                            cx,
                            |this, cx| this.toggle_local_detect(cx),
                        )),
                )
                .when(self.candidate_quad.is_some(), |el| {
                    el.child(
                        div()
                            .flex()
                            .gap_2()
                            .child(btn(
                                "adopt-candidate",
                                "采用候选四点",
                                true,
                                cx,
                                |this, cx| this.adopt_candidate(cx),
                            ))
                            .child(btn(
                                "discard-candidate",
                                "放弃候选",
                                false,
                                cx,
                                |this, cx| this.discard_candidate(cx),
                            )),
                    )
                })
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(format!(
                            "四角来源：{}{}",
                            page.quad_source.label(),
                            page.quad_confidence
                                .map(|confidence| format!("（置信度 {:.0}%）", confidence * 100.0))
                                .unwrap_or_default()
                        ))
                        .child(btn(
                            "neural-redetect",
                            "神经重检",
                            false,
                            cx,
                            |this, cx| this.neural_redetect_selected(cx),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn("rot-cw", "顺时针 90°", false, cx, |this, cx| {
                            this.rotate_image(true, cx)
                        }))
                        .child(btn("rot-ccw", "逆时针 90°", false, cx, |this, cx| {
                            this.rotate_image(false, cx)
                        })),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(div().text_sm().text_color(rgb(MUTED)).child("倾斜校正"))
                        .child(
                            div()
                                .text_sm()
                                .text_color(rgb(ACCENT))
                                .child(format!("{:+.1}°", page.displayed_angle())),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn(
                            "deskew-auto",
                            "自动",
                            matches!(page.deskew, DeskewMode::Auto),
                            cx,
                            |this, cx| this.set_deskew(DeskewMode::Auto, cx),
                        ))
                        .child(btn(
                            "deskew-off",
                            "关闭",
                            matches!(page.deskew, DeskewMode::Off),
                            cx,
                            |this, cx| this.set_deskew(DeskewMode::Off, cx),
                        ))
                        .child(btn("deskew-minus", "-1°", false, cx, |this, cx| {
                            this.nudge_deskew(-10, cx)
                        }))
                        .child(btn("deskew-plus", "+1°", false, cx, |this, cx| {
                            this.nudge_deskew(10, cx)
                        })),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn(
                            "deskew-minus-small",
                            "-0.1°",
                            false,
                            cx,
                            |this, cx| this.nudge_deskew(-1, cx),
                        ))
                        .child(btn("deskew-plus-small", "+0.1°", false, cx, |this, cx| {
                            this.nudge_deskew(1, cx)
                        })),
                )
                .child(toggle(
                    "toggle-dewarp",
                    "曲面书页展平",
                    page.dewarp,
                    cx,
                    |this, cx| this.toggle_dewarp(cx),
                ))
                .child(toggle(
                    "toggle-neural-dewarp",
                    "神经展平（UVDoc）",
                    page.neural_dewarp,
                    cx,
                    |this, cx| this.toggle_neural_dewarp(cx),
                ))
                .child(strength_row(
                    "dewarp-minus",
                    "dewarp-plus",
                    "曲面强度",
                    page.mesh_strength,
                    EnhanceKind::Mesh,
                    cx,
                ))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child("按文本行估计弯曲，书脊/折痕造成的上下错位会被拉直。"),
                )
                .child(div().text_xs().text_color(rgb(MUTED)).child(
                    if page.neural_dewarp_pending {
                        "神经展平模型加载中…"
                    } else if scan_core::neural::uvdoc::available() {
                        "神经展平：文本行方法失效时用 UVDoc 小模型估计弯曲网格，失败自动回退。"
                    } else {
                        "神经展平需要模型文件 models/uvdoc/uvdoc-mit.onnx（约 30 MB）。"
                    },
                ))
                .when_some(page.neural_mesh_stats, |el, stats| {
                    el.child(div().text_xs().text_color(rgb(MUTED)).child(format!(
                        "UVDoc：内部均值 {:.3} / p95 {:.3} / 峰值 {:.3} · {} ms · {}",
                        stats.inner_mean,
                        stats.inner_p95,
                        stats.max_deviation,
                        stats.inference_ms,
                        if stats.applied {
                            "已应用"
                        } else {
                            "护栏拦截"
                        }
                    )))
                })
                .child(section("背景裁剪"))
                .child(btn(
                    "apply-to-all",
                    "应用当前设置到全部图片",
                    false,
                    cx,
                    |this, cx| this.apply_settings_to_all_images(cx),
                ))
                .child(btn(
                    "apply-to-selected",
                    "应用当前设置到选中页",
                    false,
                    cx,
                    |this, cx| this.apply_settings_to_selected_images(cx),
                ))
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn(
                            "crop-auto",
                            "自动裁白边",
                            matches!(page.crop, CropMode::Auto),
                            cx,
                            |this, cx| this.set_crop(CropMode::Auto, cx),
                        ))
                        .child(btn(
                            "crop-off",
                            "不裁剪",
                            matches!(page.crop, CropMode::Off),
                            cx,
                            |this, cx| this.set_crop(CropMode::Off, cx),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn("margin-minus", "边距 -1mm", false, cx, |this, cx| {
                            let current = match this.selected_image().map(|p| p.crop) {
                                Some(CropMode::Margin(m)) => m,
                                _ => 2.0,
                            };
                            this.set_crop(CropMode::Margin((current - 1.0).max(0.0)), cx)
                        }))
                        .child(btn("margin-plus", "边距 +1mm", false, cx, |this, cx| {
                            let current = match this.selected_image().map(|p| p.crop) {
                                Some(CropMode::Margin(m)) => m,
                                _ => 2.0,
                            };
                            this.set_crop(CropMode::Margin((current + 1.0).min(20.0)), cx)
                        })),
                )
                .child(section("增强（独立强度）"))
                .child(strength_row(
                    "shadow-minus",
                    "shadow-plus",
                    "去阴影",
                    page.enhance.shadow,
                    EnhanceKind::Shadow,
                    cx,
                ))
                .child(strength_row(
                    "color-minus",
                    "color-plus",
                    "颜色校正",
                    page.enhance.color,
                    EnhanceKind::Color,
                    cx,
                ))
                .child(strength_row(
                    "contrast-minus",
                    "contrast-plus",
                    "对比度",
                    page.enhance.contrast,
                    EnhanceKind::Contrast,
                    cx,
                ))
                .child(strength_row(
                    "sharpen-minus",
                    "sharpen-plus",
                    "锐化",
                    page.enhance.sharpen,
                    EnhanceKind::Sharpen,
                    cx,
                ))
                .child(section("页级 OCR"))
                .child(
                    div()
                        .flex()
                        .justify_between()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(format!("本页：{}", page.ocr_state.label()))
                        .child(format!("已选 {} 页", self.selection.len())),
                )
                .when_some(
                    match &page.ocr_state {
                        OcrState::Failed(error) => Some(error.clone()),
                        _ => None,
                    },
                    |el, error| el.child(div().text_xs().text_color(rgb(DANGER)).child(error)),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn(
                            "ocr-current",
                            "识别当前页",
                            false,
                            cx,
                            |this, cx| this.ocr_current_page(cx),
                        ))
                        .child(btn(
                            "ocr-clear",
                            "清除当前页",
                            false,
                            cx,
                            |this, cx| this.clear_ocr_current(cx),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn(
                            "ocr-selection",
                            "识别选中页",
                            false,
                            cx,
                            |this, cx| this.ocr_selected_pages(cx),
                        ))
                        .child(btn(
                            "ocr-clear-selection",
                            "清除选中页",
                            false,
                            cx,
                            |this, cx| this.clear_ocr_selected(cx),
                        )),
                )
                .child(
                    div().text_xs().text_color(rgb(MUTED)).child(
                        "导出时优先复用本页缓存；修改几何、页面尺寸、补边或增强后缓存会失效。",
                    ),
                );
        } else if let Some(page) = pdf {
            panel = panel
                .child(section("PDF 页面"))
                .child(div().text_xs().text_color(rgb(MUTED)).child(format!(
                            "{} · 第 {} 页 · 旋转 {}°",
                            page.path
                                .file_name()
                                .map(|s| s.to_string_lossy().to_string())
                                .unwrap_or_default(),
                            page.page_number,
                            page.total_rotation()
                        )))
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(btn(
                            "pdf-rot-cw",
                            "顺时针 90°",
                            false,
                            cx,
                            |this, cx| this.rotate_pdf(true, cx),
                        ))
                        .child(btn(
                            "pdf-rot-ccw",
                            "逆时针 90°",
                            false,
                            cx,
                            |this, cx| this.rotate_pdf(false, cx),
                        )),
                )
                .child(btn(
                    "optimize-pdf",
                    "优化这个 PDF",
                    true,
                    cx,
                    |this, cx| this.optimize_current_pdf(cx),
                ))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child("优化会重压缩 JPEG/Flate 图像并降采样；文字层与页面结构保留。"),
                );
        }

        panel.into_any_element()
    }
}
