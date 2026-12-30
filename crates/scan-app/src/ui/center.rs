//! Center preview / compare canvas.

use super::*;

impl ScanApp {
    pub(super) fn center(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(item) = self.selected_item() else {
            return div()
                .flex_1()
                .h_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_3()
                .child(div().text_xl().child("拖入或添加扫描图片 / PDF / 文件夹"))
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(MUTED))
                        .child("自动检测纸张边缘、透视校正、裁掉背景，预览后再导出"),
                )
                .child(btn("empty-add", "选择文件", true, cx, |this, cx| {
                    this.pick_files(cx)
                }))
                .into_any_element();
        };

        if let PageItem::Image(p) = item
            && self.view == ViewMode::Compare
        {
            let original = p.source_gpu.clone();
            let result = p.result_gpu.clone().unwrap_or_else(|| p.source_gpu.clone());
            let original_dims = p.preview_src.dimensions();
            let result_dims = p.result_size;
            let size_label = p.page_size.label();
            return div()
                .flex_1()
                .h_full()
                .min_w(px(0.0))
                .flex()
                .gap_4()
                .p_4()
                .child(
                    div()
                        .flex_1()
                        .min_w(px(0.0))
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .text_xs()
                                .text_color(rgb(MUTED))
                                .child("原图")
                                .child(format!("{}×{} px", original_dims.0, original_dims.1)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_h(px(0.0))
                                .bg(rgb(0x0b0d12))
                                .rounded_md()
                                .child(
                                    img(original)
                                        .size_full()
                                        .object_fit(ObjectFit::Contain)
                                        .rounded_md(),
                                ),
                        ),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w(px(0.0))
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .text_xs()
                                .text_color(rgb(MUTED))
                                .child(format!("结果 · {size_label}"))
                                .child(format!("{}×{} px", result_dims.0, result_dims.1)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_h(px(0.0))
                                .bg(rgb(0x0b0d12))
                                .rounded_md()
                                .child(
                                    img(result)
                                        .size_full()
                                        .object_fit(ObjectFit::Contain)
                                        .rounded_md(),
                                ),
                        ),
                )
                .into_any_element();
        }

        let (source, dims) = match item {
            PageItem::Image(p) if self.view == ViewMode::Result => (
                p.result_gpu.clone().unwrap_or_else(|| p.source_gpu.clone()),
                if p.result_size.0 > 0 {
                    (p.result_size.0 as f32, p.result_size.1 as f32)
                } else {
                    (p.preview_src.width() as f32, p.preview_src.height() as f32)
                },
            ),
            PageItem::Image(p) => (
                p.source_gpu.clone(),
                (p.preview_src.width() as f32, p.preview_src.height() as f32),
            ),
            PageItem::Pdf(p) => (
                p.preview_gpu.clone(),
                (p.preview.width() as f32, p.preview.height() as f32),
            ),
        };

        let overlay = match (item, self.view) {
            (PageItem::Image(p), ViewMode::Corners) => Some(p.quad),
            _ => None,
        };
        let handle_positions = match (overlay, self.preview_rect()) {
            (Some(quad), Some(rect)) if !self.local_detect => {
                let canvas = *self.preview_bounds.borrow();
                let ox = pf(rect.origin.x - canvas.origin.x);
                let oy = pf(rect.origin.y - canvas.origin.y);
                let rw = pf(rect.size.width);
                let rh = pf(rect.size.height);
                Some(quad.points.map(|p| (ox + p.x * rw, oy + p.y * rh)))
            }
            _ => None,
        };
        let roi_overlay = if self.local_detect {
            match (self.roi_start, self.roi_end) {
                (Some(a), Some(b)) => {
                    Some((a.x.min(b.x), a.y.min(b.y), a.x.max(b.x), a.y.max(b.y)))
                }
                _ => None,
            }
        } else {
            None
        };
        let candidate_positions = match (self.candidate_quad, self.preview_rect()) {
            (Some(quad), Some(rect))
                if self.view == ViewMode::Corners && matches!(item, PageItem::Image(_)) =>
            {
                let rw = pf(rect.size.width);
                let rh = pf(rect.size.height);
                Some(
                    quad.points
                        .map(|p| (pf(rect.origin.x) + p.x * rw, pf(rect.origin.y) + p.y * rh)),
                )
            }
            _ => None,
        };

        let bounds_cell = self.preview_bounds.clone();
        let image = source.clone();
        let (paint_w, paint_h) = dims;
        let weak = cx.entity().downgrade();
        div()
            .flex_1()
            .h_full()
            .relative()
            .p_4()
            .child(
                div()
                    .size_full()
                    .relative()
                    .on_mouse_down(
                        gpui::MouseButton::Left,
                        cx.listener(|this, event, _, cx| this.on_preview_mouse_down(event, cx)),
                    )
                    .on_mouse_move(cx.listener(|this, event, _, cx| {
                        this.on_preview_mouse_move(event);
                        cx.notify();
                    }))
                    .on_mouse_up(
                        gpui::MouseButton::Left,
                        cx.listener(|this, event, _, cx| this.on_preview_mouse_up(event, cx)),
                    )
                    .child(
                        canvas(
                            move |bounds, _, _| {
                                let changed = {
                                    let mut cell = bounds_cell.borrow_mut();
                                    let changed =
                                        cell.origin != bounds.origin || cell.size != bounds.size;
                                    *cell = bounds;
                                    changed
                                };
                                changed
                            },
                            move |bounds, changed, window, _| {
                                if changed && handle_positions.is_some() {
                                    window.request_animation_frame();
                                }
                                let rect = fit_rect(bounds, paint_w, paint_h);
                                window
                                    .paint_image(rect, Corners::default(), image.clone(), 0, false)
                                    .ok();
                                if let Some(quad) = overlay {
                                    let mut builder = PathBuilder::stroke(px(2.0));
                                    for (i, p) in quad.points.iter().enumerate() {
                                        let x = pf(rect.origin.x) + p.x * pf(rect.size.width);
                                        let y = pf(rect.origin.y) + p.y * pf(rect.size.height);
                                        if i == 0 {
                                            builder.move_to(point(px(x), px(y)));
                                        } else {
                                            builder.line_to(point(px(x), px(y)));
                                        }
                                    }
                                    builder.close();
                                    if let Ok(path) = builder.build() {
                                        window.paint_path(path, rgb(ACCENT));
                                    }
                                    for p in quad.points {
                                        let x = pf(rect.origin.x) + p.x * pf(rect.size.width);
                                        let y = pf(rect.origin.y) + p.y * pf(rect.size.height);
                                        window.paint_quad(fill(
                                            Bounds {
                                                origin: point(px(x - 8.0), px(y - 8.0)),
                                                size: size(px(16.0), px(16.0)),
                                            },
                                            rgb(ACCENT),
                                        ));
                                    }
                                }
                                if let Some((x0, y0, x1, y1)) = roi_overlay {
                                    let x = pf(rect.origin.x) + x0 * pf(rect.size.width);
                                    let y = pf(rect.origin.y) + y0 * pf(rect.size.height);
                                    let w = (x1 - x0) * pf(rect.size.width);
                                    let h = (y1 - y0) * pf(rect.size.height);
                                    window.paint_quad(fill(
                                        Bounds {
                                            origin: point(px(x), px(y)),
                                            size: size(px(w), px(h)),
                                        },
                                        gpui::rgba(0x38bdf833),
                                    ));
                                    let mut outline = PathBuilder::stroke(px(1.5));
                                    outline.move_to(point(px(x), px(y)));
                                    outline.line_to(point(px(x + w), px(y)));
                                    outline.line_to(point(px(x + w), px(y + h)));
                                    outline.line_to(point(px(x), px(y + h)));
                                    outline.close();
                                    if let Ok(path) = outline.build() {
                                        window.paint_path(path, rgb(ACCENT));
                                    }
                                }
                                if let Some(points) = candidate_positions {
                                    let mut candidate = PathBuilder::stroke(px(2.0));
                                    for (i, (x, y)) in points.iter().enumerate() {
                                        if i == 0 {
                                            candidate.move_to(point(px(*x), px(*y)));
                                        } else {
                                            candidate.line_to(point(px(*x), px(*y)));
                                        }
                                    }
                                    candidate.close();
                                    if let Ok(path) = candidate.build() {
                                        window.paint_path(path, rgb(0xfacc15));
                                    }
                                    for (x, y) in points {
                                        window.paint_quad(fill(
                                            Bounds {
                                                origin: point(px(x - 5.0), px(y - 5.0)),
                                                size: size(px(10.0), px(10.0)),
                                            },
                                            rgb(0xfacc15),
                                        ));
                                    }
                                }

                                let move_entity = weak.clone();
                                window.on_mouse_event(
                                    move |event: &MouseMoveEvent, phase, _, cx| {
                                        if phase != DispatchPhase::Bubble {
                                            return;
                                        }
                                        if let Some(entity) = move_entity.upgrade() {
                                            entity.update(cx, |app, cx| {
                                                if app.dragging_corner.is_some()
                                                    || (app.local_detect && app.roi_start.is_some())
                                                {
                                                    app.on_preview_mouse_move(event);
                                                    cx.notify();
                                                }
                                            });
                                        }
                                    },
                                );
                                let up_entity = weak.clone();
                                window.on_mouse_event(move |event: &MouseUpEvent, phase, _, cx| {
                                    if phase != DispatchPhase::Bubble
                                        || event.button != gpui::MouseButton::Left
                                    {
                                        return;
                                    }
                                    if let Some(entity) = up_entity.upgrade() {
                                        entity.update(cx, |app, cx| {
                                            app.on_preview_mouse_up(event, cx);
                                        });
                                    }
                                });
                            },
                        )
                        .absolute()
                        .top(px(0.0))
                        .left(px(0.0))
                        .size_full(),
                    )
                    .children(handle_positions.into_iter().flatten().enumerate().map(
                        |(index, (x, y))| {
                            div()
                                .id(("corner-handle", index))
                                .absolute()
                                .left(px(x - 14.0))
                                .top(px(y - 14.0))
                                .size(px(28.0))
                                .rounded_full()
                                .cursor_pointer()
                                .hover(|s| s.bg(gpui::rgba(0x38bdf866)))
                                .on_mouse_down(
                                    gpui::MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.start_corner_drag(index, cx)
                                    }),
                                )
                                .into_any_element()
                        },
                    )),
            )
            .child(
                div()
                    .absolute()
                    .top(px(22.0))
                    .left(px(22.0))
                    .px_3()
                    .py_1()
                    .rounded_md()
                    .bg(gpui::rgba(0x0e7490cc))
                    .text_xs()
                    .text_color(gpui::white())
                    .child({
                        let label = if self.candidate_quad.is_some() {
                            "黄色为候选四点，请选择采用或放弃"
                        } else if self.local_detect {
                            "拖出矩形，局部重识别页面边缘"
                        } else if self.view == ViewMode::Corners
                            && matches!(item, PageItem::Image(_))
                        {
                            "拖动四个角对齐纸张边缘"
                        } else {
                            "效果预览"
                        };
                        let size_text = match item {
                            PageItem::Pdf(p) => {
                                let (w, h) = p.display_pt_size();
                                format!("{w:.0} × {h:.0} pt")
                            }
                            PageItem::Image(_) => {
                                format!("{} × {} px", dims.0 as u32, dims.1 as u32)
                            }
                        };
                        format!("{label}   {size_text}")
                    }),
            )
            .into_any_element()
    }
}
