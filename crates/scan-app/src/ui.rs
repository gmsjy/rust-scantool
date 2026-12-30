pub(crate) use crate::app::{
    EnhanceKind, ImagePage, OcrState, PageItem, Preset, ScanApp, ViewMode, fit_rect, pf,
};
pub(crate) use gpui::{
    Bounds, Context, Corners, DispatchPhase, ElementId, ExternalPaths, MouseMoveEvent,
    MouseUpEvent, ObjectFit, PathBuilder, Render, SharedString, Window, canvas, div, fill, img,
    point, prelude::*, px, rgb, size,
};
pub(crate) use scan_core::layout::{FitMode, PageSize};
pub(crate) use scan_core::ocr::OcrModel;
pub(crate) use scan_core::pipeline::{CropMode, DeskewMode};
pub(crate) use scan_core::scene::SceneKind;

mod center;
mod panel;
mod sidebar;
mod widgets;

use widgets::*;

const BG: u32 = 0x14161b;
const PANEL: u32 = 0x1c1f27;
const PANEL_2: u32 = 0x242936;
const BORDER: u32 = 0x323848;
const TEXT: u32 = 0xe8ecf3;
const MUTED: u32 = 0x98a2b3;
const ACCENT: u32 = 0x38bdf8;
const ACCENT_BG: u32 = 0x0e7490;
const DANGER: u32 = 0xf87171;

impl Render for ScanApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("app-root")
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .font_family("Microsoft YaHei UI")
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                this.import_dropped_paths(paths.paths().to_vec(), cx);
            }))
            .can_drop(|dragged, _, _| dragged.is::<ExternalPaths>())
            .drag_over::<ExternalPaths>(|style, _, _, _| {
                style.border(px(2.0)).border_color(rgb(ACCENT))
            })
            .child(self.top_bar(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(0.0))
                    .child(self.sidebar(cx))
                    .child(self.center(cx))
                    .child(self.right_panel(cx)),
            )
            .child(self.status_bar())
    }
}

impl ScanApp {
    fn top_bar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let has_image = self.selected_image().is_some();
        div()
            .flex()
            .items_center()
            .gap_2()
            .h(px(56.0))
            .px_4()
            .flex_shrink_0()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(div().text_lg().text_color(rgb(TEXT)).child("ScanTool"))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child("高质量扫描件 · 透视校正 · PDF 合成"),
                    ),
            )
            .child(div().flex_1())
            .child(btn(
                "open-project",
                "打开书稿",
                false,
                cx,
                |this, cx| this.open_project(cx),
            ))
            .child(btn(
                "save-project",
                "保存书稿",
                false,
                cx,
                |this, cx| this.save_project(cx),
            ))
            .child(btn(
                "add-images",
                "添加图片/PDF",
                false,
                cx,
                |this, cx| this.pick_files(cx),
            ))
            .child(btn(
                "add-folder",
                "添加文件夹",
                false,
                cx,
                |this, cx| this.pick_folder(cx),
            ))
            .when(has_image, |el| {
                el.child(btn(
                    "view-corners",
                    "四点校正",
                    self.view == ViewMode::Corners,
                    cx,
                    |this, cx| {
                        this.view = ViewMode::Corners;
                        cx.notify();
                    },
                ))
                .child(btn(
                    "view-result",
                    "效果预览",
                    self.view == ViewMode::Result,
                    cx,
                    |this, cx| {
                        this.view = ViewMode::Result;
                        cx.notify();
                    },
                ))
                .child(btn(
                    "view-compare",
                    "原图/结果",
                    self.view == ViewMode::Compare,
                    cx,
                    |this, cx| {
                        this.view = ViewMode::Compare;
                        cx.notify();
                    },
                ))
                .child(btn(
                    "split-spread",
                    "拆分为左右页",
                    false,
                    cx,
                    |this, cx| this.split_selected_spread(cx),
                ))
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .child(btn("prev-page", "上一页", false, cx, |this, cx| {
                        if this.selected > 0 {
                            this.select_page(this.selected - 1, cx);
                        }
                    }))
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(MUTED))
                            .child(self.page_label()),
                    )
                    .child(btn("next-page", "下一页", false, cx, |this, cx| {
                        if this.selected + 1 < this.pages.len() {
                            this.select_page(this.selected + 1, cx);
                        }
                    })),
            )
            .child(btn("export-pdf", "导出 PDF", true, cx, |this, cx| {
                this.pick_export(cx)
            }))
            .when(self.export_cancel.is_some(), |el| {
                el.child(btn(
                    "cancel-export",
                    "取消导出",
                    false,
                    cx,
                    |this, cx| this.cancel_export(cx),
                ))
            })
            .child(btn("add-bookmark", "加书签", false, cx, |this, cx| {
                this.bookmark_selected_page(cx)
            }))
            .child(btn(
                "clear-bookmarks",
                "清空书签",
                false,
                cx,
                |this, cx| this.clear_bookmarks(cx),
            ))
    }

    fn status_bar(&self) -> impl IntoElement {
        let export_done = self
            .export_progress
            .as_ref()
            .map(|progress| progress.load(std::sync::atomic::Ordering::Relaxed));
        div()
            .flex()
            .items_center()
            .gap_3()
            .h(px(30.0))
            .px_4()
            .flex_shrink_0()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .text_xs()
            .child(
                div()
                    .flex_1()
                    .text_color(rgb(MUTED))
                    .child(self.status.clone()),
            )
            .when_some(export_done, |el, done| {
                el.child(
                    div()
                        .text_color(rgb(ACCENT))
                        .child(format!("导出 {done}/{} 页", self.export_total)),
                )
            })
            .when(!self.selection.is_empty(), |el| {
                el.child(
                    div()
                        .text_color(rgb(ACCENT))
                        .child(format!("已选 {} 页", self.selection.len())),
                )
            })
            .child(div().text_color(rgb(MUTED)).child(self.selected_details()))
            .when_some(self.error.clone(), |el, error| {
                el.child(div().text_color(rgb(DANGER)).child(error))
            })
    }
}
