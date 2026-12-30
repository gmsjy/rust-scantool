//! Left page-list sidebar.

use super::*;

impl ScanApp {
    pub(super) fn sidebar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut rows = Vec::new();
        for index in 0..self.pages.len() {
            let (thumb, title, kind, id, checked) = {
                let page = &self.pages[index];
                (
                    page.thumb(),
                    page.title(),
                    page.kind(),
                    page.id(),
                    self.selection.contains(&page.id()),
                )
            };
            let active = index == self.selected;
            rows.push(
                div()
                    .id(("page-row", index))
                    .flex()
                    .items_center()
                    .gap_2()
                    .p_2()
                    .rounded_md()
                    .bg(if active { rgb(PANEL_2) } else { rgb(PANEL) })
                    .hover(|s| s.bg(rgb(PANEL_2)))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| this.select_page(index, cx)))
                    .child(
                        div()
                            .id(("page-check", index))
                            .w(px(18.0))
                            .h(px(18.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded_sm()
                            .border_1()
                            .border_color(rgb(if checked { ACCENT } else { BORDER }))
                            .bg(if checked {
                                rgb(ACCENT_BG)
                            } else {
                                rgb(PANEL_2)
                            })
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .cursor_pointer()
                            .on_click(
                                cx.listener(move |this, _, _, cx| this.toggle_selection(id, cx)),
                            )
                            .child(if checked { "✓" } else { "" }),
                    )
                    .child(
                        img(thumb)
                            .w(px(46.0))
                            .h(px(58.0))
                            .object_fit(ObjectFit::Contain)
                            .rounded_sm(),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .gap_1()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT))
                                    .child(SharedString::from(title)),
                            )
                            .child(div().text_xs().text_color(rgb(MUTED)).child(format!(
                                "#{} · {}",
                                index + 1,
                                kind
                            ))),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .id(("page-up", index))
                                    .px_1()
                                    .text_xs()
                                    .text_color(rgb(MUTED))
                                    .cursor_pointer()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.move_page(index, -1, cx)
                                    }))
                                    .child("↑"),
                            )
                            .child(
                                div()
                                    .id(("page-down", index))
                                    .px_1()
                                    .text_xs()
                                    .text_color(rgb(MUTED))
                                    .cursor_pointer()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.move_page(index, 1, cx)
                                    }))
                                    .child("↓"),
                            )
                            .child(
                                div()
                                    .id(("page-del", index))
                                    .px_1()
                                    .text_xs()
                                    .text_color(rgb(DANGER))
                                    .cursor_pointer()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.delete_page(index, cx)
                                    }))
                                    .child("✕"),
                            ),
                    ),
            );
        }

        div()
            .w(px(246.0))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .bg(rgb(PANEL))
            .border_r_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_sm().text_color(rgb(MUTED)).child("页面"))
                    .child(div().text_xs().text_color(rgb(MUTED)).child(format!(
                        "{} 页 · 选中 {}",
                        self.pages.len(),
                        self.selection.len()
                    ))),
            )
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(btn("select-all-images", "全选", false, cx, |this, cx| {
                        this.select_all_images(cx)
                    }))
                    .child(btn("clear-selection", "清空", false, cx, |this, cx| {
                        this.clear_selection(cx)
                    }))
                    .child(btn("delete-selection", "删除", false, cx, |this, cx| {
                        this.delete_selected_pages(cx)
                    })),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .flex_1()
                    .id("page-list")
                    .overflow_y_scroll()
                    .children(rows),
            )
    }
}
