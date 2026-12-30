//! Shared small widgets and section headers.

use super::*;

pub(super) fn btn(
    id: impl Into<ElementId> + 'static,
    label: impl Into<SharedString>,
    active: bool,
    cx: &mut Context<ScanApp>,
    on_click: impl Fn(&mut ScanApp, &mut Context<ScanApp>) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    div()
        .id(id)
        .flex()
        .items_center()
        .justify_center()
        .h(px(30.0))
        .px_3()
        .rounded_md()
        .cursor_pointer()
        .text_sm()
        .bg(if active { rgb(ACCENT_BG) } else { rgb(PANEL_2) })
        .text_color(if active { rgb(0xffffff) } else { rgb(TEXT) })
        .hover(|s| s.bg(if active { rgb(0x0891b2) } else { rgb(0x303747) }))
        .on_click(cx.listener(move |this, _, _, cx| on_click(this, cx)))
        .child(label)
}

pub(super) fn toggle(
    id: impl Into<ElementId> + 'static,
    label: impl Into<SharedString>,
    active: bool,
    cx: &mut Context<ScanApp>,
    on_click: impl Fn(&mut ScanApp, &mut Context<ScanApp>) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    div()
        .id(id)
        .flex()
        .items_center()
        .gap_2()
        .h(px(30.0))
        .px_3()
        .rounded_md()
        .cursor_pointer()
        .text_xs()
        .bg(if active { rgb(0x14532d) } else { rgb(PANEL_2) })
        .text_color(if active { rgb(0xbbf7d0) } else { rgb(MUTED) })
        .hover(|s| s.bg(if active { rgb(0x166534) } else { rgb(0x303747) }))
        .on_click(cx.listener(move |this, _, _, cx| on_click(this, cx)))
        .child(if active { "●" } else { "○" })
        .child(label)
}

pub(super) fn strength_row(
    minus_id: &'static str,
    plus_id: &'static str,
    label: &'static str,
    value: f32,
    kind: EnhanceKind,
    cx: &mut Context<ScanApp>,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_2()
        .child(div().flex_1().text_xs().text_color(rgb(MUTED)).child(label))
        .child(
            div()
                .w(px(38.0))
                .text_xs()
                .text_color(rgb(TEXT))
                .child(format!("{:.0}%", value * 100.0)),
        )
        .child(btn(minus_id, "-10%", false, cx, move |this, cx| {
            this.nudge_enhance(kind, -0.1, cx)
        }))
        .child(btn(plus_id, "+10%", false, cx, move |this, cx| {
            this.nudge_enhance(kind, 0.1, cx)
        }))
}

pub(super) fn scene_btn(
    id: &'static str,
    kind: SceneKind,
    page: &ImagePage,
    cx: &mut Context<ScanApp>,
) -> impl IntoElement {
    let active = page.scene == kind && page.scene_applied;
    btn(id, kind.label(), active, cx, move |this, cx| {
        this.apply_scene(kind, cx)
    })
}

pub(super) fn page_size_btn(
    id: &'static str,
    size: PageSize,
    current: PageSize,
    cx: &mut Context<ScanApp>,
) -> impl IntoElement {
    btn(id, size.label(), current == size, cx, move |this, cx| {
        this.set_page_size(size, cx)
    })
}

pub(super) fn padding_row(
    id: &'static str,
    label: &'static str,
    side: usize,
    value: f32,
    cx: &mut Context<ScanApp>,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_2()
        .child(
            div()
                .w(px(24.0))
                .text_xs()
                .text_color(rgb(MUTED))
                .child(label),
        )
        .child(
            div()
                .flex_1()
                .text_xs()
                .text_color(rgb(TEXT))
                .child(format!("{value:.0} mm")),
        )
        .child(btn((id, 0usize), "-1", false, cx, move |this, cx| {
            this.nudge_padding(side, -1.0, cx)
        }))
        .child(btn((id, 1usize), "+1", false, cx, move |this, cx| {
            this.nudge_padding(side, 1.0, cx)
        }))
}

pub(super) fn section(title: &'static str) -> impl IntoElement {
    div().text_xs().text_color(rgb(MUTED)).child(title)
}
