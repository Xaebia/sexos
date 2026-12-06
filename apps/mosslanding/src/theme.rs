// SPDX-License-Identifier: GPL-3.0-only
//! SexOS Noir Obsidian Glass theme & reusable UI primitives for MOSSlanding.

use egui::{
    CornerRadius, Color32, FontFamily, FontId, Frame, Margin, Response, RichText, Shadow, Stroke,
    TextStyle, Ui, Visuals, epaint::FontColorTransferFunction, vec2,
};

// ── Noir Obsidian Glass Palette ───────────────────────────────────────────────

pub const BG_WINDOW: Color32 = Color32::from_rgb(0x12, 0x13, 0x18);
pub const BG_CARD: Color32 = Color32::from_rgb(0x1B, 0x1D, 0x24);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(0x25, 0x28, 0x33);
pub const BG_HOVER: Color32 = Color32::from_rgb(0x2F, 0x33, 0x42);
pub const BG_WELL: Color32 = Color32::from_rgb(0x0E, 0x10, 0x16);
pub const BORDER: Color32 = Color32::from_rgb(0x34, 0x38, 0x46);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x28, 0x2B, 0x36);

pub const ACCENT: Color32 = Color32::from_rgb(0x0A, 0x84, 0xFF);
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(0x40, 0x9C, 0xFF);
pub const TEAL: Color32 = Color32::from_rgb(0x40, 0xC8, 0xE0);
pub const GREEN: Color32 = Color32::from_rgb(0x30, 0xD1, 0x58);
pub const YELLOW: Color32 = Color32::from_rgb(0xFF, 0xD6, 0x0A);
pub const RED: Color32 = Color32::from_rgb(0xFF, 0x45, 0x3A);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xF2, 0xF4, 0xF8);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8E, 0x95, 0xA6);
pub const WAVE_INACTIVE: Color32 = Color32::from_rgb(0x3E, 0x44, 0x54);

/// Applies the MOSSlanding SexOS Noir Obsidian Glass visuals, Geist fonts, and spacing.
pub fn apply_theme(ctx: &egui::Context) {
    ctx.set_fonts(sex_egui::noir_font_definitions());

    let mut v = Visuals::dark();
    v.dark_mode = true;
    v.text_options.color_transfer_function = FontColorTransferFunction::DARK_MODE_DEFAULT;
    v.panel_fill = BG_WINDOW;
    v.window_fill = BG_CARD;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = BG_WELL;
    v.faint_bg_color = BG_CARD;
    v.code_bg_color = BG_ELEVATED;
    v.override_text_color = Some(TEXT_PRIMARY);
    v.hyperlink_color = ACCENT_HOVER;
    v.warn_fg_color = YELLOW;
    v.error_fg_color = RED;

    v.window_shadow = Shadow {
        offset: [0, 10],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(120),
    };
    v.popup_shadow = Shadow {
        offset: [0, 6],
        blur: 14,
        spread: 0,
        color: Color32::from_black_alpha(110),
    };

    v.selection.bg_fill = ACCENT.gamma_multiply(0.32);
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.text_cursor.stroke = Stroke::new(2.0, ACCENT);

    let r_ctrl = CornerRadius::same(7);

    v.widgets.noninteractive.weak_bg_fill = BG_CARD;
    v.widgets.noninteractive.bg_fill = BG_CARD;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_MUTED);
    v.widgets.noninteractive.corner_radius = r_ctrl;

    v.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    v.widgets.inactive.bg_fill = BG_ELEVATED;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = r_ctrl;

    v.widgets.hovered.weak_bg_fill = BG_HOVER;
    v.widgets.hovered.bg_fill = BG_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_HOVER);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, Color32::WHITE);
    v.widgets.hovered.corner_radius = r_ctrl;

    v.widgets.active.weak_bg_fill = ACCENT;
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_HOVER);
    v.widgets.active.fg_stroke = Stroke::new(1.2, Color32::WHITE);
    v.widgets.active.corner_radius = r_ctrl;

    v.widgets.open.weak_bg_fill = BG_ELEVATED;
    v.widgets.open.bg_fill = BG_CARD;
    v.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.open.corner_radius = r_ctrl;

    let mut style = (*ctx.global_style()).clone();
    style.visuals = v;
    style.spacing.item_spacing = vec2(8.0, 8.0);
    style.spacing.button_padding = vec2(12.0, 6.0);
    style.spacing.interact_size = vec2(40.0, 26.0);
    style.spacing.slider_width = 160.0;
    style.text_styles = [
        (TextStyle::Small, FontId::new(11.0, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
        (
            TextStyle::Button,
            FontId::new(12.5, FontFamily::Name("SemiBold".into())),
        ),
        (
            TextStyle::Heading,
            FontId::new(16.0, FontFamily::Name("SemiBold".into())),
        ),
        (TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace)),
    ]
    .into();
    ctx.set_global_style(style);
}

/// SemiBold font helper at a custom point size.
pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("SemiBold".into()))
}

/// Renders an elevated Noir Glass card with an optional uppercase tracked header bar.
pub fn noir_card(ui: &mut Ui, title: Option<&str>, add_body: impl FnOnce(&mut Ui)) {
    noir_card_with_header(ui, title, |_| {}, add_body);
}

/// Renders an elevated Noir Glass card with an uppercase header title, right-aligned
/// header accessories, and padded body.
pub fn noir_card_with_header(
    ui: &mut Ui,
    title: Option<&str>,
    header_right: impl FnOnce(&mut Ui),
    add_body: impl FnOnce(&mut Ui),
) {
    Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::ZERO)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            if let Some(title) = title {
                Frame::new()
                    .inner_margin(Margin::symmetric(14, 9))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(title.to_uppercase())
                                    .font(semibold(11.0))
                                    .color(TEXT_MUTED),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    header_right(ui);
                                },
                            );
                        });
                    });
                let rect = ui.available_rect_before_wrap();
                let y = rect.top();
                ui.painter().line_segment(
                    [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );
                ui.add_space(1.0);
            }
            Frame::new()
                .inner_margin(Margin::symmetric(14, 12))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 10.0;
                    add_body(ui);
                });
        });
}

/// Renders a rounded pill badge (`CornerRadius::same(100)`).
pub fn status_pill(ui: &mut Ui, label: &str, bg: Color32, fg: Color32) {
    Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(100))
        .inner_margin(Margin::symmetric(10, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(label).font(semibold(11.0)).color(fg));
        });
}

/// Renders a pill with a subtle border (used for chip/device metadata).
pub fn outlined_pill(ui: &mut Ui, label: &str, fg: Color32) {
    Frame::new()
        .fill(BG_ELEVATED)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(100))
        .inner_margin(Margin::symmetric(9, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(label).font(semibold(10.5)).color(fg));
        });
}

/// Segmented toggle button (used for Synthesis Mode and RVQ Quality pills).
pub fn segment_button(
    ui: &mut Ui,
    label: &str,
    active: bool,
    accent: Color32,
    width: f32,
) -> Response {
    let fill = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 34)
    } else {
        BG_ELEVATED
    };
    let stroke = if active {
        Stroke::new(1.2, accent)
    } else {
        Stroke::new(1.0, BORDER)
    };
    let fg = if active { accent } else { TEXT_MUTED };
    let btn = egui::Button::new(RichText::new(label).font(semibold(12.0)).color(fg))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(7))
        .min_size(vec2(width, 30.0));
    ui.add(btn)
}

/// Primary accent CTA button (`#0A84FF`).
pub fn primary_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .font(semibold(12.5))
            .color(Color32::WHITE),
    )
    .fill(ACCENT)
    .stroke(Stroke::new(1.0, ACCENT_HOVER))
    .corner_radius(CornerRadius::same(7))
    .min_size(vec2(86.0, 30.0));
    ui.add_enabled(enabled, btn)
}

/// Green playback CTA button (`#30D158`).
pub fn green_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .font(semibold(12.5))
            .color(Color32::from_rgb(0x0A, 0x14, 0x0D)),
    )
    .fill(GREEN)
    .stroke(Stroke::new(1.0, GREEN))
    .corner_radius(CornerRadius::same(7))
    .min_size(vec2(78.0, 30.0));
    ui.add_enabled(enabled, btn)
}

/// Danger/cancel tinted button (`#FF453A`).
pub fn danger_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let btn = egui::Button::new(RichText::new(label).font(semibold(12.5)).color(RED))
        .fill(Color32::from_rgba_unmultiplied(RED.r(), RED.g(), RED.b(), 36))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(RED.r(), RED.g(), RED.b(), 110),
        ))
        .corner_radius(CornerRadius::same(7))
        .min_size(vec2(86.0, 30.0));
    ui.add_enabled(enabled, btn)
}

/// Secondary elevated button (`#252833`).
pub fn secondary_button(ui: &mut Ui, label: &str, enabled: bool) -> Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .font(semibold(12.0))
            .color(TEXT_PRIMARY),
    )
    .fill(BG_ELEVATED)
    .stroke(Stroke::new(1.0, BORDER))
    .corner_radius(CornerRadius::same(7))
    .min_size(vec2(72.0, 28.0));
    ui.add_enabled(enabled, btn)
}
