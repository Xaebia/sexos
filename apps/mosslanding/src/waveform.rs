// SPDX-License-Identifier: GPL-3.0-only
//! Interactive Noir Glass audio waveform visualizer with playhead scrubbing.

use egui::{
    Color32, CornerRadius, FontId, Rect, RichText, Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};

use crate::theme::{ACCENT, BG_WELL, BORDER, TEAL, TEXT_MUTED, WAVE_INACTIVE};

/// Formats seconds as `m:ss`.
pub fn format_time(secs: f32) -> String {
    let total = secs.max(0.0).floor() as u32;
    let m = total / 60;
    let s = total % 60;
    format!("{m}:{s:02}")
}

/// Draws the interactive waveform well + playhead needle + timestamp footer.
/// Returns `Some(seek_fraction)` in `0.0..=1.0` when the user clicks or drags to seek.
pub fn waveform_widget(
    ui: &mut Ui,
    peaks: &[f32],
    playhead_frac: f32,
    position_secs: f32,
    duration_secs: f32,
) -> Option<f32> {
    let playhead = playhead_frac.clamp(0.0, 1.0);
    let width = ui.available_width().max(120.0);
    let height = 76.0;

    let (rect, resp) = ui.allocate_exact_size(vec2(width, height), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    // Outer recessed obsidian well
    painter.rect(
        rect,
        CornerRadius::same(8),
        BG_WELL,
        Stroke::new(1.0, BORDER),
        StrokeKind::Inside,
    );

    let pad_x = 10.0;
    let pad_y = 10.0;
    let inner = Rect::from_min_max(
        pos2(rect.left() + pad_x, rect.top() + pad_y),
        pos2(rect.right() - pad_x, rect.bottom() - pad_y),
    );
    let mid_y = inner.center().y;

    // Subtle center baseline
    painter.line_segment(
        [pos2(inner.left(), mid_y), pos2(inner.right(), mid_y)],
        Stroke::new(1.0, Color32::from_rgb(0x1E, 0x22, 0x2D)),
    );

    // Compute bars to render across the inner width
    let bar_step = 5.0_f32;
    let bar_w = 3.0_f32;
    let bar_count = ((inner.width() / bar_step).floor() as usize).max(1);
    let half_max_h = (inner.height() * 0.46).max(4.0);

    for i in 0..bar_count {
        let frac = (i as f32 + 0.5) / bar_count as f32;
        let amp = sample_peak(peaks, frac).clamp(0.06, 1.0);
        let h = (amp * half_max_h).max(2.0);
        let x = inner.left() + i as f32 * bar_step;
        let bar_rect = Rect::from_min_max(pos2(x, mid_y - h), pos2(x + bar_w, mid_y + h));

        let color = if frac <= playhead {
            lerp_color(ACCENT, TEAL, (amp * 0.65 + frac * 0.35).clamp(0.0, 1.0))
        } else {
            WAVE_INACTIVE
        };
        painter.rect_filled(bar_rect, CornerRadius::same(2), color);
    }

    // Crisp vertical playhead needle + glow dot
    let play_x = inner.left() + playhead * inner.width();
    painter.line_segment(
        [
            pos2(play_x, rect.top() + 5.0),
            pos2(play_x, rect.bottom() - 5.0),
        ],
        Stroke::new(1.6, Color32::from_rgb(0xE8, 0xF6, 0xFF)),
    );
    let dot_pos = pos2(play_x, rect.top() + 7.5);
    painter.circle_filled(
        dot_pos,
        5.5,
        Color32::from_rgba_unmultiplied(TEAL.r(), TEAL.g(), TEAL.b(), 70),
    );
    painter.circle_filled(dot_pos, 2.6, Color32::WHITE);

    // Timestamp row below well
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format_time(position_secs))
                .font(FontId::monospace(11.0))
                .color(TEXT_MUTED),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format_time(duration_secs))
                    .font(FontId::monospace(11.0))
                    .color(TEXT_MUTED),
            );
        });
    });

    if resp.clicked() || resp.dragged() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let seek = ((pos.x - inner.left()) / inner.width().max(1.0)).clamp(0.0, 1.0);
            return Some(seek);
        }
    }
    None
}

fn sample_peak(peaks: &[f32], frac: f32) -> f32 {
    if peaks.is_empty() {
        return 0.12;
    }
    let idx_f = frac * (peaks.len().saturating_sub(1)) as f32;
    let i0 = idx_f.floor() as usize;
    let i1 = (i0 + 1).min(peaks.len() - 1);
    let t = idx_f - i0 as f32;
    peaks[i0] * (1.0 - t) + peaks[i1] * t
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| -> u8 { (x as f32 * (1.0 - t) + y as f32 * t).round() as u8 };
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}
