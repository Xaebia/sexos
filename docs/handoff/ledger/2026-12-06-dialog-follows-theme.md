# Unsaved-changes card follows the light/dark theme (2026-12-06)

Andreas (x17 photo): the Close Document card was bright white over a dark app.
`sex_office::dialog::draw_with(canvas, Look, ...)` takes the card colours; `Look::from_tokens`
builds them from the person's theme (surface, border, text, text_dim, control), and
`sex_app::doc::theme()` reads it. Assuit, Spreadeagle, Gestalt and Vellum draw the card with it.
The default button keeps the candy accent in both modes. `draw` (light look) stays for others.
Loom's own sheets are unchanged: Loom is noir-only throughout (its constants are dark), so its
Save As sheet already matches dark mode; following light mode is Loom-wide work.
