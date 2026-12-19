# Shell: a dragged window moves exactly as far as the pointer (2026-12-06)

From Codex's worktree branch codex/ga104-extended-seat (4206ec04b, backup on Xaebia), re-ported
onto the split Shell by "Bring x17-only code back to master".
- Bug: a USB mouse's motion reaches Shell twice: as HID EV_REL (moves the pointer, then the
  captured window/resize by the returned delta) and in OP_USB_MOUSE_REPORT (pointer NOT moved
  there since the double-apply fix, but drag/resize still applied its dx/dy). A dragged window
  ran ahead at twice the pointer's speed, and kept moving past a screen edge where the pointer stopped.
- Fix: the report handler no longer moves the drag/resize; apply_rel_pointer and the tablet path
  return the clipped displacement (`wm::PointerMotion`), so edges stop the window too and tablet
  and mouse samples share one seat position. drag_move_focused ignores zero motion.
- Tests: tests/wm_layouts.rs (edge clip, mixed abs/rel, 3840-wide extended desktop seam).
- Files: shell/pointer.rs, shell/drag_resize.rs, main.rs (report handler), wm.rs.
