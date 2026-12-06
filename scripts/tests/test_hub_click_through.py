"""A press or move over the Control Hub or Spotlight never reaches the window under it.

x17 v383: clicking the Control Hub accent tile also sent the press to the
program window underneath ([shell.program.pointer] ... status=0).
"""
from pathlib import Path

SHELL = Path(__file__).resolve().parents[2] / "servers/silk-shell/src"


def _target_fn() -> str:
    src = (SHELL / "shell/pointer.rs").read_text()
    start = src.index("unsafe fn program_pointer_target()")
    return src[start:src.index("\n}\n", start)]


def test_program_pointer_target_skips_overlays():
    body = _target_fn()
    assert "meta_hub_glue::covers(POINTER_X,POINTER_Y)" in body
    assert "spotlight_glue::covers(POINTER_X,POINTER_Y)" in body
    # Only when the program does not already hold the pointer.
    assert "POINTER_CAPTURE==0 && (crate::meta_hub_glue::covers" in body


def test_covers_helpers_exist():
    assert "pub unsafe fn covers(px: i32, py: i32) -> bool" in (SHELL / "meta_hub_glue.rs").read_text()
    assert "pub unsafe fn covers(px: i32, py: i32) -> bool" in (SHELL / "spotlight_glue.rs").read_text()
