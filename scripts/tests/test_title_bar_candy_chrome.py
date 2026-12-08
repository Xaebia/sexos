"""Window title bars stay dark noir candy (one colour per window).

The Shell tells Display whether window chrome follows the desktop theme
(per-window candy palette) or the preset's flat tokens. Accent tints (a
workspace's own accent, the Control Hub accent tile) must never turn that
off: they once flattened every title bar to the default preset's teal-green
tab colour on workspace 2 and later (x17 v380).
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
APPEARANCE = ROOT / "servers/silk-shell/src/shell/appearance.rs"


def _push_token_preset() -> str:
    src = APPEARANCE.read_text()
    start = src.index("pub(crate) unsafe fn push_token_preset")
    return src[start:src.index("\n}\n", start)]


def test_follow_theme_flag_ignores_accent_tints():
    body = _push_token_preset()
    assert "chrome_follows_theme(SCENE_APPEARANCE_STATE.preset_idx)" in body
    assert "use_custom_colors" not in body


def test_only_the_default_preset_follows_the_theme():
    src = APPEARANCE.read_text()
    m = re.search(r"const fn chrome_follows_theme\(preset_idx: u8\) -> bool \{\s*(.*?)\s*\}", src, re.S)
    assert m and m.group(1) == "preset_idx == 0"
