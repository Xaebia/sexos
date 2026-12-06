# Control Hub and Spotlight clicks stay theirs (2026-12-06, x17 v383)

- servers/silk-shell/src/shell/pointer.rs: `program_pointer_target` returns nothing while
  the pointer is over the open Control Hub (`meta_hub_glue::covers`) or Spotlight
  (`spotlight_glue::covers`) and no program holds the pointer, so presses, releases,
  moves and wheel steps there no longer reach the window underneath (seen as
  `[shell.program.pointer]` on an accent-tile click).
- scripts/tests/test_hub_click_through.py pins it.
