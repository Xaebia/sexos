# Compact windows: double-click the top strip to maximise

With Settings > Desktop > Window title bars set to Compact (borderless), windows had no
title bar, and the title-bar code (`decorations_glue::title_at`) refused every frame
without one. Double-clicking the top of a window therefore did nothing, and right-click
gave no window menu. The thin top drag strip of a Compact window
(`hypr_ux::compact_chrome_hit` = `TopDragStrip`) now stands in for the title: double
click maximises/restores, right click or Ctrl+click opens the window menu, a single
press still drags. Classic title bars are unchanged.
