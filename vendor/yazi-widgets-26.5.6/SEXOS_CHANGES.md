# yazi-widgets 26.5.6 for SexOS

`src/clipboard.rs`: on std's Hermit target the clipboard is yazi's own copy, and setting it
also sends OSC 52 to the terminal (no clipboard programs to run). Marked `SexOS`.
