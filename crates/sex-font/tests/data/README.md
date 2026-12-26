# Test data

`BidiCharacterTest-6.3.0.txt.gz` is the Unicode conformance file for UAX #9
(BidiCharacterTest-6.3.0.txt, as shipped in ICU's `icu4c/source/test/testdata`),
Copyright (c) 1991-2013 Unicode, Inc., used under the Unicode License
(https://www.unicode.org/license.txt).

It is trimmed for size only: comment lines are dropped and each line keeps
`code points;paragraph direction;resolved paragraph level;visual order`.
All 91,670 cases are kept.

`ArabicShaping-19.0.0.txt` is the Unicode Character Database file of Arabic
joining types (from unicode-org/unicodetools, `unicodetools/data/ucd/dev`),
Copyright Unicode, Inc., used under the Unicode License. `tests/arabic_joining.rs`
checks `arabic_shaping` against it.
