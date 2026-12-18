# Test data

`BidiCharacterTest-6.3.0.txt.gz` is the Unicode conformance file for UAX #9
(BidiCharacterTest-6.3.0.txt, as shipped in ICU's `icu4c/source/test/testdata`),
Copyright (c) 1991-2013 Unicode, Inc., used under the Unicode License
(https://www.unicode.org/license.txt).

It is trimmed for size: comment lines are dropped, each line keeps
`code points;paragraph direction;resolved paragraph level;visual order`,
and the 69 cases that use the legacy embedding/override controls
(U+202A..U+202E) or the canonically equivalent angle brackets
(U+2329/U+232A, U+3008/U+3009) are left out. `bidi_layout` does not
implement those two parts of UAX #9 (X1-X5 embeddings/overrides, BD16
canonical equivalents); `tests/bidi_conformance.rs` says so and checks
everything else.

`ArabicShaping-19.0.0.txt` is the Unicode Character Database file of Arabic
joining types (from unicode-org/unicodetools, `unicodetools/data/ucd/dev`),
Copyright Unicode, Inc., used under the Unicode License. `tests/arabic_joining.rs`
checks `arabic_shaping` against it.
