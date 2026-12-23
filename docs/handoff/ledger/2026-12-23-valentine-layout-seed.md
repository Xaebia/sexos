# 2026-12-23: Valentine's build can move its code

The loader refuses programs that hold a WRPKRU or XRSTOR byte sequence anywhere in their code.
When one turns up by chance, the image build links the app again in another order
(`SEX_LAYOUT_SEED`), up to 512 times. Valentine had no `build.rs`, so the seed changed nothing
and all 512 tries held the same bytes. It now has the `build.rs` that Abacus and the other apps use.
