# Image build: sticky layout seeds (2026-12-06)

Why: step timings (#1166) showed the Splicy Studio stage (866 s of 1872 s) is three
fat-LTO builds of ~195 s: seed 0 and 1 hold refused WRPKRU/XRSTOR bytes, seed 2 is clean.
The saved-seed fast path from #1117 only applied when the binary came out byte-identical,
which a new commit almost never allows, so every run searched from 0 again. Programs did
the same (rg, python, polyamour, spreadeagle, splicy: 1 relink each; Gestalt: 8).

Change: the last clean seed is sticky. build_splicy_studio.sh and the cargo_manifest loop
in sexos_build_trace.sh try it first and keep it while key_bytes passes; only when the
code holds a refused byte there does the search start again from 0. Expected: Splicy
Studio ~200 s instead of ~600-870 s per image build.

Trade-off: the seed now depends on the cache lineage, not only the source. A build from
an empty cache can pick a lower seed than CI; within one lineage (CI master, the Mac's
target dir) the seed stays put, so version-to-version ELF diffs stay meaningful.
tools/sexbuild/src/driver.rs does the same (reads and writes the same `.layout-seed`
files, retry limit 512 like the shell builder) so the nightly parity job builds the same
layouts.
The runtime gate's [gate.build.why] now prints only the Compiling/Finished lines.
