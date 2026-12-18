# x17 release: delta program install

tools/x17_release.py now skips writing a program to the x17's /bin when its sha256 matches
what this Mac last wrote there (sexwork/x17-auto/bin-cache.json) and the x17's own /bin
listing (one fs_list over the Tether bridge) still shows the same size. Anything else,
including no bridge or no listing, writes the program as before. `--full-programs` writes
everything. Cuts install time when consecutive images share most programs (Andreas
2026-12-18: images back to back overnight).

Also: x17_auto.py takes a models request {"models": true} that writes every *.gguf in
~/Projects/Sex/models to the x17's /models/ over the bridge (Zebra GPU checks, 12-18).
