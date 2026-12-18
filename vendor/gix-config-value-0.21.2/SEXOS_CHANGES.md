# gix-config-value 0.21.2, gix-sec 0.17.0, io-close 0.3.7 on SexOS

See vendor/gix-transport-0.63.0/SEXOS_CHANGES.md for the git port. Each is changed only on
std's Hermit target, marked `SexOS:`: no user database for `~user` paths (gix-config-value);
the one user owns every path (gix-sec); files close by flush and drop (io-close).
