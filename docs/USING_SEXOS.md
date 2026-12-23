# Using SexOS

Quick command and keyboard reference for day-to-day use. New to SexOS? Start with the [User Guide](USER.md). For recovery, Wi-Fi, dual-boot, and GPU issues, see [Troubleshooting](TROUBLESHOOTING.md).

## Starting it

- **From the Live USB / ISO:** Download `sexos-1.0.0-bedrock-x86_64.iso` (or the latest release on [GitHub Releases](https://github.com/Xaebia/sexos/releases)), verify `SHA256SUMS`, write it to a USB stick or boot it in QEMU (`./dev.sh run`). The **Silk** desktop starts automatically.
- **Grafting onto disk:** Open **Spindle** (`Super+Enter` or `Scroll Lock`) and run `graft` (a non-destructive dry run). It inspects GPT tables, spots existing OSes, and prints the proposed plan. Run `graft go` only after checking the plan and backing up important data (`install` still works as an alias for `graft`). `graft go 64 /custom.img` writes a specific image to a dedicated 64 GiB slot.

## The desktop

| Key | Does |
|---|---|
| `Super+D` or `` ` `` (backtick) | **Voyeur** launcher / command palette |
| `Super+Enter` or `Scroll Lock` | Show or hide **Spindle** (terminal) |
| `Super+W` | **Atlas** workspace overview |
| `Super+N` | **Bell** notification history |
| `Super+H/J/K/L` or `Super+Arrows` | Move focus between tiled windows |
| `Alt+Tab` | Next window |
| `Alt+=` / `Alt+-` / `Alt+0` | Larger / smaller / default text size in the focused window |
| `Super+Esc` | Lock the screen immediately |
| `Super+Q` or `F11` | Close the focused window (ended after 5 s if unresponsive) |
| `Print` | Interactive screenshot tool |

Windows tile by default. Drag a title bar to move a window, or an edge/corner to resize it; tiling leaves it where you placed it until you zoom it or toggle floating mode in Settings (**Tatami**).

## Spindle, the terminal

Type `help` in Spindle for the complete command list.

### Files & programs

| Command | Does |
|---|---|
| `ls`, `cd`, `pwd`, `mkdir`, `rm`, `mv` | Browse and manage folders and files |
| `cat FILE`, `sum FILE` | Show or checksum a file |
| `write FILE TEXT`, `append FILE TEXT`, `touch FILE` | Create or edit a file |
| `df` | Show disk space |
| `mount`, `unmount NAME` | Manage external volumes under `/media` |
| `fetch URL FILE` | Download over HTTP or HTTPS into a file |
| `edit FILE` | Open a file in **Jot** |
| `run NAME [ARGS]` | Start a program from `/bin`, or `run PATH` for any program file |
| `run +net NAME ...` | Launch with explicit network authority |
| `run NAME @FILE` | Grant access to one specific file |
| `spawn NAME COUNT`, `records`, `stopall [force]` | Background program management |
| `graft`, `graft go [GIB] [IMG]` | Plan or install SexOS onto disk |
| `update [URL]` | Stage an atomic A/B update |
| `boot once ENTRY\|nvidia` | One-shot Limine boot entry selection |

### Hardware, network, audio & diagnostics

| Command | Does |
|---|---|
| `wifi`, `wifi scan` | Show Wi-Fi status / scan nearby networks |
| `wifi join N [PASSPHRASE]` | Join network `N` (open or WPA2/WPA3) |
| `wifi saved`, `wifi save [SSID [PASS]]`, `wifi forget [SSID]`, `wifi leave` | Manage saved Wi-Fi networks or disconnect |
| `gpu nvidia status\|auto\|on\|off\|aml [page]` | Inspect or switch discrete NVIDIA GPU power policy |
| `firmware nvidia [PATH]` | Copy `/NVGSP.PAK` onto the ESP for the NVIDIA boot entry |
| `power` | Show CPU profile, AC/battery, lid, temps, and fan telemetry |
| `volume`, `beep [HZ] [MS] [VOL]` | Control output volume or play a test tone |
| `hw [FILTER]`, `hw save`, `hw record`, `hw record off` | Read or save boot/hardware diagnostics |
| `crashes` | Inspect local kernel/service/program crash records |
| `tether <MAC-IP>`, `tether off` | Start or stop remote diagnostics session |

## Programs & capability isolation

A program is a file. Fetch one into `/bin` and run it by name:

```text
fetch https://example.org/jot /bin/jot
run jot
```

A program can reach only its own folder (`/data/NAME`) plus any file you pass with `@FILE`. It receives network access only when launched with `+net`.

- **Kaleidoscope** — full graphical web browser (`run +net kaleidoscope https://example.com`) with HTML/CSS layout, images, tabs, reader mode, and JavaScript. See [`docs/user/apps/kaleidoscope.md`](user/apps/kaleidoscope.md).
- **Web** — compact graphical browser (`run +net web https://example.com` or `run web @page.html`) with CSS, images, Geist typography, and sandboxed QuickJS + Canvas 2D.
- **Peek** — lightweight text viewer for web pages (`run +net peek https://example.com/`).
- **Jot** — notepad (`edit FILE`, Ctrl+S to save).
- **Quil** — code editor / workstation.
- **Loom** — visual file manager.
- **Tatami** — Settings (`/system/settings.toml`), including `Privacy & Security → Opt-in anonymized crash reports` (`privacy.telemetry_opt_in`, default `false`; a consent switch only, nothing is sent in 1.0 beta).
- **View / Gaze** — image viewers (`run view @photo.png`).
- **Vellum** — PDF document viewer (`run vellum @doc.pdf`).
- **Qupid** — audio and video player.
- **Wasm** — runs WebAssembly (`wasm32-wasip1`) programs (`run wasm @/hello.wasm`).
- **Shapes** — anti-aliased rendering demo (`run shapes`).

To write your own native SexOS app, start with `crates/sex-app` and `apps/jot`.

## When something breaks

If a service such as `sexfiles` or `sexnet` faults, the kernel restarts it automatically in place (only the in-flight request is lost). Use `crashes` and `hw` in Spindle to inspect what happened; see [Troubleshooting](TROUBLESHOOTING.md) for safe start, Tether, dual-boot, Wi-Fi, and GPU switching steps.

SexOS sends no crash reports: there is no upload. The consent setting `privacy.telemetry_opt_in` (config ID `0087`) is **OFF by default**, and turning it on sends nothing in 1.0 beta. See [User Guide — Privacy & Crash Telemetry](USER.md#privacy--crash-telemetry-strictly-off-by-default).
