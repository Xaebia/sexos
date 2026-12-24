# Desktop finish (megawave 6 lane P17)

Goal (#1557): notification centre, screenshots and screen recording, clipboard history,
night light, fractional scaling, virtual desktops polish, every app with Save/Save As/Open
and right-click menus. x17 proof: a 1-hour usability script run by Andreas with no dead
ends. This file holds that script, where each item stands, and the order of the work.

## Where each item stands (2026-12-18, master 98df3820)

| Item | On master | Gap | Work |
|---|---|---|---|
| Notification centre | Super+N drawer with history, Clear all, Do Not Disturb (`shell/notifications.rs`, `notify_center_glue.rs`) | actions on a notification (reply, open) not tried | x17 script step 3 |
| Screenshots | Print (pick window / region / Enter full), Shift+Print, Spindle `capture` | saved as `/Screenshot-N.png` at the disk root, not in the home's Pictures | next slice |
| Screen recording | `record` app and Spindle `record` | no shortcut or bar button to start and stop | next slice |
| Clipboard history | Super+V steps back (`clipboard_history_gate.py`) | no list to pick from | later |
| Night light | Super+Shift+N and the meta hub cycle 4 levels; Settings Warmth | **no schedule** (the `NightShiftSchedule` in Display was never wired) | **this PR**: Settings > Display > Night Light > When: Always / Evenings |
| Fractional scaling | Settings Scale: Automatic, 100%, 200%, 300% | **no 125 / 150 / 175%**: `ui_scale` is a whole number from Settings through Display's scale protocol to every app's metrics | own slice: scale in quarter steps (below) |
| Virtual desktops | Atlas 1-9, Super+1..9, Super+Shift+1..9, overview Super+W | polish list from the x17 script | after the script |
| Save / Save As / Open | Loom dialogs in most document apps | thread "Port Codex's native-app features onto master" | not this lane |
| Right-click menus | Ruffle shared menus | thread "Right-click menus everywhere" | not this lane |

## Fractional scaling plan

Whole steps stay the pixel-exact path. A new setting value per quarter (125, 150, 175%)
makes `ui_scale_q4` (scale times 4) the one number Display, Shell and `sex-app` read;
`ui_scale()` stays as `ui_scale_q4 / 4` rounded up for code that draws pixel art (icons,
the lips mark), drawn at the next whole scale and sampled down once per change, never per
frame. Text is the big win and needs no sampling: the Geist rasteriser draws any pixel
size. Order: protocol (Display scale step carries quarters), chrome metrics, text, icons,
then apps through `sex-app`. x17 proof: 125% on the 1920x1080 panel with no blurry text
and no frame-time loss.

## The 1-hour usability script (Andreas, on the x17)

Run it on a train with this lane's PRs. Each step says what should happen; anything else
is a dead end: write down the step number and what happened.

1. Start from cold. Log in. The desktop shows within the boot target; SilkBar has clock,
   Wi-Fi, battery, volume.
2. Super, type "jot", Enter. Write two lines, Ctrl+S, save as `/home/notes.txt`. Close.
   Open it again from Loom (double-click). Right-click in the text: a menu with Cut, Copy,
   Paste.
3. Super+N: the notification centre shows Jot's save (or "No notifications"); Clear all.
4. Copy "one" and then "two" in Jot. Super+V: "one" comes back; Ctrl+V pastes it.
5. Print: click a window; a screenshot is saved. Shift+Print: a full one. Find and open
   both from Loom without being told where they went.
6. Start a screen recording (Spindle `record`), move a window for 10 s, stop it, play it.
7. Super+2, open Kaleidoscope, Super+Shift+1 sends it to desktop 1, Super+W shows both
   desktops; click one to go there.
8. Settings > Display > Night Light: Warmth on 2, When: Evenings. Before 19:00 the screen
   stays neutral; Super+Shift+N still changes the level you get in the evening. (To see it
   at once, set the clock's time zone to one where it is evening, then back.)
9. Settings > Display > Scale 200% then back to Automatic: every window follows, nothing is
   cut off.
10. Super+Shift+B Bluetooth, Super+Ctrl+Space keyboard layout, volume keys, brightness
    keys: each shows its on-screen display.
11. Lock (Super+Escape), unlock with the password.
12. Use the machine as usual for the rest of the hour; write down every place where you
    had to reach for Spindle or could not find how to do something.

The unattended part of this (keys and log lines only) is `scripts/x17/checks/pr-N.toml`
of each P17 PR.
