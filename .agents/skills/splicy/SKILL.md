---
name: splicy
description: >
  Guide for Splicy Studio, the SexOS unified Linear NLE and Live VJ Workstation.
  Covers the native built-in MCP server (`splicy-studio --mcp`), Live GUI Stage
  Bridge (`--listen` / `--connect`), 6 curated MCP tools, 5 resources (including
  `splicy://streamtube/library`), 4 prompts, all 18 Smart Actions (including
  `/import-url`, `/vj-import-url`, and 6 hybrid VJ-NLE actions), StreamTube
  YouTube/URL import (`streamtube.*`), WGSL GPU compute (`--gpu-info`, `naga`
  ISF→WGSL, fused `EffectGraph`, HAP/BC1/BC3, 6 3D SDF fractals), 6-band Live
  FFT Bus, Universal Modulation Matrix (`mod.*`), Live Clip Scratch/Loop
  (`vj.*`), MIDI/OSC (`control.*`), and Moan `SXST` v1 stem round-trip
  (`moan.*`).
---

# Splicy Studio

Splicy Studio (`apps/splicy-studio`, `/bin/splicy-studio`) is a native pure-Rust creative suite combining a **Linear NLE Workstation** (magnetic timeline, transcript editing, Lumetri-class color grading, broadcast scopes, Moan audio mastering) with a **Non-Linear Live VJ Workstation** (8-layer clip matrix, A/B crossfader, 3D SDF fractal raymarching, WGSL GPU compute, audio-reactive modulation, and 4-corner projection mapping) inside one deterministic engine.

## Native MCP Server & Live GUI Bridge

Splicy Studio ships with a built-in Model Context Protocol (MCP) server over stdio and an optional TCP bridge for controlling a live desktop/stage window in real time.

### Headless MCP Mode (`--mcp`)

```json
{
  "mcpServers": {
    "splicy-studio": {
      "command": "splicy-studio",
      "args": ["--mcp"]
    }
  }
}
```

### Live GUI Stage Bridge (`--listen` / `--connect`)

Start the interactive GUI with a local control listener, then attach the MCP server to drive the live stage:

```sh
# Terminal 1 — Launch Splicy Studio GUI with TCP bridge
splicy-studio --listen 127.0.0.1:7070

# Terminal 2 — Connect MCP stdio server to the running GUI
splicy-studio --mcp --connect 127.0.0.1:7070
```

### Curated MCP Tools (6)

| Tool | Purpose |
|---|---|
| `splicy_smart_action` | Invoke any of the 18 Splicy Smart Actions (`/clean-up-audio`, `/import-url`, `/vj-import-url`, `/vj-build-set`, `/vj-audio-react`, etc.) with structured arguments |
| `splicy_vj_live` | Control live VJ performance state: trigger clips/columns, A/B crossfader, layer blend/keying, BPM/tap-tempo, scenes, and 3D SDF fractals |
| `splicy_mod_patch` | Manage the Universal Modulation Matrix (`mod.*`): add/remove/list routes, set macro knobs, evaluate, and import/export patch JSON |
| `splicy_gpu_shader` | Probe GPU capabilities, compile & load Vidvox ISF (`.fs`) shaders to WGSL via `naga`, build fused `EffectGraph` pipelines, and drive 3D SDF worlds |
| `splicy_timeline_audio` | Edit linear timeline sequences, StreamTube YouTube/URL imports & library sync (`streamtube.*`), transcripts, Lumetri grades, Moan `SXST` v1 stem round-trips, loudness normalization, and media exports |
| `splicy_run_command` | Low-level escape hatch to execute any registered Splicy engine command (`<namespace>.<action>`) with JSON parameters |

### MCP Resources (5)

| Resource URI | Contents |
|---|---|
| `splicy://session/state` | Active project, sequence summary, playhead/transport state, and undo journal status |
| `splicy://vj/deck` | Live VJ 8-layer deck state, A/B crossfader, BPM clock, active FX racks, and 3D SDF fractal parameters |
| `splicy://modulation/routes` | Current modulation routes, macro knob values, and live 6-band FFT audio bus levels |
| `splicy://commands/catalog` | Complete catalog of registered Splicy Studio Session commands and parameter schemas |
| `splicy://streamtube/library` | StreamTube YouTube/URL download bridge configuration, library sync status, and imported media items (`streamtube.status`) |

### MCP Prompts (4)

| Prompt | Workflow |
|---|---|
| `vj_build_live_set` | Guided prompt to assemble a BPM-synced multi-layer VJ deck, scene columns, and 3D SDF fractal visual theme |
| `vj_audio_reactive_patch` | Guided prompt to wire 6-band FFT audio analysis and LFOs through the Universal Modulation Matrix to VJ/shader targets |
| `nle_polish_and_master` | Guided prompt for end-to-end post-production: transcript cleanup, `/clean-up-audio`, `/even-levels`, `/color-look`, and export |
| `vj_to_vertical_shorts` | Guided prompt to record a live VJ performance onto the timeline and auto-cut beat-synced 9:16 vertical shorts |

## Smart Actions (18 Total)

Invoke via `skills.run` (`{"command": "/...", "args": {...}}`), the Command Palette, or `splicy_smart_action`. All actions are non-destructive and undoable.

### Linear NLE Smart Actions (11)

| Slash Command | Engine Command | What It Does |
|---|---|---|
| `/clean-up-audio` | `skills.cleanUpAudio` | Rumble HPF + DeHum + DeNoise + clarity blended with 20% original dry voice mix |
| `/even-levels` | `skills.evenLevels` | Two-pass BS.1770 loudness + dynamic leveler + true-peak ceiling (`-14 LUFS` default) |
| `/duck-music` | `skills.duckMusic` | Auto-tag dialogue/music tracks and generate smooth ducking keyframes |
| `/color-look` | `skills.colorLook` | Synthesize a `.cube` 3D LUT from a natural-language look prompt + auto Log/HDR tone map |
| `/brand-style` | `skills.brandStyleApply` | Save/list/apply reusable brand look + transition + audio + caption bundles |
| `/transitions` | `skills.applyTransitions` | Apply consistent dissolve, dip-to-black, push, wipe, iris, clock, or barn-door transitions |
| `/auto-multicam` | `skills.autoMulticam` | Active-speaker audio-energy multicam switching with hold time and hysteresis |
| `/beat-cut` | `skills.beatCut` | Detect music tempo/beats, place beat markers, and optionally cut video to the beat |
| `/vertical-shorts` | `skills.verticalShorts` | Create a 9:16 vertical short sequence (`1080×1920`) with smart scale-to-fill reframing |
| `/lip-sync` | `skills.lipSync` | Slip picture or sound by offset (or auto cross-correlation) without moving timeline cuts |
| `/import-url` | `streamtube.importUrl` | Download and import a YouTube or web video URL onto the NLE timeline with optional `inSec`/`outSec` trim, SponsorBlock markers, and `.srt` auto-transcripts |

### Hybrid VJ-NLE Smart Actions (7)

| Slash Command | What It Does |
|---|---|
| `/vj-build-set` | Auto-populates a live VJ clip matrix, column scenes, BPM clock, and blend/keying layout from project media or a vibe prompt |
| `/vj-record-to-timeline` | Captures live VJ clip triggers, crossfader moves, FX tweaks, and fractal morphs directly into editable NLE timeline clips and keyframes |
| `/vj-vibe-look` | Synthesizes a cohesive live stage aesthetic combining Lumetri color grade/LUT, Augmentation FX rack, and 3D SDF fractal preset from a natural-language vibe |
| `/vj-audio-react` | Wires the 6-band Live FFT Bus into the Universal Modulation Matrix to drive opacity, crossfader, FX intensity, and fractal morphs in real time |
| `/vj-stem-reactive` | Routes separated Moan audio stems (drums, bass, vocals, synth) to dedicated modulation targets for instrument-aware live visuals |
| `/vj-auto-shorts` | Extracts high-energy drop/peak segments from a recorded VJ performance and reframes them into beat-synced 9:16 vertical shorts |
| `/vj-import-url` | Downloads a YouTube or web video URL via StreamTube (with optional `inSec`/`outSec` trim) and loads it directly into a Live VJ clip pad |

## Engine Quick Reference

### GPU Compute & Shaders (`--gpu-info`)

- **Probe hardware**: `splicy-studio --gpu-info` prints JSON adapter capabilities (`wgpu` Metal / Vulkan / DirectX 12, or deterministic CPU/SexOS fallback).
- **Live ISF → WGSL (`naga`)**: Load Vidvox ISF (`.fs`) shaders via `vj.loadIsf`; `naga` compiles GLSL fragments to native WGSL compute shaders at runtime with automatic `INPUTS` uniform binding.
- **Single-Shader `EffectGraph` Fusion**: Chains color grades, RGB Split, LZX Colorize, CRT/VHS, Kaleidoscope, Pixelate, and Edge Glow nodes into one fused WGSL dispatch with zero intermediate VRAM round-trips.
- **HAP / BC1 / BC3 Playback**: Pure-Rust Snappy-decompressed HAP (`BC1`) and HAP Alpha (`BC3`) GPU texture upload for low-CPU high-resolution VJ loops.
- **6 Iconic 3D SDF Fractals** (`vj.setFractal`, `vj.fractalPrompt`, `vj.morphFractal`):
  - `mandelbulb` — Power `8 + bass * 2` spherical-folding Mandelbulb
  - `mandelbox` — Mandelbox Cathedral (box-fold + sphere-fold)
  - `kifs` — 3D KIFS Kaleidoscope space folding
  - `mengerSponge` — Infinite 3D Menger Sponge lattice
  - `apollonian` — Hyperbolic Apollonian / Kleinian gasket
  - `liquidTunnel` — Domain-repetition Liquid Chrome Tunnel (`smin` blending)

### Live FFT Audio Bus & Universal Modulation Matrix (`mod.*`)

- **6-Band Live FFT Bus**: `vj.feedAudioPcm` (`samples`, `sampleRate`, `timeSec`, `applyModulation`) analyzes real-time PCM into 6 frequency bands + RMS + beat pulse and evaluates active modulation routes in one step.
- **Modulation Matrix (`mod.*`)**:
  - `mod.addRoute` / `mod.removeRoute` / `mod.listRoutes` / `mod.clear` — Route audio bands, LFOs, or macro knobs to any VJ, FX, fractal, or mixer parameter with `scale`, `offset`, `min`, `max`, and `smoothing`.
  - `mod.setMacro` — Drive performance macro knobs (`index`, `value`).
  - `mod.evaluate` — Step the matrix for a given timestamp.
  - `mod.exportJson` / `mod.importJson` — Save and load reusable modulation patches.

### Live Clip Scratch & Loop Transport (`vj.*`)

- `vj.setLoop` (`layer`, `loopIn`, `loopOut`) — Set normalized loop region (`0.0..=1.0`).
- `vj.setTransport` (`layer`, `playMode`: `forward` | `reverse` | `pingPong`, `speed`) — Configure playback direction and speed multiplier.
- `vj.scratch` (`layer`, `position`) — Instant DJ-style scrubbing/scratching to normalized clip position.
- `vj.advanceTransport` (`layer`, `dtSecs`, `clipDurationSecs`) — Deterministic transport stepping.

### MIDI 1.0 & OSC 1.0 Control (`control.*`)

- `control.bind` / `control.unbind` / `control.clear` / `control.inspect` — Map any MIDI Note/CC/Pitch Bend or OSC address to any Splicy command with curve shaping (`linear`, `log`, `toggle`, `momentary`, `trigger`, `relativeEncoder`).
- `control.learnStart` / `control.learnCancel` — Interactive hardware MIDI/OSC Learn.
- `control.loadPreset` — Built-in profiles: `midi_keyboard_32`, `apc40_launchpad`, `touchosc_resolume`.
- `control.startOsc` / `control.stopOsc` / `control.pollOsc` / `control.setOscOut` / `control.sendOsc` — Bidirectional UDP OSC 1.0 (`:7000` default).
- `control.exportMap` / `control.importMap` — Portable controller mapping JSON.

### Moan Audio Stem Round-Trip (`moan.*`)

- `moan.exportStems` (`dir`, `target`: `youtube` | `broadcast` | `podcast`, `targetLufs`, `truePeakDb`) — Renders per-track WAV stems with `manifest.sxst` (`SXST` v1) and `moan_session.json`.
- `moan.relinkStems` (`dir`, `muteOriginals`) — Re-imports mastered stems aligned to the sequence in one undoable step.
- `moan.voiceCleanup` (`clips`, `preset`: `podcast_clean` | `broadcast_voice` | `noisy_room`, `originalMix`) — Applies Moan's Voice Cleanup chain natively inside Splicy Studio.

### StreamTube YouTube/URL Import (`streamtube.*`)

- `streamtube.importUrl` (`url`, optional `inSec`, `outSec`, `track`, `importSubtitles`, `sponsorBlock`) — Downloads a YouTube or web URL via StreamTube, trims on import (`inSec`/`outSec`), imports SponsorBlock timeline markers, and attaches `.srt` auto-transcripts. Also available via `/import-url`.
- `streamtube.importToVjPad` (`url`, `layer`, `pad`, optional `inSec`, `outSec`) — Downloads a URL via StreamTube and loads it directly into a Live VJ clip pad. Also available via `/vj-import-url`.
- `streamtube.syncLibrary` (`dir`) — Auto-syncs media and sidecar `.srt`/metadata files from StreamTube's local download folder into the Splicy project library.
- `streamtube.search` (`query`) — Searches synced and imported StreamTube library items by title, channel, or URL.
- `streamtube.setBridge` (`binaryPath` / `downloadDir` / `endpoint`) — Configures the StreamTube CLI/bridge path and default download folder.
- `streamtube.status` — Returns bridge configuration, sync state, and imported library summary (also exposed as MCP resource `splicy://streamtube/library`).
