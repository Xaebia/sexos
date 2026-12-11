# Stream Tube for SexOS

Stream Tube is a native Rust YouTube client for SexOS. It works entirely on the device: no Mac or other companion is needed. Silk draws the interface, and SexOS decodes, presents and plays the media in the watch view. The feature reference is the Apple Silicon branch of Stream Tube Desktop at `4866ef2ca57ae767c643a24439e626c93ba6e03d` ([upstream](https://github.com/Avaneesh-Inamdar/Stream-Tube-Desktop/tree/community/macos-apple-silicon)).

## Run

```text
run streamtube
run streamtube https://www.youtube.com/watch?v=aqz-KE-bpKQ
run streamtube rust programming
```

Stream Tube is also in Spotlight. It reaches the network on every launch path (Spotlight, the launcher, Files, `run`) when the executable is the one SexFiles is pinned to (see [Network grant](#network-grant)) and the person has not answered no for it. For a one-time test of another build, use `run +net streamtube`.

Use Enter or click a card to watch. Click the resolution in the watch toolbar to cycle the quality limit through 240p, 360p, 480p, 720p and 1080p (new settings start at 720p). By default the player fits frames within 960×540; turn on **High-resolution output** in Settings to fit up to 1920×1080 on a large window. While playing, Space pauses, Left and Right seek, Up and Down change volume, M mutes, C toggles English captions, brackets change speed, and F toggles full screen. Until Shell full screen for apps reaches master, F fills the app window (`src/window_mode.rs`). Ctrl+S saves to Watch later, Ctrl+B toggles Favorites, Ctrl+U follows the creator, Ctrl+D downloads to the app's data folder, Ctrl+T saves an English transcript, and Ctrl+F focuses search.

## What runs on the device

- **Search:** YouTube's compact search service, with further pages as you scroll (up to 400 results) and search suggestions.
- **Thumbnails:** YouTube's image host (`i.ytimg.com/vi/ID/mqdefault.jpg`).
- **Watch page:** video details, related videos, and Top or Newest comments from the watch-next service.
- **Following creators:** public upload feeds (all followed creators, newest first).
- **Extras:**
  - Return YouTube Dislike votes.
  - DeArrow titles.
  - SponsorBlock skips during playback, on the original timeline, so captions keep working.
  - English captions and transcripts from the player's caption track.
- **Playback:** YouTube's player API (`IOS_PRODUCER` client) gives signed H.264 and AAC sources within the quality limit. Both tracks are read from Googlevideo with HTTPS range requests and play on one clock. A muxed H.264/AAC source is the fallback.
  - Downloads run up to 6 MiB ahead.
  - If the network can't keep up, playback pauses with "Buffering..." until a few seconds are buffered again, instead of the picture drifting behind the sound.
- **Live broadcasts:** YouTube's HLS stream (MPEG-TS segments; needs FFmpeg archives with the `mpegts` demuxer, which `scripts/build_ffmpeg.sh` enables). Live chat (Top or all messages) is shown alongside.
- **Downloads:** picture and sound saved as `ID.v.mp4` and `ID.m4a`, played back together.

The shared parsing for player answers, captions and HLS lives in `crates/sex-youtube`, which Kaleidoscope's YouTube view also uses.

Not yet done: Google sign-in and account sync, posting to live chat, picture-in-picture, customizable captions, import/export. An older Mac companion protocol (`--bridge`) is still understood by the app but is no longer shipped or needed.

## Build

Build the FFmpeg archives with `scripts/build_ffmpeg.sh`, then:

```sh
SEXOS_FFMPEG=$PWD/target/ffmpeg apps/streamtube/build.sh $PWD
```

On a Mac, `scripts/build_ffmpeg.sh` also needs:

- Homebrew LLVM clang first on `PATH` (`/opt/homebrew/opt/llvm/bin`). Apple clang picks `ld64.lld`, which rejects `--unresolved-symbols`.
- GNU sed first on `PATH` (Homebrew `gnu-sed`, gnubin). BSD `sed -i` breaks the script.
- `MUSL_INCLUDE` set to the Homebrew musl-cross include directory.

The output is `target/streamtube/x86_64-sex-app/release/streamtube`, already passed through the loader's executable scan. To package it with a trusted publisher key:

```sh
sexpkg build /path/to/signing-key apps/streamtube/package.manifest streamtube.sexpkg \
  bin/streamtube=target/streamtube/x86_64-sex-app/release/streamtube
```

On the device, `pkg graft /path/to/streamtube.sexpkg`.

## Network grant

SexFiles grants Stream Tube the network only for one exact executable: the SHA-256 in `servers/sexfiles/build.rs`, or `SEXOS_STREAM_TUBE_SHA256` when SexFiles is built. A copied or USB-seeded replacement can't inherit the grant by name. An image that ships a new Stream Tube build sets that variable to the build's hash. Each decision is logged as `[files.streamtube.network]`.

## Tests

`cargo +stable test --manifest-path apps/streamtube/tests/native/Cargo.toml` runs the parser fixtures (search, suggestions, feeds, votes, transcripts, captions, SponsorBlock, DeArrow, chat, HLS). The ignored tests fetch live answers from YouTube.

### x17 results

- Image 358 (2026-12-06): Kaleidoscope's on-device YouTube view showed picture and real related thumbnails.
- Image 377: Stream Tube with no companion. The home feed loaded 43 results in 4.9 s, and Big Buck Bunny played at 60 fps (1800 frames in 30 s, worst lateness 42 ms). Close and reopen worked.
- Image 380: opened from Spotlight with network (`[files.streamtube.network] granted=1`).
