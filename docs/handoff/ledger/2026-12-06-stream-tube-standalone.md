# Stream Tube on master, standalone (2026-12-06)

- apps/streamtube: the native YouTube app, now working with no Mac helper. Search goes
  through youtubei/v1/search with continuation paging and i.ytimg.com thumbnails;
  details, related videos, comments, captions, subscriptions (Atom feeds), live video
  (HLS to MPEG-TS), live chat, DeArrow and SponsorBlock, and downloads all have native
  paths. The Mac bridge scripts (bridge.py, services.py) are gone.
- crates/sex-youtube: shared no_std crate for the player answer, captions and HLS.
- scripts/build_ffmpeg.sh: the `mpegts` demuxer is built in (live video). The media CI
  job checks it is there and builds Stream Tube with apps/streamtube/build.sh.
- Playback: pauses and shows "Buffering..." when the download falls behind (300 ms
  starved; resumes with 2 MiB video and 256 KiB sound ahead).
- crates/sex-media: a download never loses a sample. FFmpeg's MP4 reader dropped the
  sample it was reading when the bytes had not arrived, which smeared the picture
  until the next key frame. bridge.c now reads a sample only once all of it is here
  (Source::have; sx_next answers 4 to wait), and starts over after probing that ran
  into missing bytes. Logs [media.lost] if one is lost anyway.
- Network: sexfiles grants the pinned Stream Tube build network from every launch path
  (Spotlight included) unless the person answered no; Shell passes Files' answer on.
  Default pin = the x17 build of 7d9ce8c9b; image builds set SEXOS_STREAM_TUBE_SHA256.
- Full screen: Shell's app full screen is not on master yet, so the player fills the
  app window instead (apps/streamtube/src/window_mode.rs).
- Spotlight lists Stream Tube.
- ABI change (named): the program store's `loaded` reply (sex-pdx program_store, OP 0x4E)
  gains bit 49, REPLY_NETWORK (`loaded_with_network`, `reply_network`). Files sets it for
  the pinned Stream Tube build; Shell then binds the network service to that run.
  spec/abi_inputs.sha256 re-pinned.
