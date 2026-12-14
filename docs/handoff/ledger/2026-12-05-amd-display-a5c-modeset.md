# AMD eDP/HDMI modeset, link training and EDID modes (slice A5c, ASUS TUF A14)

Radeon 8060S (Strix Halo, DCN 3.5.1, 1002:1586). This slice writes the native modeset as
host-tested library code in `crates/sex-gpu-amd`. Every register, bit, value, table
layout, delay, retry count and ordering comes from Linux amdgpu at
007722b8211f7b34fdf21b1e6a9c32497633ea29, re-implemented in Rust. The guesses are named
below. Register code stays heap-free: `cargo build --no-default-features` is clean.

**Not wired into sexdisplay.** `TAKEOVER` is unchanged, and sexdisplay behaves the same on
every machine. The only sexdisplay change is one call-site argument (see "Bugs fixed"). The
modeset is meant to sit behind the A14-only, receipt-gated takeover path once the A14 has
booted and confirmed the unknowns listed below.

## What the slice does

- **`cmdtable.rs`**: builds the parameter blocks for the VBIOS command tables that DCN 3.5
  runs on the CPU, then runs them through `atom.rs`.
  - Transmitter control: crev 6 (32 bytes) and crev 7 (60 bytes).
  - Encoder setup: crev 5 (12 bytes).
  - Set pixel clock: crev 7 (16 bytes).
  - Any other crev returns `NeedsDmub`.
- **`dcn35.rs`**: register offsets and fields for DCN 3.5.1. Covers OTG, ODM (OPTC), OPP and
  DPG, DCCG (DTO, PIXEL_RATE_CNTL, SYMCLK, DPSTREAMCLK, pixel rate div), DIG FE/BE, DP and
  HDMI stream encoder, and HPD.
- **`training.rs`**: DPCD link training.
  - Reads caps, including the eDP ILR table.
  - `edp_decide_link_settings` and `decide`.
  - Clock recovery and channel equalization with swing/pre-emphasis adjust requests.
  - Transition to video idle.
  - Failures are named outcomes (`CrFailLane0`, and so on).
- **`edid.rs`**: finds the preferred detailed timing the way DRM does.
  - Base-block DTDs, plus DisplayID Type I and Type VII timings from a 0x70 extension.
    A 2560x1600@165 timing does not fit a base DTD (its limit is 655.35 MHz), so the A14
    panel's 165 Hz mode has to come from DisplayID.
  - Ordering follows `drm_mode_sort`: preferred first, then area, then refresh, then clock.
  - Bit depth is the panel's own 6 bpc, or otherwise amdgpu's `max_requested_bpc`
    default of 8.
- **`modeset.rs`**: the DCN 3.5 hardware sequencer.
  - `read_sink`
  - `teardown`: `dcn20_reset_back_end_for_pipe` for DP/eDP.
  - `enable`: `dce110_apply_single_controller_ctx_to_hw` plus `link_set_dpms_on`.
  - `set_mode`
  - `show_planes`
  - Failures return `Failed { step, why }`, where `step` names the Linux function.
- **EDID bytes**: read with the existing `aux::read_edid` (I2C-over-AUX, base block plus
  one extension).

## Provenance

| Behaviour | Linux file / function |
|---|---|
| Which hook DCN 3.5.1 uses for each step | `dcn351/dcn351_init.c` (`dcn32_disable_link_output`, `dcn32_unblank_stream`, `dce110_blank_stream`/`disable_stream`, `dcn20_enable_stream`, `dcn20_enable_stream_timing`, `dcn30_set_avmute`) |
| Transmitter parameter block, actions, HPD = source + 1, connector id, HPO byte (0xF4 for DP, 0xF6 otherwise) | `bios/command_table2.c` `transmitter_control_v1_6`/`v1_7`; `bios_parser2.c`; `atomfirmware.h` `dig_transmitter_control_ps_allocation_v1_6/v1_7` |
| eDP power, backlight and lane-set calls use SIGNAL_TYPE_NONE and connector 20 | `link/hwss/link_hwss_dio.c`, `dce110_hwseq.c` `dce110_edp_power_control`, `dce110_edp_backlight_control` |
| Encoder setup crev 5 (DP stream attributes, panel mode) | `command_table2.c` `encoder_control_digx_v1_5`; `dcn10_link_encoder.c` `dcn10_link_encoder_setup` |
| Set pixel clock crev 7 (HDMI) | `command_table2.c` `set_pixel_clock_v7`; `dce/dce_clock_source.c` `dcn31_program_pix_clk` |
| DP DTO PHASE/MODULO and the video-optimized rate table | `dcn35_dccg.c` `dccg35_set_dp_dto`; `dce_clock_source.c` `dcn3_program_pix_clk`, `video_optimized_pixel_rates` |
| Pixel rate div (k1/k2) and the dentist handshake | `dcn35_dccg.c` `dccg35_set_pixel_rate_div`, `dccg35_set_dtbclk_p_src`; `dcn35_hwseq.c` |
| `enable_dp_dig_pixel_rate_div_policy` and pixels per cycle | `dcn35_resource.c`, `dcn35_dio_stream_encoder.c` `enc35_stream_encoder_dp_set_stream_attribute`, `enc35_get_pixels_per_cycle` |
| SYMCLK SE enable/disable, OTG clock | `dcn35_dccg.c` `dccg35_enable_symclk_se`, `dccg35_disable_symclk_se`; `dcn35_optc.c` `optc35_enable_optc_clock` |
| ODM 2:1 combine, bypass and memory config | `dcn35_optc.c`/`dcn32_optc.c` `optc32_set_odm_combine`, `optc32_set_odm_bypass` |
| CRTC timing, VTG params, global sync | `dcn10_optc.c` `optc1_program_timing`, `optc1_program_global_sync`; `dcn20_hwseq.c` `dcn20_enable_stream_timing` |
| H timing div, OPP pipe clock, left edge | `dcn20_optc.c`, `dcn20_opp.c` `opp2_program_left_edge_extra_pixel`, `opp2_dpg_set_blank_color` |
| DPG black while planes are off | `dcn20_hwseq.c` `dcn20_blank_pixel_data`; `dcn20_opp.c` `opp2_set_disp_pattern_generator` |
| CRTC enable and disable (SEG0 rewrite, waits) | `dcn35_optc.c` `optc35_enable_crtc`, `optc35_disable_crtc` |
| Delay of one frame after CRTC enable | `dcn20_hwseq.c` `dcn20_enable_stream_timing` (frame time) |
| DRR off and static screen 0x20000, written twice | `dcn10_optc.c` `optc1_set_drr`, `optc1_set_static_screen_control`; `dce110_hwseq.c` `dce110_apply_single_controller_ctx_to_hw` |
| DIG → OTG, OUT_MUX = DIO | `dcn10_stream_encoder.c`, `dcn35_dio_stream_encoder.c`, `dcn20_hwseq.c` `dcn20_enable_stream` |
| DP stream attributes (MSA, pixel format, FIFO) | `dcn35_dio_stream_encoder.c` `enc35_stream_encoder_dp_set_stream_attribute`, `enc35_enable_fifo`/`disable_fifo`/`reset_fifo`, `enc314_*` |
| HDMI stream attributes (TMDS fields, GC, deep colour) | `dcn35_dio_stream_encoder.c` `enc35_stream_encoder_hdmi_set_stream_attribute`, `dcn30_set_avmute` |
| `link_set_dpms_on` ordering | `link/link_dpms.c` `link_set_dpms_on`, `enable_link`, `enable_link_dp`, `enable_link_hdmi` |
| Training retries (4 attempts; delays 100, 150, 200 ms) | `link/protocols/link_dp_training.c` `perform_link_training_with_retries` |
| CR/EQ loops, adjust requests, video idle | `link_dp_training_8b_10b.c`, `link_dp_training.c` `dp_transition_to_video_idle` |
| eDP link choice and ILR | `link/protocols/link_dp_capability.c` `edp_decide_link_settings`, `retrieve_link_cap`, `read_dp_device_vendor_id` (skipped) |
| eDP T12 (500 ms), T7, T9, HPD-ready wait (10 ms steps up to 300 ms) | `dce110_hwseq.c` `dce110_edp_power_control`, `dce110_edp_wait_for_hpd_ready`, `edp_receiver_ready_T7`/`T9` (`link_edp_panel_control.c`) |
| DP blank (DIS_DEFER 2, poll 10 µs × 20×501, STEER FIFO reset) and unblank | `dcn314_dio_stream_encoder.c`/`dcn10_stream_encoder.c` `enc1_stream_encoder_dp_blank`, `dcn32_unblank_stream` |
| Link teardown (DPCD 0x600 D3, disable output, eDP power) | `link_dpms.c` `link_set_dpms_off`, `disable_link_dp`; `dcn32_hwseq.c` `dcn32_disable_link_output` |
| DOWNSPREAD bit 7 fix after unblank | `link_dpms.c` `link_set_dpms_on` (`dp_set_fec_ready`/`MSA_TIMING_PAR_IGNORE` fix-up) |
| Default 8 bpc | `amdgpu_dm/amdgpu_dm_connector.c` `max_requested_bpc` default |
| Preferred mode, sort, DisplayID Type I/VII | `drm_edid.c` `drm_mode_displayid_detailed`, `drm_add_display_info`; `drm_modes.c` `drm_mode_sort` |

## Deviations

- **A failed eDP training stops the modeset.** DC enables the stream anyway. We disable
  the link, leave the head dark and return `Failed { "perform_link_training_with_retries",
  Training(..) }`. The display server can then fall back to the firmware framebuffer.
- **Panel power state is tracked in `Panel`**, because there is no DMUB or DC link object.
  That covers powered, backlight, the T12 wait and whether the power-off time is known.
  When the power-off time is not known, the full 500 ms T12 is waited, as Linux does when
  it has no timestamp.
- **dprefclk** is not taken from clk_mgr. Use `firmware_dprefclk_khz`, which reads the
  DTO MODULO firmware left behind, or have the caller supply it in `Clocks`.
- **Delays are time budgets** handled through the host's delay hook. There are no
  timestamps.
- **A command table that fails** (or needs DMUB) is fatal for the step and is reported.
  Some DC callers ignore BP_RESULT.
- **Linux quirk, kept on purpose**: DCN 3.5 HDMI writes TMDS_PIXEL_ENCODING and
  TMDS_COLOR_FORMAT using HDMI_CONTROL's masks, which land in DIG_FE_CNTL bits 12 and
  14:13. We write the same bits (`FE_CNTL_TMDS_*_AS_LINUX`), so hardware sees what it sees
  under Linux.

## Guesses

- **`set_drr_and_clear_adjust_pending`** is assumed to do only `tg->funcs->set_drr` in
  this path, with DRR off.
- **Everything else** in this slice comes from Linux. There are no magic numbers without a
  source.

## Skips

Not written in this slice:

- **Pipe front end**: HUBP, DPP and MPC plane programming. MPC rate control is skipped
  because the segment 3 base on DCN 3.5.1 is not known.
- **Output formatting**: FMT and dynamic expansion. Planes stay on DPG black until
  `show_planes`.
- **HDMI extras**: info frames and audio, SCDC (HDMI 2.0 scrambling), and HDMI teardown
  (`teardown` refuses HDMI with "link_set_dpms_off" Unsupported).
- **Link features**: DSC and FEC, ASSR, and the sink and branch OUI.
- **Clock management**: clk_mgr and `notify_link_rate_change`.
- **DMUB**: LVTMA and the DMUB-run tables.
- **HDMI DDC** over DC_I2C. HDMI EDID is not read in this slice.

## Unknown until the A14 boots

- **Command table revisions.** We need the real crevs of the transmitter, encoder and
  pixel-clock tables. If the A14 VBIOS has crevs that need DMUB, the modeset refuses with
  `NeedsDmub` and the slice needs DMUB.
- **dprefclk** and the DTO MODULO that firmware leaves.
- **Segment bases.** Those for MPC rate control, and the OPP instances a 2:1 ODM pipe gets
  on this SKU.
- **Panel features.** Whether the panel needs DSC at 165 Hz, whether its DisplayID 165 Hz
  timing is marked preferred, and whether it offers ILR.
- **HDMI global sync** values (VSTARTUP and friends) come from DML in Linux. They are
  supplied by the caller (`read_global_sync` reads what firmware left).

## What remains

- HDMI audio and info frames.
- PSR (needs DMUB).
- MST.
- eDP backlight (A6).
- Wiring into sexdisplay behind the A14 receipt gate.

## Bugs fixed in earlier code

- **`vbios::Connector::from_object` and `vbios::transmitter`** used the wrong object ids.
  Fixed to follow `ObjectID.h`: connectors eDP 0x14, HDMI 0x0C, DP 0x13, USB-C 0x17;
  encoders UNIPHY 0x1E/0x20/0x21/0x25.
  - This changes sexdisplay's A4 connector-kind receipts on every AMD machine.
  - It also changes which ports get AUX-probed (sexdisplay's `p.connector !=
    Connector::DisplayPort` check).
- **`refresh::stream_pixel_khz`** ignored DCN 3.5's two pixels per cycle under the DIG
  pixel-rate-div policy. It now follows `dc_validate_boot_timing`. sexdisplay passes
  `&asic`, which is the one-line change in `servers/sexdisplay/src/amd.rs`.

## Tests

`scripts/kms_host_gate.sh` picks these up through its `tests/*.rs` glob.

| File | Tests | What it covers |
|---|---|---|
| `tests/cmdtable.rs` | 6 | Table layouts and crev dispatch |
| `tests/training.rs` | 6 | Caps and ILR; cooperative sink; wants-swing retry; dead sink → `CrFailLane0` |
| `tests/edid.rs` | 4 | 165 Hz from DisplayID Type VII; base-only 60 Hz cross-checked with `sex_kms`; non-preferred extension; broken EDIDs |
| `tests/modeset.rs` | 8 | Below |
| `tests/refresh.rs`, `tests/wiring.rs` | – | Updated for the two fixes above |

The `tests/modeset.rs` cases:

- eDP 2560x1600@165 with ODM 2:1: full register and transmitter-sequence checks;
- `show_planes`;
- a sink that asks for more swing;
- a dead sink, reported as a named step after 4 attempts;
- silent AUX, reported as `retrieve_link_cap`;
- HDMI 1920x1080@60;
- HDMI teardown refused;
- the rate tables and policies.

`tests/common/mod.rs` provides three simulations shared by these tests:

- a scripted VBIOS;
- a DCN register model with read-only status bits and a write log;
- a DPCD sink.
