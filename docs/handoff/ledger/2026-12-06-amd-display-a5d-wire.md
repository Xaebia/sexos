# AMD modeset wired into sexdisplay, pipe front end, DDC, HDMI info frames (slice A5d, ASUS TUF A14)

Radeon 8060S (Strix Halo, DCN 3.5.1, 1002:1586). This slice is stacked on A5c (PR #1162,
`claude/a14-display-a5`). Every register, field, value, order and timeout comes from Linux
amdgpu at 007722b8211f7b34fdf21b1e6a9c32497633ea29, re-implemented in Rust (no copied C, no
copied comments). The guesses are G1..G5 below. Register code is heap-free:
`cargo build -p sex-gpu-amd --no-default-features` is clean, and nothing new uses `Vec`.

**Gated twice.** `servers/sexdisplay/src/amd.rs` has a new `const MODESET: bool = false`. It
only acts inside the existing `TAKEOVER` path, which is also `false`. With both gates off,
sexdisplay behaves as before. The one visible difference: an HDMI sink's receipt line now says
`edid=ddc_gated_by_modeset` where it used to say `edid=later_dc_i2c`. No kernel change, and
`main.rs` is untouched. The hotplug hook reaches `crate::AMD` from `amd.rs`.

## What the slice does

### `pipe.rs`: one pipe's front end

This is `dcn20_program_pipe` for a newly enabled pipe, using the `dcn351_init.c` hooks.

**Plane enable and DPP clock**
- `dcn35_enable_plane`:
  - `hubp2_clk_cntl`;
  - `hubp35_init`, which is `hubp3_init` (HUBPREQ_DEBUG bit 26, TTU on) plus `hubp35_set_fgcg`;
  - `dpp35_dppclk_control`;
  - `opp1_pipe_clock_control`.
- `dccg35_update_dpp_dto`: root gate off, 10 µs, DTO phase and modulo, DPPCLKn_EN, 10 µs.

**HUBP setup**
- `hubp1_vtg_sel`.
- `hubp3_setup`:
  - `hubp2_vready_at_or_After_vsync`: HUBPREQ_DEBUG_DB bit 8, then the VREADY test with
    unsigned arithmetic, as in C;
  - `hubp21_program_requestor`;
  - `hubp2_program_deadline` plus the DMDATA line of `hubp3_program_deadline`.
- `hubp31_set_unbounded_requesting`, including CURSOR_REQ_MODE.
- `hubp2_setup_interdependent`.

**DPP format and colour**
- `dpp3_cnv_setup` for ARGB8888. The write order is FORMAT_CONTROL set, seven single-field
  updates, CNVC_SURFACE_PIXEL_FORMAT, ALPHA_EN, PRE_DEALPHA/REALPHA, then the post-CSC
  bypass.
- `dpp35_program_bias_and_scale_fcnv`, not valid: bias 0, scale 0x1F000.

**MPC**
- `dcn20_update_mpcc` → `mpc1_insert_plane` (bottom of an empty tree):
  1. BOT_SEL 0xF;
  2. MODE TOP_LAYER_ONLY (2);
  3. TOP_SEL, OPP_ID, UPDATE_LOCK_SEL;
  4. MPC_OUT mux;
  5. `mpc2_update_blending`: global alpha (2), 0xFF/0xFF, BG 4 bpc, gains 0x1F000;
  6. `dcn10_update_visual_confirm_color` → `mpc1_set_bg_color` (0).

**Scaler and viewport**
- `dpp1_dscl_set_scaler_manual_scale` at 1:1 (444 bypass):
  - LUT power on (wait 1 µs × 5);
  - autocal, boundary, recout, MPC size, mode, LB format, LB memory with 31 partitions.
- `min_set_viewport`: primary, secondary and both chroma registers.

**Gamut and output CSC**
- `dcn30_program_gamut_remap`: DPP and MPCC remap in bypass.
- `dcn20_program_output_csc`:
  - `mpc3_power_on_ogam_lut`, waiting 10 µs × 10;
  - `mpc3_set_ocsc_default` (COEF_A), with the sRGB or sRGB-limited matrix.

**Surface**
- `hubp35_program_surface_config`, in this order:
  1. DCC off;
  2. tiling;
  3. pitch − 1;
  4. rotation 0;
  5. crossbar 1/2/3;
  6. format 8.
- `hubp3_program_surface_flip_and_addr`.
- `hubp2_set_blank(false)`.

**After `update_dchubp_dpp`**
- `dcn10_set_hdr_multiplier`: 0x1F000.
- `dcn32_set_input_transfer_func`:
  - pre-degamma off;
  - `dpp3_program_gamcor_lut(NULL)`;
  - `dcn32_set_mcm_luts`: 1D LUT off plus MCM_MEM_PWR_CTRL 0, shaper off, 3D LUT bypass with
    MOVABLE_CM_LOCATION 0.
- `dcn32_set_output_transfer_func` (no regamma): OGAM off.
- `opp1_set_dyn_expansion`: off; then on for HDMI and DP, mode 1 at 8 bpc, mode 0 at 10/12 bpc.

### `ddc.rs`: I2C on a DDC line through DC_I2C

This follows `dce_i2c_hw.c` as `dcn2_i2c_hw_construct` sets it up: setup limit 3, 538-byte
buffer, send-reset length 9, keep-power-up 1, I2C memory low power on, 100 kHz.

**Acquire**
- `is_engine_available`.
- `dal_ddc_open`:
  - `store_registers` and hardware mode for the data pin, then the clock pin;
  - hw_ddc `set_config` for I2C: pull-downs, AUX pad mode off (2 ms first if an EN bit was
    stored), DDC_PADn_I2CMODE, AUXn_PAD_RXSEL.
- `setup_engine`:
  1. light-sleep off, then wait;
  2. CLK_EN;
  3. arbitration;
  4. `set_speed`;
  5. CONTROL;
  6. SETUP;
  7. NO_QUEUED_SW_GO.

**Submit**
- `dce_i2c_submit_command_hw`: speed, then one payload per message (MOT on all but the last).
- `process_transaction` keeps amdgpu's `buffer_used_bytes` arithmetic exactly, including
  adding 0 after a write.
- Execution: `reset_hw_engine`, then `execute_transaction`.
- Completion: `get_transaction_timeout_hw` and a 1 µs poll.
- Read data: `process_channel_reply`.

**Release**
- `release_engine`, including `cntl_stuck_hw_workaround`.
- Light-sleep back on.
- `dal_ddc_close`: clock pin first.

**Callers**
- EDID: DRM's `drm_do_probe_ddc_edid`, with five tries and the segment pointer for blocks 2
  and up.
- SCDC:
  - `write_scdc_data`: `hdmi_frl_LTS_clear_Link_Setting`, `hdmi_frl_LTS_clear_Update_flag`,
    the sink/source version, then TMDS_CONFIG = 3 above 340 MHz, 1 for LTE_340 scrambling,
    else 0;
  - `read_scdc_data`: 0x20, then 0x21 and 0x40 when scrambling.

### `infoframe.rs`: HDMI caps and the AVI packet

- **Sink caps**, the parts of DRM's `drm_parse_cea_ext` that DC uses:
  - `is_hdmi` (HDMI VSDB);
  - SCDC present and LTE_340 scrambling (HF-VSDB, or HF-SCDB ext tag 0x79, byte 6);
  - VCDB QS;
  - HDMI 2 sink: SCDC, or a 4:2:0 VDB/CMDB.
- **VIC**: `drm_match_cea_mode` over a 15-mode subset. It compares timings and sync flags,
  and the clock in picoseconds against the nominal clock or, at refresh rates divisible by 6,
  against the 1000/1001 one. VICs above 64 are matched only for HDMI 2 sinks
  (`drm_mode_cea_vic`).
- **Limited range**: amdgpu's `rgb_output_is_limited_range` for Broadcast RGB auto, which is
  `is_hdmi && vic > 1`.
- **AVI**: `set_avi_info_frame` for RGB:
  - A0 = 1, B = 3, S = 2 (underscan);
  - R = 8, M = 0, C = 0;
  - ITC = 1, Q from QS and range;
  - VIC;
  - bars at 0 / v_total + 1 / 0 / h_total + 1;
  - version 3 when VIC ≥ 128;
  - DC's checksum.
- **VPG**:
  - `vpg31_poweron`;
  - `vpg3_update_generic_info_packet`: conflict wait 10 µs × 50, clear, index × 9, header
    dword, 8 body dwords, immediate update;
  - `enc3_stream_encoder_update_hdmi_info_packets`: DB disable, AFMT audio clock, then slots in
    the order AVI 0, HF-VSIF 5, gamut 2, vendor 1, SPD 3, HDR SMD 4, VTEM 6 (only AVI valid:
    send/cont 1, line 2).
  - The VPG instance is the DIG (`dcn351_stream_encoder_create`).

### `modeset.rs`: HDMI extras

`enable_with(ctx, req, sink, Option<&Hdmi>)`; `enable` is `enable_with(.., None)`, so the A5c
behaviour is unchanged.
- `link_set_dpms_on` pre: after the stream attributes, `vpg31_poweron` and
  `dcn31_update_info_frame`.
- `enable_link_hdmi`: `write_scdc_data`, then `setup_stream_encoder` and the TMDS PHY, then
  `read_scdc_data`.
- `dcn20_enable_stream`: `update_info_frame` again after `setup_stream_encoder`.
- `enc35_stream_encoder_hdmi_set_stream_attribute` gets its missing branch: scrambling below
  340 MHz when the sink asks (`LTE_340MCSC_SCRAMBLE`).

### `wire.rs`: the flow

- **`choose`**:
  - panel: DRM's preferred mode;
  - clone: a detailed mode of exactly the framebuffer size, else the preferred mode if it
    fits, else the largest mode that fits (the head shows the buffer's top-left).
- **`seamless`** (`dc_validate_boot_timing`): firmware's OTG already runs the timing, so the
  takeover keeps it.
- **`light`**:
  1. teardown (DP/eDP);
  2. `enable_with`;
  3. `front_end` under the OTG update lock: `dcn20_pipe_control_lock`, DPG off first as
     `dcn20_program_pipe` does, every ODM slice's pipe, unlock.
- **Helpers**:
  - `head_for`: DIG = the path's transmitter, as DC's stream-encoder choice prefers;
  - `free_pipe`: `acquire_first_free_pipe`, where pipe i = OTG i = OPP i = HUBP i;
  - `firmware_timing`, for a teardown;
  - `borrowed_sync` (G4).
- **`Mirror`**:
  - the clone head's pipes, flipped to the primary chain's front buffer under their OTG lock;
  - a bounded wait in `back()`;
  - `hubp2_set_blank_regs(true)` on unplug (wait for NO_OUTSTANDING_REQ, then blank with TTU
    on, as amdgpu does).

### sexdisplay (`amd.rs`, behind `MODESET`)

- `Host` for the register BAR, with Intel's `delay_us` shape.
- **At takeover, `panel_mode`** reads the panel EDID over AUX 0:
  - seamless boot when firmware already runs the preferred mode;
  - a modeset to the preferred mode when it has the buffers' size (firmware's timing is the
    teardown input, the eDP sink is read for training);
  - otherwise firmware's mode stays (`reason=size_differs`).
- **Hotplug of an HDMI sink, `clone_to`**:
  1. EDID over DDC;
  2. choose a mode;
  3. free pipe, refused if its DET is 0;
  4. head;
  5. CTA caps, VIC, AVI;
  6. template and sync from the panel's pipe and OTG;
  7. `wire::light`;
  8. the mirror is registered, so every `present()` also flips the clone head.
- **Unplug** blanks the clone pipes. A replug at the same timing re-runs the front end. A
  different timing is refused (`hdmi_teardown_not_written`).
- **DP/USB-C clone** is refused by name (`dp_clone_untested`), although the library flow
  handles DP (training, from A5c).
- **Second display shape**: sexdisplay's Intel path has a single pipe and no extend mode, so
  clone is the only shape the compositor can show today.

## Guesses

| # | What | Why it is needed | How to confirm on the A14 |
|---|------|------------------|---------------------------|
| G1 | The DLG/TTU/RQ registers (requestor, deadline, interdependent), DET_BUF_PLANE1_BASE, HUBP_UNBOUNDED_REQ_MODE and the ADDR_CONFIG fields are copied from the panel's firmware-programmed pipe (`pipe::Template`). | DML computes them in amdgpu, and DML is not ported. They depend on the timing, so they are only right when the new head's timing matches. For HDMI clone at another mode they are a best effort. | Underflow status (`ODM INPUT_GLOBAL_CONTROL.UNDERFLOW_OCCURRED_STATUS`) after a clone modeset; compare against amdgpu's DML values in a Linux dump for the same mode. |
| G2 | MPC segment-3 base = 0x9000 (`dcn35::SEG3_GUESS`). | It is the DCN 3.1 family's DCN_BASE[3] (yellow carp), whose segments 1 and 2 match the bases this crate already uses. Display has no IP discovery. The library takes the base as a parameter. | IP discovery on the A14 (`discovery.rs` can parse it once BOOT leases the table), or MPCC0_MPCC_TOP_SEL reading 0/0xF at that address. |
| G3 | The per-pipe DPP clock DTO is set to full rate (phase = modulo = 0xFF), which is `dccg35_update_dpp_dto` with the requested DPPCLK equal to the reference. | The request comes from DML/clk_mgr. | Read DPPCLKn_DTO_PARAM on the panel pipe that firmware set. |
| G4 | The OTG global sync (vready offset, vstartup, vupdate) for a new head is borrowed from the panel's OTG, with VSTARTUP clamped inside the new vertical blank. | DML again. | As G1. |
| G5 | 48 MHz crystal for the I2C prescaler. | Only used when firmware left MICROSECOND_TIME_BASE_DIV's divider at 0. With a nonzero divider, amdgpu's own formula uses the register. | The receipt can print MICROSECOND_TIME_BASE_DIV (expected nonzero). |

**Deviations (not guesses; differences in scope)**
- The VIC table is a 15-mode subset; other modes get VIC 0.
- AVI picture aspect is always "no data". DRM leaves a detailed timing's aspect at none; an
  SVD-derived mode would carry one.
- Not written:
  - `program_global_sync` / `set_vtg_params` in `dcn20_program_pipe`, because the back end has
    just programmed the same global sync;
  - DC's software I2C fallback when the engine is busy (we return `Busy`);
  - the I2C retimer/redriver writes of `enable_link_hdmi` (the A14 has none in its VBIOS
    paths);
  - DP info packets and VSC;
  - DET re-allocation (`hubbub35_program_det_size`), so a pipe without DET is refused.

## Unsure points

- **Whether GOP leaves unused HUBPs unblanked.** `free_pipe` counts a HUBP as busy only when it
  is unblanked, has an address and feeds a running OTG.
- **HUBP_UNBOUNDED_REQ_MODE with two heads.** DML turns unbounded requesting off when more than
  one pipe is active. Copying it from the single-head panel pipe (G1) may leave it on for the
  clone pipe.
- **SCDC/FRL clearing.** `hdmi_frl_LTS_clear_*` is compiled into this Linux tree; on kernels
  without FRL support those two reads are absent.
- **Clone tearing.** The clone head flips at its own vsync, and `back()` waits for both heads
  only within the bounded read budget, so the clone head may tear when its refresh differs from
  the panel's.

## Left

- Audio: azalia endpoint, ELD, the audio info frame, AFMT/APG programming
  (`dce_aud_az_configure`, `enc3_se_audio_setup`, `apg31_se_audio_setup`). Not researched
  enough to write without guessing.
- HDMI teardown (`link_set_dpms_off` for TMDS: SCDC reset, stop info packets, PHY off, the
  symclk workaround), and with it HDMI mode changes and replug at another mode.
- HDMI VSIF (4K VICs 93–95/98 and 3D), HF-VSIF/ALLM, SPD (FreeSync), HDR info frames.
- FMT: dither (`resource_build_bit_depth_reduction_params`: spatial dither at 8 bpc), clamping,
  `opp2_program_fmt`, `opp1_program_bit_depth_reduction`.
- DML: real DLG/TTU/RQ, DET sizes, DPPCLK/DISPCLK requests (clk_mgr), watermarks.
- Extend mode, which needs a second framebuffer and compositor support; MST.
- DSC and FEC; PSR and panel replay (need DMUB); ABM; A6 backlight; DRR on the external head.
- The DP clone path in sexdisplay (the library supports it; enable it once a DP sink has been
  tested).

## Tests (host)

- `tests/pipe.rs`: the whole front-end write sequence of a new pipe, register by register,
  with literal offsets: template read, DET refusal, identity OCSC for full-range eDP.
- `tests/ddc.rs`: a DC_I2C model (arbitration, index/data buffer, GO), checked as follows:
  - the exact write sequence of one EDID block read (open, setup, two payloads, reply,
    release, close);
  - the whole EDID with the segment pointer;
  - NAK and DMCU-owned refusal;
  - SCDC at 594 MHz and with LTE_340 scrambling.
- `tests/infoframe.rs`:
  - CTA caps, VIC (1000/1001 and HDMI 2 rules), limited range;
  - the AVI bytes and checksum for 1080p60;
  - the exact VPG / HDMI generic packet write sequence.
- `tests/wire.rs`:
  - clone mode choice;
  - an end-to-end HDMI clone head on the scripted VBIOS (AVI twice, front end under the OTG
    lock after the back end, DPG off, seamless check afterwards);
  - refusal before any write;
  - mirror flips and blank;
  - head and free-pipe assignment.

**Gates run**
- `bash scripts/kms_host_gate.sh`: PASS.
- The cross check (`cargo check --target x86_64-sex.json -Z build-std=core,alloc ... -p
  sexdisplay -p sex-kernel`): clean, with no warnings in the touched files.
- `python3 -m pytest -q scripts/tests -x -q -k "display or kms or amd"`: pass.
- No hash pins cover `amd.rs`, and `main.rs` is unchanged.
