// SPDX-License-Identifier: GPL-3.0-only
//! `score [boot|mem|idle|power|frame|syscalls|launch NAME TAG|all]`: the x17 scoreboard's numbers, one
//! machine-readable `score KIND key=value ...` line each, for `tools/bench/x17/run_sexos.py`
//! (which drives this over the tether) and for the person reading along.
//!
//! - boot: power-on to the first painted desktop frame, from the TSC (which counts from
//!   reset): `[boot.kernel_entry] tsc=` and Display's `[boot.desktop.shown] tsc=`. Linux's
//!   counterpart is `systemd-analyze` firmware + loader + kernel + userspace.
//! - mem: physical memory still free (kernel frames), kernel heap, program pool in use.
//! - idle: share of all cores idle over two seconds (`SYS_STATS OP_OVERVIEW`).
//! - power: synchronized window (`score power [seconds] [video]`) sampling ACPI
//!   `_BST` (`[sexacpi.battery.rate]`), Intel/AMD RAPL pkg energy (`power::rapl`),
//!   brightness %, dGPU state, Wi-Fi PS state, and CPU EPP profile.
//! - launch NAME TAG: asks the Shell to run NAME and times, by the TSC, until a log line
//!   holding TAG appears (Jot's `[jot.ready]` = its first window is up).
//!
//! Scratch lives on the stack only (Spindle runs with a bounded memory budget).

use crate::Scrollback;
use sex_pdx::crash_log as log;
use sex_pdx::{mesh_stats, system_stats};

struct Text {
    buf: [u8; 160],
    len: usize,
}
impl core::fmt::Write for Text {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let take = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}
macro_rules! say { ($sb:expr, $($arg:tt)*) => {{
    let mut t = Text { buf: [0; 160], len: 0 };
    let _ = core::fmt::Write::write_fmt(&mut t, format_args!($($arg)*));
    if t.len <= 110 {
        $sb.push(&t.buf[..t.len]);
    } else {
        let split = t.buf[..110].iter().rposition(|&b| b == b' ').unwrap_or(110);
        $sb.push(&t.buf[..split]);
        let rest = if split < t.len && t.buf[split] == b' ' { split + 1 } else { split };
        if rest < t.len { $sb.push(&t.buf[rest..t.len]); }
    }
    sex_pdx::serial_record!("[spindle.score.line] {}", core::str::from_utf8(&t.buf[..t.len]).unwrap_or("?"));
}}}

#[inline]
fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// The number after `key=` in `line`.
pub fn field(line: &[u8], key: &[u8]) -> Option<u64> {
    let at = line.windows(key.len()).position(|w| w == key)? + key.len();
    let digits = line[at..].iter().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 { return None; }
    line[at..at + digits].iter().try_fold(0u64, |v, b| v.checked_mul(10)?.checked_add((b - b'0') as u64))
}

/// `key=` of the newest log line holding `tag` (head and tail of the boot log).
fn newest(tag: &[u8], key: &[u8]) -> Option<u64> {
    let mut found = None;
    let _ = crate::hw_command::walk(|line| { if let Some(v) = field(line, key) { found = Some(v); } }, crate::hw_command::Pick::Matching(tag));
    found
}

pub fn ms(cycles: u64, khz: u64) -> u64 { if khz == 0 { 0 } else { cycles / khz } }

fn query_tantalize_stats() -> Option<(u16, u16, u16, bool)> {
    const OP_TANTALIZE_STATS: u64 = 0x5008;
    const TANTALIZE_REPLY_TAG: u64 = 0x544E;
    let first = sex_pdx::ipc_recv::pdx_call_recv(sex_pdx::SLOT_SHELL, OP_TANTALIZE_STATS, 0, 0, 0).ok()?;
    let deadline = sex_pdx::get_ticks().saturating_add(40);
    let mut cur = first;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == sex_pdx::shell_ready::SHELL_PD_ID && ((m.arg0 >> 49) & 0x7FFF) == TANTALIZE_REPLY_TAG {
                let shown = ((m.arg0 >> 48) & 1) != 0;
                let pre = ((m.arg0 >> 32) & 0xFFFF) as u16;
                let ess = ((m.arg0 >> 16) & 0xFFFF) as u16;
                let post = (m.arg0 & 0xFFFF) as u16;
                return Some((pre, ess, post, shown));
            }
        }
        if sex_pdx::get_ticks() > deadline { break; }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() { let _ = sex_pdx::sys_wait_self_ticks(2); }
    }
    None
}

fn boot(khz: u64, sb: &mut Scrollback) {
    let entry = newest(b"[boot.kernel_entry]", b"tsc=");
    let shown = newest(b"[boot.desktop.shown]", b"tsc=");
    match (entry, shown) {
        (Some(e), Some(s)) => say!(sb, "score boot firmware_ms={} kernel_to_desktop_ms={} desktop_ms={} tsc_mhz={}",
            ms(e, khz), ms(s.saturating_sub(e), khz), ms(s, khz), khz / 1000),
        (Some(e), None) => say!(sb, "score boot firmware_ms={} desktop_ms=unknown tsc_mhz={}", ms(e, khz), khz / 1000),
        _ => say!(sb, "score boot unknown (no [boot.kernel_entry] in the log)"),
    }
    if let Some((pre, ess, post, desktop_shown)) = query_tantalize_stats() {
        say!(sb, "score boot tantalize pre={} ess={} post={} desktop_shown={}", pre, ess, post, desktop_shown as u8);
    }
}

fn mem(sb: &mut Scrollback) {
    let kern = system_stats::kernel().unwrap_or_default();
    let pool = mesh_stats::memory().unwrap_or_default();
    say!(sb, "score mem free_mib={} kernel_heap_kib={} programs_mib={} programs_peak_mib={}",
        (kern.free_frames * 4096) >> 20, kern.heap_used >> 10, (pool.lent_pages * 4096) >> 20, (pool.peak_pages * 4096) >> 20);
}

fn idle(sb: &mut Scrollback) {
    let Some(a) = system_stats::overview() else { say!(sb, "score idle unknown"); return };
    let w0 = system_stats::idle_wakeups();
    let t0 = sex_pdx::get_ticks();
    while sex_pdx::get_ticks() < t0 + 2_000 { sex_pdx::sys_yield(); }
    let Some(b) = system_stats::overview() else { say!(sb, "score idle unknown"); return };
    let w1 = system_stats::idle_wakeups();
    let dt_ms = sex_pdx::get_ticks().saturating_sub(t0).max(1);
    let span = b.tsc.saturating_sub(a.tsc).saturating_mul(b.cores.max(1));
    let idle = b.idle_cycles.saturating_sub(a.idle_cycles);
    let pct_x10 = if span == 0 { 0 } else { idle.saturating_mul(1000) / span };
    let mut wbuf = Text { buf: [0; 160], len: 0 };
    let wps = fmt_opt(match (w0, w1) {
        (Some(x), Some(y)) => Some(y.entries.saturating_sub(x.entries).saturating_mul(1000) / dt_ms),
        _ => None,
    }, &mut wbuf);
    say!(sb, "score idle pct_x10={} cores={} over_ms={} wakeups_per_s={}", pct_x10.min(1000), b.cores, dt_ms, wps);
}

fn parse_power_args(args: &[u8]) -> (u64, bool) {
    let mut secs: Option<u64> = None;
    let mut video = false;
    for w in args.split(|b| *b == b' ').filter(|w| !w.is_empty()) {
        if w.eq_ignore_ascii_case(b"video") {
            video = true;
        } else if w.eq_ignore_ascii_case(b"idle") {
            video = false;
        } else if let Some(n) = core::str::from_utf8(w).ok().and_then(|s| s.parse::<u64>().ok()) {
            secs = Some(n.min(600));
        }
    }
    let default_secs = if video { 10 } else { 5 };
    (secs.unwrap_or(default_secs), video)
}

fn epp_name(profile: Option<u8>) -> &'static str {
    match profile {
        Some(sex_pdx::power::PROFILE_PERFORMANCE) => "performance",
        Some(sex_pdx::power::PROFILE_BALANCED) => "balanced",
        Some(sex_pdx::power::PROFILE_SAVER) => "saver",
        _ => "unknown",
    }
}

fn detect_dgpu_state() -> &'static str {
    let mut state: Option<&'static str> = None;
    let _ = crate::hw_command::walk(|line| {
        if line.windows(10).any(|w| w == b"action=off") { state = Some("off"); }
        else if line.windows(9).any(|w| w == b"action=on") || line.windows(11).any(|w| w == b"action=keep") {
            state = Some("on");
        }
    }, crate::hw_command::Pick::Matching(b"[sexacpi.gpu]"));
    if let Some(s) = state { return s; }
    let mut d3 = false;
    let _ = crate::hw_command::walk(|_| { d3 = true; }, crate::hw_command::Pick::Matching(b"[gpu.d3cold]"));
    if d3 { "off" } else { "unknown" }
}

fn detect_wifi_ps_state() -> &'static str {
    use sex_pdx::wifi_status as ws;
    // Prefer an explicit driver PS log line if emitted (e.g. `[wifi.ps] mode=powersave|cam`).
    let mut logged_ps: Option<&'static str> = None;
    let _ = crate::hw_command::walk(|line| {
        if line.windows(14).any(|w| w == b"mode=powersave") || line.windows(8).any(|w| w == b"ps=sleep") {
            logged_ps = Some("powersave");
        } else if line.windows(8).any(|w| w == b"mode=cam") || line.windows(6).any(|w| w == b"ps=cam") {
            logged_ps = Some("cam");
        } else if line.windows(8).any(|w| w == b"mode=off") {
            logged_ps = Some("off");
        }
    }, crate::hw_command::Pick::Matching(b"[wifi.ps]"));
    if let Some(ps) = logged_ps { return ps; }

    if let Ok(first) = sex_pdx::ipc_recv::pdx_call_recv(sex_pdx::SLOT_NET, ws::OP, ws::STATE, 0, 0) {
        let deadline = sex_pdx::get_ticks().saturating_add(150);
        let mut cur = first;
        loop {
            if let Some(m) = cur {
                if m.type_id == 1 && m.caller_pd == crate::wifi_command::NET_PD && ws::is_reply(m.arg0) {
                    let st = ws::State::of(m.arg0);
                    return match st.phase {
                        ws::OFF => "off",
                        ws::NONE => "none",
                        ws::CONNECTED | ws::ASSOCIATED => "unknown(link-only)",
                        _ => "unknown(idle)",
                    };
                }
            }
            if sex_pdx::get_ticks() > deadline { break; }
            cur = sex_pdx::pdx_try_listen_raw(0);
            if cur.is_none() { let _ = sex_pdx::sys_wait_self_ticks(5); }
        }
    }
    let mut radio_off = false;
    let _ = crate::hw_command::walk(|line| {
        if line.windows(9).any(|w| w == b"enabled=0") { radio_off = true; }
        else if line.windows(9).any(|w| w == b"enabled=1") { radio_off = false; }
    }, crate::hw_command::Pick::Matching(b"[wifi.radio]"));
    if radio_off { return "off"; }
    let mut up = false;
    let _ = crate::hw_command::walk(|_| { up = true; }, crate::hw_command::Pick::Matching(b"[wifi.link.up]"));
    if up { "unknown(link-only)" } else { "unknown" }
}

/// Scans new bytes from `at` in `OP_LOG_TAIL`, invoking `on_line` for each complete line.
fn drain_log_lines(mut at: usize, carry: &mut [u8; 256], carry_len: &mut usize, on_line: &mut impl FnMut(&[u8])) -> usize {
    let mut chunk = [0u8; log::LOG_CHUNK];
    loop {
        let Some((n, written)) = log::log_at(at, &mut chunk) else { return at };
        if n == 0 {
            let oldest = written.saturating_sub(log::LOG_TAIL_BYTES);
            if written != 0 && at < oldest {
                *carry_len = 0;
                at = oldest;
                continue;
            }
            return at;
        }
        for &b in &chunk[..n] {
            if b == b'\n' {
                on_line(&carry[..*carry_len]);
                *carry_len = 0;
            } else if b != b'\r' && *carry_len < carry.len() {
                carry[*carry_len] = b;
                *carry_len += 1;
            }
        }
        at += n;
    }
}

fn fmt_opt(v: Option<u64>, buf: &mut Text) -> &str {
    buf.len = 0;
    match v {
        Some(n) => { let _ = core::fmt::Write::write_fmt(buf, format_args!("{}", n)); }
        None => { let _ = core::fmt::Write::write_str(buf, "na"); }
    }
    core::str::from_utf8(&buf.buf[..buf.len]).unwrap_or("na")
}

fn power_window(window_s: u64, is_video: bool, sb: &mut Scrollback) {
    let t0 = sex_pdx::get_ticks();
    let rapl0 = sex_pdx::power::rapl().ok();
    let wake0 = sex_pdx::system_stats::idle_wakeups();
    let mut log_at = log_end();
    let (mut carry, mut carry_len) = ([0u8; 256], 0usize);
    let mut mw = [0u64; 64];
    let (mut n, mut state, mut mwh) = (0usize, 0u64, 0u64);
    let mut collect = |line: &[u8]| {
        if line.windows(21).any(|w| w == b"[sexacpi.battery.rate]") {
            if let Some(v) = field(line, b"mw=") {
                mw[n % mw.len()] = v;
                n += 1;
                state = field(line, b"state=").unwrap_or(0);
                mwh = field(line, b"mwh=").unwrap_or(0);
            }
        }
    };
    if window_s > 0 {
        let deadline = t0.saturating_add(window_s * 1000);
        loop {
            log_at = drain_log_lines(log_at, &mut carry, &mut carry_len, &mut collect);
            let now = sex_pdx::get_ticks();
            if now >= deadline { break; }
            let rem = deadline.saturating_sub(now).clamp(1, 500);
            let _ = sex_pdx::sys_wait_self_ticks(rem);
        }
        let _ = drain_log_lines(log_at, &mut carry, &mut carry_len, &mut collect);
    }
    let t1 = sex_pdx::get_ticks();
    let rapl1 = sex_pdx::power::rapl().ok();
    let wake1 = sex_pdx::system_stats::idle_wakeups();
    let dt_ms = t1.saturating_sub(t0).max(1);
    let rapl_mw = match (rapl0, rapl1) {
        (Some((esu, raw0)), Some((_, raw1))) if window_s > 0 => {
            Some(sex_pdx::power::rapl_delta_uj(raw0, raw1, esu) / dt_ms)
        }
        _ => None,
    };
    let (wakeups_per_s, deep_c_pct) = match (wake0, wake1) {
        (Some(w0), Some(w1)) if window_s > 0 => {
            let d_ent = w1.entries.saturating_sub(w0.entries);
            let d_deep = w1.deep_entries.saturating_sub(w0.deep_entries);
            (Some(d_ent.saturating_mul(1000) / dt_ms), (d_ent > 0).then_some(d_deep.saturating_mul(100) / d_ent))
        }
        _ => (None, None),
    };

    let sensors = sex_pdx::power::sensors().ok();
    let on_ac = sensors.as_ref().and_then(|s| s.on_ac);
    if n == 0 && (window_s == 0 || (on_ac != Some(true) && window_s <= 6)) {
        let _ = crate::hw_command::walk(|line| {
            if let Some(v) = field(line, b"mw=") {
                mw[n % mw.len()] = v;
                n += 1;
                state = field(line, b"state=").unwrap_or(0);
                mwh = field(line, b"mwh=").unwrap_or(0);
            }
        }, crate::hw_command::Pick::Matching(b"[sexacpi.battery.rate]"));
    }

    let used = n.min(mw.len());
    let mean = if used > 0 { mw[..used].iter().sum::<u64>() / used as u64 } else { 0 };
    let on_bat = if used > 0 { (state & 1) as u8 } else { 0 };
    let bright = sensors.as_ref().and_then(|s| s.brightness).or_else(|| newest(b"[sexacpi.backlight.set]", b"bqc=").map(|v| v as u8));
    let dgpu = detect_dgpu_state();
    let wifi_ps = detect_wifi_ps_state();
    let epp = epp_name(sensors.as_ref().and_then(|s| s.profile));

    let (mut rapl_buf, mut bright_buf, mut wps_buf, mut dcp_buf) = (
        Text { buf: [0; 160], len: 0 }, Text { buf: [0; 160], len: 0 },
        Text { buf: [0; 160], len: 0 }, Text { buf: [0; 160], len: 0 },
    );
    let rapl_s = fmt_opt(rapl_mw, &mut rapl_buf);
    let bright_s = fmt_opt(bright.map(|b| b as u64), &mut bright_buf);
    let wps_s = fmt_opt(wakeups_per_s, &mut wps_buf);
    let dcp_s = fmt_opt(deep_c_pct, &mut dcp_buf);

    if is_video {
        say!(sb, "score power.video mw={} samples={} remaining_mwh={} on_battery={}", mean, used, mwh, on_bat);
        say!(sb, "[score.power.video] video_mw={} rapl_mw={} samples={} bright={} dgpu={} epp={}",
            mean, rapl_s, used, bright_s, dgpu, epp);
        say!(sb, "[score.power.wifi] wifi_ps={} wakeups_per_s={} deep_c_pct={}", wifi_ps, wps_s, dcp_s);
    } else {
        if used == 0 && rapl_mw.is_none() {
            say!(sb, "score power unknown (no battery readings; unplug AC for a minute)");
        } else {
            say!(sb, "score power mw={} samples={} remaining_mwh={} on_battery={}", mean, used, mwh, on_bat);
        }
        say!(sb, "[score.power] idle_mw={} rapl_mw={} samples={} bright={} dgpu={} epp={}",
            mean, rapl_s, used, bright_s, dgpu, epp);
        say!(sb, "[score.power.wifi] wifi_ps={} wakeups_per_s={} deep_c_pct={}", wifi_ps, wps_s, dcp_s);
    }
}

fn power(args: &[u8], sb: &mut Scrollback) {
    let (secs, is_video) = parse_power_args(args);
    power_window(secs, is_video, sb);
}

fn frame(sb: &mut Scrollback) {
    let mut last: Option<(u64, u64, u64, u64, u64, u64, u64)> = None;
    let _ = crate::hw_command::walk(|line| {
        if let Some(frames) = field(line, b"frames=") {
            last = Some((
                frames,
                field(line, b"hz=").unwrap_or(60),
                field(line, b"p50=").unwrap_or(0),
                field(line, b"p95=").unwrap_or(0),
                field(line, b"p99=").unwrap_or(0),
                field(line, b"max_ms=").unwrap_or(0),
                field(line, b"slow=").unwrap_or(0),
            ));
        }
    }, crate::hw_command::Pick::Matching(b"[display.frame.meter]"));
    match last {
        Some((frames, hz, p50, p95, p99, max_ms, slow)) => say!(
            sb,
            "score frame frames={} hz={} p50_ms={} p95_ms={} p99_ms={} max_ms={} slow={}",
            frames, hz, p50, p95, p99, max_ms, slow
        ),
        None => say!(sb, "score frame unknown (no [display.frame.meter] in the log yet)"),
    }
}

const MAX_TRACKED_DOMAINS: usize = 64;

struct SyscallSnapshot {
    ticks: u64,
    total: u64,
    rows: [(u32, u64); MAX_TRACKED_DOMAINS],
    len: usize,
}

static mut LAST_SYSCALLS: Option<SyscallSnapshot> = None;

fn snapshot_domain_syscalls() -> (u32, u64, [(u32, u64); MAX_TRACKED_DOMAINS], usize) {
    let mut domains = 0u32;
    let mut total = 0u64;
    let mut rows = [(0u32, 0u64); MAX_TRACKED_DOMAINS];
    let mut len = 0usize;
    let mut cur = 0u32;
    for _ in 0..256 {
        let Some(pd) = system_stats::next(cur) else { break };
        if let Some(d) = system_stats::domain(pd) {
            domains += 1;
            total = total.saturating_add(d.syscalls);
            if len < MAX_TRACKED_DOMAINS {
                rows[len] = (pd, d.syscalls);
                len += 1;
            }
        }
        cur = pd;
    }
    (domains, total, rows, len)
}

fn top_five_rates(prev: &[(u32, u64)], cur: &[(u32, u64)], dt_ms: u64) -> ([(u32, u64); 5], usize) {
    let mut top = [(0u32, 0u64); 5];
    let mut count = 0usize;
    let dt = dt_ms.max(1);
    for &(pd, after) in cur {
        let before = prev.iter().find(|&&(p, _)| p == pd).map_or(0, |&(_, v)| v);
        let rate = after.saturating_sub(before).saturating_mul(1_000) / dt;
        if rate == 0 { continue; }
        let mut pos = count;
        while pos > 0 && top[pos - 1].1 < rate {
            if pos < 5 { top[pos] = top[pos - 1]; }
            pos -= 1;
        }
        if pos < 5 {
            top[pos] = (pd, rate);
            if count < 5 { count += 1; }
        }
    }
    (top, count)
}

/// Measures a plain `total_syscalls` delta between consecutive `score syscalls` calls
/// (no internal wait loop that could spin when IPC is queued), plus the top-5 domains.
fn syscalls(sb: &mut Scrollback) {
    let now = sex_pdx::get_ticks();
    let (domains, total, rows, len) = snapshot_domain_syscalls();
    let prev = unsafe {
        core::ptr::replace(
            core::ptr::addr_of_mut!(LAST_SYSCALLS),
            Some(SyscallSnapshot { ticks: now, total, rows, len }),
        )
    };
    match prev {
        None => {
            say!(sb, "score syscalls domains={} dt_ms=0 syscalls_per_s=0 total_syscalls={} top5=baseline", domains, total);
        }
        Some(p) => {
            let dt_ms = now.saturating_sub(p.ticks).max(1);
            let rate = total.saturating_sub(p.total).saturating_mul(1_000) / dt_ms;
            let (top, n) = top_five_rates(&p.rows[..p.len], &rows[..len], dt_ms);
            let mut list = Text { buf: [0; 160], len: 0 };
            for i in 0..n {
                if i > 0 { let _ = core::fmt::Write::write_str(&mut list, ","); }
                let _ = core::fmt::Write::write_fmt(&mut list, format_args!("pd{}:{}", top[i].0, top[i].1));
            }
            let top_s = if n == 0 { "none" } else { core::str::from_utf8(&list.buf[..list.len]).unwrap_or("?") };
            say!(sb, "score syscalls domains={} dt_ms={} syscalls_per_s={} total_syscalls={} top5={}", domains, dt_ms, rate, total, top_s);
        }
    }
}

/// Bytes logged so far.
fn log_end() -> usize {
    let mut chunk = [0u8; log::LOG_CHUNK];
    for _ in 0..256 {
        if let Some((_, w)) = log::log_at(usize::MAX, &mut chunk) { if w != 0 { return w; } }
        sex_pdx::sys_yield();
    }
    0
}

/// Scans the log from `at` for `tag`; returns the new read position and whether it was seen.
fn seen_since(at: usize, tag: &[u8], carry: &mut [u8; 64], carry_len: &mut usize) -> (usize, bool) {
    let mut chunk = [0u8; log::LOG_CHUNK];
    let mut at = at;
    loop {
        let Some((n, _)) = log::log_at(at, &mut chunk) else { return (at, false) };
        if n == 0 { return (at, false); }
        // Look across the chunk border too: the last bytes of the previous chunk lead.
        let mut joined = [0u8; 64 + log::LOG_CHUNK];
        joined[..*carry_len].copy_from_slice(&carry[..*carry_len]);
        joined[*carry_len..*carry_len + n].copy_from_slice(&chunk[..n]);
        let all = &joined[..*carry_len + n];
        if all.windows(tag.len()).any(|w| w == tag) { return (at + n, true); }
        let keep = all.len().min(tag.len().saturating_sub(1)).min(carry.len());
        carry[..keep].copy_from_slice(&all[all.len() - keep..]);
        *carry_len = keep;
        at += n;
    }
}

fn launch(args: &[u8], khz: u64, sb: &mut Scrollback) {
    let mut words = args.splitn(2, |b| *b == b' ');
    let name = words.next().unwrap_or(&[]);
    let tag = words.next().unwrap_or(&[]);
    let Some(packed) = sex_pdx::program_store::pack_name(name) else { sb.push(b"Usage: score launch NAME TAG   (e.g. score launch jot [jot.ready])"); return };
    if tag.is_empty() || tag.len() > 64 { sb.push(b"Usage: score launch NAME TAG   (e.g. score launch jot [jot.ready])"); return; }
    let mut at = log_end();
    let (mut carry, mut carry_len) = ([0u8; 64], 0usize);
    let t0 = rdtsc();
    if sex_pdx::pdx_call_checked(sex_pdx::SLOT_SHELL, sex_pdx::program_store::OP_RUN, packed[0], packed[1], 0).is_err() {
        say!(sb, "score launch name={} failed=shell", core::str::from_utf8(name).unwrap_or("?"));
        return;
    }
    let start = sex_pdx::get_ticks();
    loop {
        let (next, hit) = seen_since(at, tag, &mut carry, &mut carry_len);
        at = next;
        if hit {
            let us = if khz == 0 { 0 } else { rdtsc().saturating_sub(t0).saturating_mul(1000) / khz };
            say!(sb, "score launch name={} us={} ms={}", core::str::from_utf8(name).unwrap_or("?"), us, us / 1000);
            return;
        }
        if sex_pdx::get_ticks() > start + 15_000 { break; }
        sex_pdx::sys_yield();
    }
    say!(sb, "score launch name={} timeout_ms=15000 (no {} in the log)", core::str::from_utf8(name).unwrap_or("?"), core::str::from_utf8(tag).unwrap_or("?"));
}

pub fn command(args: &[u8], sb: &mut Scrollback) {
    let (kind, rest) = match args.iter().position(|b| *b == b' ') {
        Some(i) => (&args[..i], &args[i + 1..]),
        None => (args, &[][..]),
    };
    match kind {
        b"boot" => boot(crate::sweep_command::calibrate_khz(), sb),
        b"mem" => mem(sb),
        b"idle" => idle(sb),
        b"power" => power(rest, sb),
        b"frame" => frame(sb),
        b"syscalls" => syscalls(sb),
        b"launch" => launch(rest, crate::sweep_command::calibrate_khz(), sb),
        b"" | b"all" => {
            let khz = crate::sweep_command::calibrate_khz();
            boot(khz, sb);
            mem(sb);
            idle(sb);
            power_window(0, false, sb);
            frame(sb);
            syscalls(sb);
        }
        _ => {
            sb.push(b"Usage: score [all|boot|mem|idle|power [SECS] [video]|frame|syscalls|launch NAME TAG]");
            sb.push(b"  the x17 scoreboard's numbers (tools/bench/x17), one 'score ...' line each");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn field_reads_the_number_after_its_key() {
        assert_eq!(field(b"[boot.kernel_entry] tsc=123456", b"tsc="), Some(123456));
        assert_eq!(field(b"[sexacpi.battery.rate] mw=9120 mwh=60000 state=1", b"mwh="), Some(60000));
        assert_eq!(field(b"[x] tsc=", b"tsc="), None);
        assert_eq!(field(b"[x] none", b"tsc="), None);
    }
    #[test]
    fn ms_divides_by_khz() {
        assert_eq!(ms(2_300_000_000, 2_300_000), 1000);
        assert_eq!(ms(5, 0), 0);
    }

    #[test]
    fn top_five_orders_domain_deltas() {
        let prev = [(1, 100), (2, 200), (3, 50), (4, 10), (5, 0), (6, 500)];
        let cur  = [(1, 10100), (2, 2200), (3, 50050), (4, 1010), (5, 30000), (6, 1500)];
        let (top, n) = top_five_rates(&prev, &cur, 10_000);
        assert_eq!(n, 5);
        assert_eq!(top, [(3, 5000), (5, 3000), (1, 1000), (2, 200), (4, 100)]);
    }

    #[test]
    fn parse_power_args_parses_seconds_and_mode() {
        assert_eq!(parse_power_args(b""), (5, false));
        assert_eq!(parse_power_args(b"30"), (30, false));
        assert_eq!(parse_power_args(b"video"), (10, true));
        assert_eq!(parse_power_args(b"video 45"), (45, true));
        assert_eq!(parse_power_args(b"60 video"), (60, true));
        assert_eq!(parse_power_args(b"9999"), (600, false));
    }
}
