// SPDX-License-Identifier: GPL-3.0-only
//! `score [boot|mem|idle|power|frame|syscalls|soak|launch NAME TAG|all]`: the x17 scoreboard's numbers, one
//! machine-readable `score KIND key=value ...` line each, for `tools/bench/x17/run_sexos.py`
//! (which drives this over the tether) and for the person reading along.
//!
//! - boot: power-on to the first painted desktop frame, from the TSC (which counts from
//!   reset): `[boot.kernel_entry] tsc=` and Display's `[boot.desktop.shown] tsc=`. Linux's
//!   counterpart is `systemd-analyze` firmware + loader + kernel + userspace.
//! - mem: physical memory still free (kernel frames), kernel heap, program pool in use.
//! - idle: share of all cores idle over two seconds (`SYS_STATS OP_OVERVIEW`).
//! - power: battery draw from ACPI `_BST` (`[sexacpi.battery.rate]`, logged every ~10 s on
//!   battery): the mean of the newest readings. On AC it says so; the number needs battery.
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

fn boot(khz: u64, sb: &mut Scrollback) {
    let entry = newest(b"[boot.kernel_entry]", b"tsc=");
    let shown = newest(b"[boot.desktop.shown]", b"tsc=");
    match (entry, shown) {
        (Some(e), Some(s)) => say!(sb, "score boot firmware_ms={} kernel_to_desktop_ms={} desktop_ms={} tsc_mhz={}",
            ms(e, khz), ms(s.saturating_sub(e), khz), ms(s, khz), khz / 1000),
        (Some(e), None) => say!(sb, "score boot firmware_ms={} desktop_ms=unknown tsc_mhz={}", ms(e, khz), khz / 1000),
        _ => say!(sb, "score boot unknown (no [boot.kernel_entry] in the log)"),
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
    let t0 = sex_pdx::get_ticks();
    while sex_pdx::get_ticks() < t0 + 2_000 { sex_pdx::sys_yield(); }
    let Some(b) = system_stats::overview() else { say!(sb, "score idle unknown"); return };
    let span = b.tsc.saturating_sub(a.tsc).saturating_mul(b.cores.max(1));
    let idle = b.idle_cycles.saturating_sub(a.idle_cycles);
    let pct_x10 = if span == 0 { 0 } else { idle.saturating_mul(1000) / span };
    say!(sb, "score idle pct_x10={} cores={} over_ms=2000", pct_x10.min(1000), b.cores);
}

fn power(sb: &mut Scrollback) {
    // The newest six readings (about a minute on battery).
    let mut mw = [0u64; 6];
    let (mut n, mut state, mut mwh) = (0usize, 0u64, 0u64);
    let _ = crate::hw_command::walk(|line| {
        if let Some(v) = field(line, b"mw=") {
            mw[n % mw.len()] = v;
            n += 1;
            state = field(line, b"state=").unwrap_or(0);
            mwh = field(line, b"mwh=").unwrap_or(0);
        }
    }, crate::hw_command::Pick::Matching(b"[sexacpi.battery.rate]"));
    if n == 0 { say!(sb, "score power unknown (no battery readings; unplug AC for a minute)"); return; }
    let used = n.min(mw.len());
    let mean = mw[..used].iter().sum::<u64>() / used as u64;
    // _BST state bit 0 = discharging: only then is the rate what the machine draws.
    say!(sb, "score power mw={} samples={} remaining_mwh={} on_battery={}", mean, used, mwh, (state & 1) as u8);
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

fn soak_domain_totals() -> (u32, u64, u64) {
    let mut domains = 0u32;
    let mut pd_mem_pages = 0u64;
    let mut handles = 0u64;
    let mut cur = 0u32;
    for _ in 0..256 {
        let Some(pd) = system_stats::next(cur) else { break };
        domains += 1;
        if let Some(d) = system_stats::domain(pd) {
            if d.pages != system_stats::UNKNOWN {
                pd_mem_pages = pd_mem_pages.saturating_add(d.pages);
            }
        }
        if let Some(org) = mesh_stats::organ(pd) {
            handles = handles.saturating_add(org.capabilities);
        }
        cur = pd;
    }
    (domains, pd_mem_pages, handles)
}

fn service_restart_total() -> u64 {
    let slots = [
        sex_pdx::SLOT_DISPLAY,
        sex_pdx::SLOT_STORAGE,
        sex_pdx::SLOT_SHELL,
        sex_pdx::SLOT_NET,
        sex_pdx::SLOT_BELL,
        sex_pdx::SLOT_LINEN,
    ];
    let mut total = 0u64;
    for slot in slots {
        if let Ok(state) = log::peer_state(slot) {
            total = total.saturating_add(state.epoch.saturating_sub(1));
        }
    }
    total
}

struct SoakValues {
    free_frames: u64,
    free_pages: u64,
    heap_kib: u64,
    heap_blocks: u64,
    lent_pages: u64,
    packed_pages: u64,
    store_pages: u64,
    domains: u32,
    pd_mem_pages: u64,
    handles: u64,
    open_fds: Option<u64>,
    restarts: u64,
    uptime_ms: u64,
}

fn format_soak_lines(v: &SoakValues) -> [Text; 4] {
    let mut lines = [
        Text { buf: [0; 160], len: 0 },
        Text { buf: [0; 160], len: 0 },
        Text { buf: [0; 160], len: 0 },
        Text { buf: [0; 160], len: 0 },
    ];
    let _ = core::fmt::Write::write_fmt(
        &mut lines[0],
        format_args!(
            "score soak free_frames={} free_pages={} heap_kib={} heap_blocks={}",
            v.free_frames, v.free_pages, v.heap_kib, v.heap_blocks
        ),
    );
    let _ = core::fmt::Write::write_fmt(
        &mut lines[1],
        format_args!(
            "score soak.pool lent_pages={} packed_pages={} store_pages={}",
            v.lent_pages, v.packed_pages, v.store_pages
        ),
    );
    let _ = core::fmt::Write::write_fmt(
        &mut lines[2],
        format_args!(
            "score soak.domains domains={} pd_mem_pages={} handles={}",
            v.domains, v.pd_mem_pages, v.handles
        ),
    );
    match v.open_fds {
        Some(fds) => {
            let _ = core::fmt::Write::write_fmt(
                &mut lines[3],
                format_args!(
                    "score soak.io open_fds={} restarts={} uptime_ms={}",
                    fds, v.restarts, v.uptime_ms
                ),
            );
        }
        None => {
            let _ = core::fmt::Write::write_fmt(
                &mut lines[3],
                format_args!(
                    "score soak.io open_fds=na restarts={} uptime_ms={}",
                    v.restarts, v.uptime_ms
                ),
            );
        }
    }
    lines
}

fn soak(sb: &mut Scrollback) {
    let kern = system_stats::kernel().unwrap_or_default();
    let ov = system_stats::overview().unwrap_or_default();
    let pool = mesh_stats::memory().unwrap_or_default();
    let (packed_pages, store_pages) = system_stats::packed(0).unwrap_or((0, 0));
    let (domains, pd_mem_pages, handles) = soak_domain_totals();
    let restarts = service_restart_total();
    let uptime_ms = sex_pdx::get_ticks();
    let open_fds = match sex_pdx::pdx_call_checked(
        sex_pdx::SLOT_STORAGE,
        sex_pdx::fs::OP_OPEN_FD_COUNT,
        0,
        0,
        0,
    ) {
        Ok(fds) if fds != sex_pdx::fs::OP_OPEN_FD_COUNT_DENIED => Some(fds),
        _ => None,
    };
    let lines = format_soak_lines(&SoakValues {
        free_frames: kern.free_frames,
        free_pages: ov.free_pages,
        heap_kib: kern.heap_used >> 10,
        heap_blocks: kern.heap_blocks,
        lent_pages: pool.lent_pages,
        packed_pages,
        store_pages,
        domains,
        pd_mem_pages,
        handles,
        open_fds,
        restarts,
        uptime_ms,
    });
    for line in &lines {
        let s = core::str::from_utf8(&line.buf[..line.len]).unwrap_or("?");
        say!(sb, "{}", s);
    }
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
        b"power" => power(sb),
        b"frame" => frame(sb),
        b"syscalls" => syscalls(sb),
        b"soak" | b"leak" => soak(sb),
        b"launch" => launch(rest, crate::sweep_command::calibrate_khz(), sb),
        b"" | b"all" => {
            let khz = crate::sweep_command::calibrate_khz();
            boot(khz, sb);
            mem(sb);
            idle(sb);
            power(sb);
            frame(sb);
            syscalls(sb);
            soak(sb);
        }
        _ => {
            sb.push(b"Usage: score [all|boot|mem|idle|power|frame|syscalls|soak|launch NAME TAG]");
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
    fn soak_lines_stay_within_100_bytes_for_ten_digit_values() {
        let big = 9_999_999_999u64;
        let lines = format_soak_lines(&SoakValues {
            free_frames: big,
            free_pages: big,
            heap_kib: big,
            heap_blocks: big,
            lent_pages: big,
            packed_pages: big,
            store_pages: big,
            domains: u32::MAX,
            pd_mem_pages: big,
            handles: big,
            open_fds: Some(big),
            restarts: big,
            uptime_ms: big,
        });
        for line in &lines {
            assert!(line.len <= 100, "line length {} > 100", line.len);
        }
    }
}
