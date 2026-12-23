// SPDX-License-Identifier: GPL-3.0-only
//! Direct3D 11 in a cell: a Windows program calls DXVK's d3d11.dll, DXVK calls Vulkan
//! through the bridge's vulkan-1.dll, and the test host's driver (lavapipe) draws.
//! DXVK's threads run on the cell's thread support; its window and registry calls go to
//! the cell's own USER32, GDI32 and ADVAPI32 (guest/win).
//! Needs Wine's PE DLLs (CROSSDRESS_WINE_DIR, scripts/fetch_wine_pe.sh), DXVK's DLLs
//! (CROSSDRESS_DXVK_DIR, scripts/fetch_dxvk.sh), clang, lld-link, the mingw-w64 Windows
//! headers and a Vulkan loader. SKIPs without them.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use sex_crossdress::cell::Cell;
use sex_crossdress::process::{Stop, VULKAN_CALLBACK, WINDOW_CALLBACK};
use sex_crossdress_vk::cell::CellMem;
use sex_crossdress_vk::Bridge;
use std::path::PathBuf;
use std::process::Command;

#[path = "../../sex-crossdress/tests/common/mod.rs"]
mod common;
mod support;
use common::native::{Native, NATIVE};
use support::skip;

/// `input`: (after how many asks, message, wParam, lParam), what the person at the host's
/// window does; `asks` counts the cell's USER32 asking for input.
struct Program { text: Vec<u8>, bridge: Bridge, vulkan: support::Host, t0: std::time::Instant, input: std::collections::VecDeque<(u32, u32, u64, u64)>, asks: u32, stubs: Vec<String>, live: bool, deadline: Option<std::time::Instant>, presents: u32, last: usize, counts: std::collections::BTreeMap<usize, u32>, recent: std::collections::VecDeque<usize>, sound: Option<(u64, u64)>, sound_rate: u64, again: bool, asked_again: bool, agains: u32, display_asks: u32 }

impl sex_crossdress::process::Host for Program {
    fn output(&mut self, _: u32, b: &[u8]) {
        if self.live { print!("{}", String::from_utf8_lossy(b)); }
        self.text.extend_from_slice(b);
    }
    // A game run ends after its time.
    fn keep_going(&mut self) -> bool { self.deadline.is_none_or(|d| std::time::Instant::now() < d) }
    // DXVK's threads sleep and wait with timeouts: the real clock.
    fn now_ms(&mut self) -> u64 { self.t0.elapsed().as_millis() as u64 }
    fn sleep(&mut self, ms: u32) { std::thread::sleep(std::time::Duration::from_millis(ms as u64)); }
    fn callback_again(&mut self) -> Option<u32> { self.bridge.retry_ms.take().or_else(|| core::mem::take(&mut self.again).then_some(1)) }
    fn long_wait(&mut self, w: sex_crossdress::threads::LongWait) {
        if self.live && std::env::var_os("CROSSDRESS_TEST_WAITS").is_some() { println!("[vk.wait] thread={:#x} kind={} object={} asked={:?} ms={} status={:#x} presents={} at {} ms", w.thread, w.kind, w.object, w.asked, w.ms, w.status, self.presents, self.t0.elapsed().as_millis()); }
    }
    fn callback(&mut self, n: u32, args: [u64; 4], cell: &mut Cell) -> u64 {
        if n == WINDOW_CALLBACK {
            if args[0] == 4 {
                // A stub of the cell's own DLLs names itself, once per name.
                let mut name = [0u8; 96];
                let n = (0..96).take_while(|&i| cell.read_user(args[1] + i as u64, &mut name[i..i + 1]).is_some() && name[i] != 0).count();
                self.stubs.push(String::from_utf8_lossy(&name[..n]).into_owned());
                if self.live { println!("[vk.stub] {} at {} ms", self.stubs.last().unwrap(), self.t0.elapsed().as_millis()); }
                return 0;
            }
            if args[0] == 6 {
                // A window call the cell's user32 reports (see `trace` in user32.c).
                let mut name = [0u8; 32];
                let n = (0..32).take_while(|&i| cell.read_user(args[1] + i as u64, &mut name[i..i + 1]).is_some() && name[i] != 0).count();
                if self.live { println!("[vk.win] {} hwnd={:#x} a={} b={} c={} d={:#x} presents={} at {} ms", String::from_utf8_lossy(&name[..n]), args[2] >> 32, args[2] as u32 as i32, (args[3] >> 48) as u16 as i16, (args[3] >> 32) as u16 as i16, args[3] as u32, self.presents, self.t0.elapsed().as_millis()); }
                return 0;
            }
            if args[0] == 3 {
                // Every other ask for the display size is made twice: lavapipe never makes a
                // Vulkan wait come back early, so this is what tests a host call made again.
                self.asked_again = !self.asked_again;
                if self.asked_again { self.again = true; self.agains += 1; }
                // CROSSDRESS_TEST_DISPLAY=WxH: the size the first ask gets; later asks
                // get the surface's size (see support).
                let size = |name: &str| std::env::var(name).ok().and_then(|v| { let (w, h) = v.split_once('x')?; Some((w.parse::<u64>().ok()?, h.parse::<u64>().ok()?)) });
                self.display_asks += 1;
                let (w, h) = (if self.display_asks <= std::env::var("CROSSDRESS_TEST_DISPLAY_ASKS").ok().and_then(|v| v.parse().ok()).unwrap_or(1) { size("CROSSDRESS_TEST_DISPLAY") } else { None }).or(size("CROSSDRESS_TEST_SURFACE")).unwrap_or((1280, 720));
                return w << 32 | h << 16 | 60;
            }
            // Sound: the test takes frames at the pace a sound card would, and counts them.
            if args[0] == 5 {
                let mut b = [0u8; 4];
                if args[2] == 0 || cell.read_user(args[1] + (args[2].min(1024) - 1) * 4, &mut b).is_none() { return 0; }
                let (began, taken) = self.sound.get_or_insert((self.t0.elapsed().as_millis() as u64, 0));
                let due = (args[3] * (self.t0.elapsed().as_millis() as u64 - *began) / 1000 + 2048).saturating_sub(*taken);
                let n = args[2].min(1024).min(due);
                *taken += n;
                self.sound_rate = args[3];
                return n;
            }
            if args[0] != 1 { return 0; }
            self.asks += 1;
            let Some(&(after, message, wparam, lparam)) = self.input.front() else { return 0 };
            if self.asks < after { return 0; }
            self.input.pop_front();
            let mut m = [0u8; 24];
            m[0..4].copy_from_slice(&message.to_le_bytes());
            m[8..16].copy_from_slice(&wparam.to_le_bytes());
            m[16..24].copy_from_slice(&lparam.to_le_bytes());
            return cell.write_user(args[1], &m).is_some() as u64;
        }
        if n != VULKAN_CALLBACK { return 0; }
        self.last = args[0] as usize;
        *self.counts.entry(self.last).or_default() += 1;
        if self.recent.len() == 40 { self.recent.pop_front(); }
        self.recent.push_back(self.last);
        if sex_crossdress_vk::tables::COMMANDS.get(self.last).is_some_and(|c| c.name == "vkQueuePresentKHR\0") {
            self.presents += 1;
            if self.live && self.presents % 10 == 1 { println!("[vk.game] present {} at {} ms, {} Vulkan calls", self.presents, self.t0.elapsed().as_millis(), self.bridge.counters.calls); }
        }
        self.bridge.now_ms = self.t0.elapsed().as_millis() as u64;
        self.bridge.call_batched(&mut CellMem(cell), &mut self.vulkan, args[0], args[1], args[2], args[3])
    }
}

/// The files for `C:\windows\system32` and the test programs, built into the target's
/// temporary folder: (name, bytes).
fn build() -> Result<Vec<(String, Vec<u8>)>, String> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("dxvk");
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    for tool in ["clang", "lld-link", "llvm-dlltool"] {
        if Command::new(tool).arg("--version").output().is_err() { return Err(format!("no {tool}")); }
    }
    let inc = std::env::var("CROSSDRESS_VK_INCLUDE").unwrap_or_else(|_| "/usr/include".into());
    if !std::path::Path::new(&inc).join("vulkan/vulkan_core.h").exists() { return Err("no Vulkan headers".into()); }
    let mingw = std::env::var("CROSSDRESS_MINGW_INCLUDE").unwrap_or_else(|_| "/usr/share/mingw-w64/include".into());
    if !std::path::Path::new(&mingw).join("d3d11.h").exists() { return Err("no mingw-w64 Windows headers".into()); }
    let run = |script: &str, args: &[&std::ffi::OsStr]| {
        let o = Command::new("bash").arg(here.join(script)).args(args).output().map_err(|e| e.to_string())?;
        assert!(o.status.success(), "{script} fails:\n{}", String::from_utf8_lossy(&o.stderr));
        Ok::<(), String>(())
    };
    run("guest/build_dll.sh", &[tmp.join("vulkan-1.dll").as_os_str(), inc.as_ref()])?;
    run("guest/win/build_win.sh", &[tmp.as_os_str(), mingw.as_ref()])?;
    run("guest/test/build_d3d11.sh", &[tmp.as_os_str(), tmp.as_os_str(), mingw.as_ref()])?;
    // Everything built: the bridge's DLL, the cell's own and stub DLLs, the test programs.
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&tmp).map_err(|e| e.to_string())? {
        let name = entry.map_err(|e| e.to_string())?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".dll") || name.ends_with(".exe") {
            files.push((name.clone(), std::fs::read(tmp.join(&name)).map_err(|e| format!("{name}: {e}"))?));
        }
    }
    Ok(files)
}

/// A game folder on this machine: (folder, program inside it).
type Game<'a> = (&'a std::path::Path, &'a str);

fn run_program(exe_name: &str, tag: &str, input: &[(u32, u32, u64, u64)]) -> Option<(Stop, String, sex_crossdress_vk::Counters)> {
    run(exe_name, tag, input, None)
}

fn run(exe_name: &str, tag: &str, input: &[(u32, u32, u64, u64)], game: Option<Game>) -> Option<(Stop, String, sex_crossdress_vk::Counters)> {
    if std::env::var_os("CROSSDRESS_WINE_DIR").is_none() { skip(tag, "no CROSSDRESS_WINE_DIR (scripts/fetch_wine_pe.sh)"); return None; }
    let Some(dxvk) = std::env::var_os("CROSSDRESS_DXVK_DIR").map(PathBuf::from) else { skip(tag, "no CROSSDRESS_DXVK_DIR (scripts/fetch_dxvk.sh)"); return None; };
    let files = match build() { Ok(b) => b, Err(why) => { skip(tag, &why); return None; } };
    let vulkan = match support::host() { Ok(h) => h, Err(why) => { skip(tag, &why); return None; } };
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let mut game_files = Vec::new();
    if let Some((dir, _)) = game {
        let mut pending = vec![dir.to_path_buf()];
        while let Some(d) = pending.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let path = e.unwrap().path();
                if path.is_dir() { pending.push(path); continue; }
                let rel = path.strip_prefix(dir).unwrap().to_string_lossy().replace('/', "\\");
                game_files.push((rel, std::fs::read(&path).unwrap()));
            }
        }
    }
    let (exe, path) = match game {
        Some((_, program)) => (&game_files.iter().find(|(n, _)| n.eq_ignore_ascii_case(program)).expect("the game's program is in its folder").1, format!("C:\\games\\game\\{program}")),
        None => (&files.iter().find(|(n, _)| n == exe_name).unwrap().1, format!("C:\\test\\{exe_name}")),
    };
    let Some(mut p) = common::wine_process(exe, &path) else { skip(tag, "Wine's DLLs are not all there"); return None; };
    for (rel, bytes) in game_files.iter() { p.nt.add_file(&sex_crossdress::nt::normalize(&format!("C:\\games\\game\\{rel}")), bytes.clone()); }
    for (name, bytes) in files.iter().filter(|(n, _)| n.ends_with(".dll")) {
        p.nt.add_file(&sex_crossdress::nt::normalize(&format!("C:\\windows\\system32\\{name}")), bytes.clone());
    }
    for name in ["d3d11.dll", "dxgi.dll", "d3d9.dll"] {
        let bytes = std::fs::read(dxvk.join(name)).unwrap_or_else(|e| panic!("{name} in CROSSDRESS_DXVK_DIR: {e}"));
        p.nt.add_file(&sex_crossdress::nt::normalize(&format!("C:\\windows\\system32\\{name}")), bytes);
    }
    // The Windows version the game is told (Wine's names: win7, win81, win10; default win10).
    if let (Ok(v), true) = (std::env::var("CROSSDRESS_GAME_WINVER"), game.is_some()) { p.nt.registry.push(("hkcu\\software\\wine".into(), "version".into(), v)); }
    // Direct3D 12 for a game run: VKD3D-Proton's DLLs (CROSSDRESS_VKD3D_DIR), unmodified.
    if let (Some(dir), true) = (std::env::var_os("CROSSDRESS_VKD3D_DIR"), game.is_some()) {
        for name in ["d3d12.dll", "d3d12core.dll"] {
            let bytes = std::fs::read(std::path::Path::new(&dir).join(name)).unwrap_or_else(|e| panic!("{name} in CROSSDRESS_VKD3D_DIR: {e}"));
            p.nt.add_file(&sex_crossdress::nt::normalize(&format!("C:\\windows\\system32\\{name}")), bytes);
        }
    }
    let Some(mut cpu) = Native::new(&mut p.cell) else { skip(tag, "the guest addresses are taken in this process"); return None; };
    // A game spins and waits between system calls: it needs time slices to be stopped.
    if game.is_some() { cpu.time_slices(50); }
    let mut bridge = Bridge::new();
    // Wine processes have threads: Vulkan waits must let them run.
    bridge.poll_waits = true;
    let mut program = Program { text: Vec::new(), bridge, vulkan, t0: std::time::Instant::now(), input: input.iter().copied().collect(), asks: 0, stubs: Vec::new(), live: game.is_some(), deadline: None, presents: 0, last: 0, counts: Default::default(), recent: Default::default(), sound: None, sound_rate: 0, again: false, asked_again: false, agains: 0, display_asks: 0 };
    if game.is_some() {
        let seconds = std::env::var("CROSSDRESS_GAME_SECONDS").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
        program.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs(seconds));
    }
    let stop = sex_crossdress::wine::run(&mut p, &mut cpu, &mut program);
    drop(cpu);
    let text = String::from_utf8_lossy(&program.text).into_owned();
    for line in text.lines() { println!("[vk.{tag}.out] {line}"); }
    let c = program.bridge.counters;
    println!("[vk.{tag}] stop={stop:?} calls={} batched={} refused={} threads={} switches={} syscalls={} exits={}", c.calls, c.batched, c.refused, p.threads.len(), p.counters.switches, p.counters.syscalls, p.counters.exits);
    for name in &program.stubs { println!("[vk.{tag}.stub] {name}"); }
    println!("[vk.{tag}] host calls made again: {}", program.agains);
    if game.is_some() {
        // Where each thread is: its instruction and the return addresses on its stack
        // that lie in a loaded image (image file name + offset).
        let image_of = |p: &sex_crossdress::process::WinProcess, a: u64| p.nt.images.iter().find(|&&(base, _)| a >= base && p.nt.modules.iter().any(|&(b, n)| b == base && a < b + n))
            .map(|&(base, f)| format!("{}+{:#x}", p.nt.files[f].0.rsplit('\\').next().unwrap_or(""), a - base));
        for t in 0..p.threads.len() {
            let (id, rip, rsp) = (p.threads[t].id, p.threads[t].regs.rip, p.threads[t].regs.rsp);
            let mut stack = vec![0u8; 8 * 400];
            let mut frames = Vec::new();
            if p.cell.read_user(rsp, &mut stack).is_some() {
                for w in stack.chunks(8) { if let Some(n) = image_of(&p, u64::from_le_bytes(w.try_into().unwrap())) { frames.push(n); } }
            }
            println!("[vk.{tag}] thread {id} rip={} stack: {}", image_of(&p, rip).unwrap_or(format!("{rip:#x}")), frames.join(" "));
            // CROSSDRESS_GAME_PEEK=dll+hex,...: 48 bytes at each (a lock's fields, say).
            for at in std::env::var("CROSSDRESS_GAME_PEEK").unwrap_or_default().split(',').filter(|x| !x.is_empty()) {
                let (dll, off) = at.split_once('+').unwrap();
                let off = u64::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
                if let Some(&(base, _)) = p.nt.images.iter().find(|&&(_, f)| p.nt.files[f].0.ends_with(dll)) {
                    let mut b = [0u8; 48];
                    if p.cell.read_user(base + off, &mut b).is_some() {
                        let w: Vec<String> = b.chunks(4).map(|c| format!("{:x}", u32::from_le_bytes(c.try_into().unwrap()))).collect();
                        println!("[vk.{tag}] peek {at}: {}", w.join(" "));
                    }
                }
            }
            // Saved registers that point into an image: the lock or object waited for.
            let r = p.threads[t].regs;
            for (name, v) in [("rbx", r.rbx), ("rsi", r.rsi), ("rdi", r.rdi), ("rbp", r.rbp), ("r12", r.r12), ("r13", r.r13), ("r14", r.r14), ("r15", r.r15)] {
                let mut b = [0u8; 40];
                if let (n, Some(())) = (image_of(&p, v).unwrap_or(format!("{v:#x}")), p.cell.read_user(v, &mut b)) {
                    let w: Vec<String> = b.chunks(8).map(|c| format!("{:#x}", u64::from_le_bytes(c.try_into().unwrap()))).collect();
                    println!("[vk.{tag}] thread {id} {name}={n}: {}", w.join(" "));
                }
            }
        }
        // What the game wrote: names, and the text of small logs.
        for &f in &p.nt.changed {
            let (name, data) = &p.nt.files[f];
            println!("[vk.{tag}] wrote {name} ({} bytes)", data.len());
            if name.ends_with(".log") || name.ends_with(".txt") { for line in String::from_utf8_lossy(&data[..data.len().min(6000)]).lines() { println!("[vk.{tag}.file] {line}"); } }
        }
    }
    if game.is_some() {
        // Which Vulkan commands the game made (direct ones), and the last forty in order.
        let name = |i: &usize| sex_crossdress_vk::tables::COMMANDS.get(*i).map_or("?", |c| c.name.trim_end_matches('\0'));
        let mut by: Vec<_> = program.counts.iter().collect();
        by.sort_by(|a, b| b.1.cmp(a.1));
        println!("[vk.{tag}] commands: {}", by.iter().map(|(i, n)| format!("{}={n}", name(i))).collect::<Vec<_>>().join(" "));
        println!("[vk.{tag}] recent: {}", program.recent.iter().map(name).collect::<Vec<_>>().join(" "));
    }
    if let Some((_, frames)) = program.sound { println!("[vk.{tag}] sound frames={frames} rate={}", program.sound_rate); }
    if game.is_some() { println!("[vk.{tag}] presents={} last_command={}", program.presents, sex_crossdress_vk::tables::COMMANDS.get(program.last).map_or("?", |c| c.name.trim_end_matches('\0'))); }
    if stop != Stop::Exited(0) { for (base, size) in &p.nt.modules { println!("[vk.{tag}] module {base:#x}+{size:#x}"); } }
    Some((stop, text, c))
}

#[test]
fn dxvk_clears_and_presents_a_direct3d_11_back_buffer() {
    let Some((stop, text, c)) = run_program("d3d11_clear.exe", "dxvk", &[]) else { return };
    if stop == Stop::Exited(10) { return skip("dxvk", "DXVK finds no usable Vulkan device on this host"); }
    assert_eq!(stop, Stop::Exited(0), "the Direct3D 11 program's checks passed");
    assert!(text.contains("[d3d11.clear] PASS clear=1 frames=4"));
    assert_eq!(c.refused, 0);
}

#[test]
fn dxvk_draws_a_direct3d_11_triangle() {
    let Some((stop, text, c)) = run_program("d3d11_triangle.exe", "dxvk.triangle", &[]) else { return };
    if stop == Stop::Exited(10) { return skip("dxvk.triangle", "DXVK finds no usable Vulkan device on this host"); }
    assert_eq!(stop, Stop::Exited(0), "the Direct3D 11 program's checks passed");
    assert!(text.contains("[d3d11.triangle] PASS triangle=1 frames=8"));
    assert_eq!(c.refused, 0);
}

/// A program built like a game: window class, window procedure, message loop, a frame
/// per turn. The host's window sends a key, a click and then a close.
#[test]
#[allow(non_snake_case)]
fn a_direct3d_11_program_with_a_message_loop_gets_input_and_closes() {
    let (WM_CLOSE, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN): (u32, u32, u32, u32) = (0x10, 0x100, 0x101, 0x201);
    let input = [(5, WM_KEYDOWN, 0x41, 0x001E_0001), (5, WM_KEYUP, 0x41, 0xC01E_0001), (8, WM_LBUTTONDOWN, 1, 100 | 50 << 16), (14, WM_CLOSE, 0, 0)];
    let Some((stop, text, c)) = run_program("d3d11_spin.exe", "dxvk.spin", &input) else { return };
    if stop == Stop::Exited(10) { return skip("dxvk.spin", "DXVK finds no usable Vulkan device on this host"); }
    assert_eq!(stop, Stop::Exited(0), "the Direct3D 11 program's checks passed");
    let line = text.lines().find(|l| l.starts_with("[d3d11.spin] PASS")).expect("the program's result line");
    assert!(line.contains(" created=1 sized=1 keys_down=1 keys_up=1 clicks=1 closed=1"), "{line}");
    let frames: u32 = line.split("frames=").nth(1).and_then(|r| r.split(' ').next()).and_then(|n| n.parse().ok()).unwrap();
    assert!((5..600).contains(&frames), "the close ended the loop early: {frames} frames");
    assert_eq!(c.refused, 0);
}

/// Runs a game from a folder on this machine, to see how far it gets and which calls it
/// misses. Not a check: without CROSSDRESS_GAME_DIR (the folder) and CROSSDRESS_GAME_EXE
/// (the program in it) it does nothing. CROSSDRESS_GAME_SECONDS ends the run (default 60).
#[test]
fn a_game_from_a_folder_runs() {
    let (Some(dir), Ok(exe)) = (std::env::var_os("CROSSDRESS_GAME_DIR").map(PathBuf::from), std::env::var("CROSSDRESS_GAME_EXE")) else { return };
    let Some((stop, _, c)) = run(&exe, "game", &[], Some((&dir, &exe))) else { return };
    println!("[vk.game] stop={stop:?} vulkan_calls={} refused={}", c.calls, c.refused);
}
