// SPDX-License-Identifier: GPL-3.0-only
//! Windows code run natively on the Linux test host (the vCPU is tests/common/native.rs),
//! where /dev/kvm is missing.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#![allow(dead_code)]

mod common;
use common::native::{Native, NATIVE};

#[derive(Default)]
struct Console { text: Vec<u8> }
impl sex_crossdress::process::Host for Console {
    fn output(&mut self, _: u32, b: &[u8]) { self.text.extend_from_slice(b); }
    fn now_ms(&mut self) -> u64 { 1 }
    fn sleep(&mut self, _: u32) {}
}

#[test]
fn the_windows_clap_plugin_runs_natively() {
    use sex_crossdress::clap::{ClapPlugin, ParamChange};
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let mut plugin = ClapPlugin::load(drag_vmm::memory::Ram::new(64 << 20).unwrap(), sex_crossdress::TEST_CLAP).unwrap();
    let Some(mut cpu) = Native::new(&mut plugin.process.cell) else { println!("[crossdress.native] SKIP guest addresses taken"); return; };
    let mut con = Console::default();
    plugin.open(&mut cpu, &mut con, "C:\\gain.clap").unwrap();
    assert_eq!(plugin.descriptor.name, "Crossdress Test Gain");
    assert_eq!((plugin.requests.callback, plugin.main_thread_calls), (1, 1));
    plugin.activate(&mut cpu, &mut con, 48_000.0, 512).unwrap();
    let l: Vec<f32> = (0..256).map(|i| i as f32 / 256.0).collect();
    let r: Vec<f32> = l.iter().map(|x| -x).collect();
    let (mut ol, mut or) = (vec![0f32; 256], vec![0f32; 256]);
    let pushed = plugin.process(&mut cpu, &mut con, [&l, &r], [&mut ol, &mut or], &[ParamChange { time: 10, id: 0, value: 0.25 }]).unwrap();
    for i in 0..256 { let g = if i < 10 { 1.0 } else { 0.25f32 }; assert_eq!((ol[i], or[i]), (l[i] * g, r[i] * g), "frame {i}"); }
    assert_eq!(pushed, [ParamChange { time: 10, id: 0, value: 0.25 }]);
    plugin.close(&mut cpu, &mut con).unwrap();
    println!("[crossdress.native] ok: the CLAP plugin ran natively, exits={}", cpu.exits);
}

#[test]
fn wines_ntdll_runs_natively() {
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dll) = common::wine_dll("ntdll.dll") else { println!("[crossdress.native.wine] SKIP no CROSSDRESS_WINE_DIR (scripts/fetch_wine_pe.sh)"); return; };
    let mut p = sex_crossdress::process::WinProcess::load_dll(drag_vmm::memory::Ram::new(128 << 20).unwrap(), &dll).unwrap();
    sex_crossdress::nt::prepare_ntdll(&mut p).unwrap();
    println!("[crossdress.native.wine] ntdll base={:#x} exports={} syscalls={}", p.base, p.exports.len(), p.syscall_names.len());
    let Some(mut cpu) = Native::new(&mut p.cell) else { println!("[crossdress.native.wine] SKIP guest addresses taken"); return; };
    for line in common::exercise_ntdll(&mut cpu, &mut p) { println!("[crossdress.native.wine] {line}"); }
}

#[test]
fn a_program_runs_on_wines_kernel32_natively() {
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut p) = common::wine_program() else { println!("[crossdress.native.wine] SKIP no CROSSDRESS_WINE_DIR"); return; };
    let Some(mut cpu) = Native::new(&mut p.cell) else { println!("[crossdress.native.wine] SKIP guest addresses taken"); return; };
    let mut out = common::Keep::default();
    let stop = sex_crossdress::wine::run(&mut p, &mut cpu, &mut out);
    let text = String::from_utf8_lossy(&out.text);
    for line in text.lines() { println!("[crossdress.native.wine.out] {line}"); }
    println!("[crossdress.native.wine] stop={stop:?} counters={:?}", p.counters);
    assert!(text.contains(sex_crossdress::WINE_PASS), "the program's checks passed on Wine's kernel32");
    assert_eq!(stop, sex_crossdress::process::Stop::Exited(0));
}

#[test]
fn a_crt_program_runs_on_wines_ucrtbase_natively() {
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut p) = common::crt_program() else { println!("[crossdress.native.crt] SKIP no CROSSDRESS_WINE_DIR"); return; };
    let Some(mut cpu) = Native::new(&mut p.cell) else { println!("[crossdress.native.crt] SKIP guest addresses taken"); return; };
    let mut out = common::Keep::default();
    let stop = sex_crossdress::wine::run(&mut p, &mut cpu, &mut out);
    let text = String::from_utf8_lossy(&out.text);
    for line in text.lines() { println!("[crossdress.native.crt.out] {line}"); }
    println!("[crossdress.native.crt] stop={stop:?} counters={:?}", p.counters);
    assert!(text.contains(sex_crossdress::CRT_PASS), "the program's checks passed on Wine's ucrtbase");
    assert_eq!(stop, sex_crossdress::process::Stop::Exited(0));
}

#[test]
fn an_msvc_style_program_runs_through_api_sets_natively() {
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut p) = common::msvc_program() else { println!("[crossdress.native.msvc] SKIP no CROSSDRESS_WINE_DIR"); return; };
    let Some(mut cpu) = Native::new(&mut p.cell) else { println!("[crossdress.native.msvc] SKIP guest addresses taken"); return; };
    let mut out = common::Keep::default();
    let stop = sex_crossdress::wine::run(&mut p, &mut cpu, &mut out);
    let text = String::from_utf8_lossy(&out.text);
    for line in text.lines() { println!("[crossdress.native.msvc.out] {line}"); }
    println!("[crossdress.native.msvc] stop={stop:?} counters={:?}", p.counters);
    assert!(text.contains(sex_crossdress::MSVC_PASS), "the program's checks passed through API sets and vcruntime140");
    assert_eq!(stop, sex_crossdress::process::Stop::Exited(0));
}

/// Starts a Wine process, loads `file` with Wine's LdrLoadDll and runs the CX1 checks.
fn wine_clap(tag: &str, file: &[u8]) {
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut p) = common::wine_plugin_host(file) else { println!("[crossdress.native.{tag}] SKIP no CROSSDRESS_WINE_DIR"); return; };
    let mut out = common::Keep::default();
    let exports = {
        let Some(mut cpu) = Native::new(&mut p.cell) else { println!("[crossdress.native.{tag}] SKIP guest addresses taken"); return; };
        sex_crossdress::wine::start(&mut p, &mut cpu, &mut out).expect("Wine's loader initialized the process");
        let (base, exports) = sex_crossdress::wine::load_library(&mut p, &mut cpu, &mut out, common::CLAP_PATH).expect("LdrLoadDll loaded the plugin");
        println!("[crossdress.native.{tag}] plugin base={base:#x} exports={}", exports.len());
        exports
    };
    // The vCPU points at the cell, which moves into the plugin: a fresh one follows it.
    let mut plugin = sex_crossdress::clap::ClapPlugin::in_wine(p, &exports).unwrap();
    let mut cpu = Native::new(&mut plugin.process.cell).expect("guest addresses");
    for line in common::drive_gain_plugin(&mut plugin, &mut cpu, &mut out) { println!("[crossdress.native.{tag}] {line}"); }
    for line in String::from_utf8_lossy(&out.text).lines() { println!("[crossdress.native.{tag}.out] {line}"); }
}

#[test]
fn a_clap_plugin_runs_in_a_wine_process_natively() { wine_clap("wineclap", sex_crossdress::TEST_CLAP); }

#[test]
fn an_msvc_crt_clap_plugin_runs_in_a_wine_process_natively() { wine_clap("msvcclap", sex_crossdress::TEST_CLAP_MSVC); }

/// A host with a real clock: waits with timeouts and Sleep need time to pass.
struct Timed { text: Vec<u8>, t0: std::time::Instant }
impl sex_crossdress::process::Host for Timed {
    fn output(&mut self, _: u32, b: &[u8]) { self.text.extend_from_slice(b); }
    fn now_ms(&mut self) -> u64 { self.t0.elapsed().as_millis() as u64 }
    fn sleep(&mut self, ms: u32) { std::thread::sleep(std::time::Duration::from_millis(ms as u64)); }
}

#[test]
fn a_program_with_threads_runs_natively() {
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut p) = common::wine_process(sex_crossdress::WINE_THREADS_EXE, "C:\\test\\wine_threads.exe") else { println!("[crossdress.native.threads] SKIP no CROSSDRESS_WINE_DIR"); return; };
    let Some(mut cpu) = Native::new(&mut p.cell) else { println!("[crossdress.native.threads] SKIP guest addresses taken"); return; };
    let mut out = Timed { text: Vec::new(), t0: std::time::Instant::now() };
    let stop = sex_crossdress::wine::run(&mut p, &mut cpu, &mut out);
    drop(cpu);
    let text = String::from_utf8_lossy(&out.text).into_owned();
    for line in text.lines() { println!("[crossdress.native.threads.out] {line}"); }
    println!("[crossdress.native.threads] stop={stop:?} threads={} switches={} syscalls={}", p.threads.len(), p.counters.switches, p.counters.syscalls);
    assert!(text.contains(sex_crossdress::THREADS_PASS), "the program's thread checks passed");
    assert_eq!(stop, sex_crossdress::process::Stop::Exited(0));
    assert_eq!(p.threads.len(), 12, "six workers, two consumers, three sleepers and the first thread");
}

/// Files as a game uses them: its folder is put into the process, the program reads,
/// lists, writes a save and maps a data file, and the save is there afterwards.
#[test]
fn a_program_reads_lists_writes_and_maps_files_natively() {
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut p) = common::wine_process(sex_crossdress::WINE_FILES_EXE, "C:\\game\\wine_files.exe") else { println!("[crossdress.native.files] SKIP no CROSSDRESS_WINE_DIR"); return; };
    p.nt.add_file("C:\\game\\data\\hello.txt", b"hello, cell\n".to_vec());
    p.nt.add_file("C:\\game\\data\\b.bin", (0..65536usize).map(|i| (i * 7 + (i >> 8)) as u8).collect());
    p.nt.add_file("C:\\game\\data\\maps\\one.map", vec![1; 100]);
    p.nt.add_file("C:\\game\\data\\maps\\two.map", vec![2; 200]);
    let Some(mut cpu) = Native::new(&mut p.cell) else { println!("[crossdress.native.files] SKIP guest addresses taken"); return; };
    let mut out = Timed { text: Vec::new(), t0: std::time::Instant::now() };
    let stop = sex_crossdress::wine::run(&mut p, &mut cpu, &mut out);
    drop(cpu);
    let text = String::from_utf8_lossy(&out.text).into_owned();
    for line in text.lines() { println!("[crossdress.native.files.out] {line}"); }
    println!("[crossdress.native.files] stop={stop:?} syscalls={} changed={} deleted={:?}", p.counters.syscalls, p.nt.changed.len(), p.nt.deleted);
    assert!(text.contains(sex_crossdress::FILES_PASS), "the program's file checks passed");
    assert_eq!(stop, sex_crossdress::process::Stop::Exited(0));
    let save = p.nt.file("c:\\game\\saves\\slot1.sav").expect("the save file is in the process's files");
    assert_eq!(p.nt.files[save].1, b"level=7\nlives=2\n");
    assert!(p.nt.changed.contains(&save), "and is named as changed");
    assert_eq!(p.nt.deleted, vec![String::from("c:\\game\\saves\\temp.tmp")]);
}
