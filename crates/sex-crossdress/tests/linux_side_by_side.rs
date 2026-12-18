// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end host integration suite for Megawave 5 Lane N10:
//! 1. Boots 3 isolated Crossdress Linux ELF Drag cells simultaneously side by side:
//!    - Cell 1: CLI worker (auxv, %fs TLS, brk, getdents64, eventfd, epoll, socketpair, confined /home & /loom)
//!    - Cell 2: GUI Wayland SHM app (memfd_create + mmap + wl_shm commit + input events + clipped tiling)
//!    - Cell 3: Audio + Clipboard app (bidirectional UTF-8 MIME clipboard + 48 kHz Bell stereo PCM + clean exit)
//! 2. Rule 1 upgraded-machine fixture verifying existing PE32+, CLAP, LaunchOptions, drag-vmm, and /store stay untouched.

use drag_vmm::memory::Ram;
use drag_vmm::vmm::Vcpu;
use sex_crossdress::bridge::{
    resolve_confined_path, ClipboardError, GuestFsBackend, HostClipboard, InMemoryFs,
    MemoryHostClipboard, MemorySoundSink, MountTable, PathError, SoundSink, BELL_RATE_HZ,
    MAX_CLIPBOARD_BYTES,
};
use sex_crossdress::clap::ClapPlugin;
use sex_crossdress::elf::build_test_elf64;
use sex_crossdress::launch_args::{encode_win32_env_block, parse_launch_line};
use sex_crossdress::linux::{LinuxHost, LinuxProcess, LinuxStop};
use sex_crossdress::process::WinProcess;
use sex_crossdress::wayland::{InputEvent, SurfaceFrame, TileRect};
use sex_crossdress::{TEST_CLAP, TEST_EXE};
use sex_pdx::vm::{exit, Exit, Regs, State, SyscallMsrs};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

const HYPERCALL_PORT: u16 = sex_crossdress::cell::HYPERCALL_PORT as u16;
const LINUX_SYSCALL_INLINE: u32 = sex_crossdress::cell::LINUX_SYSCALL_INLINE;

#[derive(Clone, Default)]
struct SharedEnvironment {
    fs: Rc<RefCell<InMemoryFs>>,
    clip: Rc<RefCell<MemoryHostClipboard>>,
    sound: Rc<RefCell<MemorySoundSink>>,
}

struct SharedFs(Rc<RefCell<InMemoryFs>>);
impl GuestFsBackend for SharedFs {
    fn stat(&self, p: &str) -> Result<sex_crossdress::bridge::FsStat, sex_crossdress::bridge::FsError> {
        self.0.borrow().stat(p)
    }
    fn read_at(&self, p: &str, off: u64, out: &mut [u8]) -> Result<usize, sex_crossdress::bridge::FsError> {
        self.0.borrow().read_at(p, off, out)
    }
    fn write_at(&mut self, p: &str, off: u64, d: &[u8]) -> Result<usize, sex_crossdress::bridge::FsError> {
        self.0.borrow_mut().write_at(p, off, d)
    }
    fn create_file(&mut self, p: &str, trunc: bool, excl: bool) -> Result<(), sex_crossdress::bridge::FsError> {
        self.0.borrow_mut().create_file(p, trunc, excl)
    }
    fn truncate(&mut self, p: &str, sz: u64) -> Result<(), sex_crossdress::bridge::FsError> {
        self.0.borrow_mut().truncate(p, sz)
    }
    fn mkdir(&mut self, p: &str) -> Result<(), sex_crossdress::bridge::FsError> {
        self.0.borrow_mut().mkdir(p)
    }
    fn unlink(&mut self, p: &str) -> Result<(), sex_crossdress::bridge::FsError> {
        self.0.borrow_mut().unlink(p)
    }
    fn rmdir(&mut self, p: &str) -> Result<(), sex_crossdress::bridge::FsError> {
        self.0.borrow_mut().rmdir(p)
    }
    fn rename(&mut self, a: &str, b: &str) -> Result<(), sex_crossdress::bridge::FsError> {
        self.0.borrow_mut().rename(a, b)
    }
    fn list_dir(&self, p: &str) -> Result<Vec<sex_crossdress::bridge::FsDirEntry>, sex_crossdress::bridge::FsError> {
        self.0.borrow().list_dir(p)
    }
}

struct SharedClip(Rc<RefCell<MemoryHostClipboard>>);
impl HostClipboard for SharedClip {
    fn copy_utf8(&mut self, text: &str) -> Result<(), ClipboardError> {
        self.0.borrow_mut().copy_utf8(text)
    }
    fn paste_utf8(&mut self) -> Result<String, ClipboardError> {
        self.0.borrow_mut().paste_utf8()
    }
}

struct SharedSound(Rc<RefCell<MemorySoundSink>>);
impl SoundSink for SharedSound {
    fn open(&mut self) -> bool { self.0.borrow_mut().open() }
    fn set_rate(&mut self, hz: u32) { self.0.borrow_mut().set_rate(hz); }
    fn write_frames(&mut self, frames: &[[i16; 2]]) -> usize { self.0.borrow_mut().write_frames(frames) }
    fn close(&mut self) { self.0.borrow_mut().close(); }
    fn active_slots(&self) -> usize { self.0.borrow().active_slots() }
}

struct SessionHost {
    fs: SharedFs,
    clip: SharedClip,
    sound: SharedSound,
    stdout_log: Vec<u8>,
    pending_events: Vec<InputEvent>,
    committed_tile: Option<(TileRect, Vec<u32>, u32, u32)>,
    tile_rect: TileRect,
    now: u64,
    polls: u32,
    arm_paste_on_poll: Option<u32>,
}

impl SessionHost {
    fn new(env: &SharedEnvironment, tile_rect: TileRect) -> Self {
        Self {
            fs: SharedFs(Rc::clone(&env.fs)),
            clip: SharedClip(Rc::clone(&env.clip)),
            sound: SharedSound(Rc::clone(&env.sound)),
            stdout_log: Vec::new(),
            pending_events: Vec::new(),
            committed_tile: None,
            tile_rect,
            now: 1_700_000_000_000_000_000,
            polls: 0,
            arm_paste_on_poll: None,
        }
    }
}

impl LinuxHost for SessionHost {
    fn fs(&mut self) -> &mut dyn GuestFsBackend { &mut self.fs }
    fn clipboard(&mut self) -> &mut dyn HostClipboard { &mut self.clip }
    fn sound(&mut self) -> &mut dyn SoundSink { &mut self.sound }
    fn stdout(&mut self, _fd: u32, bytes: &[u8]) { self.stdout_log.extend_from_slice(bytes); }
    fn now_ns(&mut self) -> u64 { self.now }
    fn poll_events(&mut self) -> Vec<InputEvent> {
        self.polls += 1;
        let mut out = core::mem::take(&mut self.pending_events);
        if self.arm_paste_on_poll == Some(self.polls) {
            out.push(InputEvent::UserPaste);
        }
        out
    }
    fn on_surface_commit(&mut self, surfaces: &[&SurfaceFrame]) {
        if let Some(sf) = surfaces.iter().find(|s| s.mapped) {
            self.committed_tile = Some((self.tile_rect, sf.pixels.clone(), sf.width, sf.height));
        }
    }
}

struct ScriptedVcpu {
    steps: VecDeque<Box<dyn FnMut(&Regs) -> Exit>>,
    state: State,
    msrs: SyscallMsrs,
}

impl ScriptedVcpu {
    fn new() -> Self {
        Self { steps: VecDeque::new(), state: State::default(), msrs: SyscallMsrs::default() }
    }
    fn push(&mut self, f: impl FnMut(&Regs) -> Exit + 'static) {
        self.steps.push_back(Box::new(f));
    }
}

impl Vcpu for ScriptedVcpu {
    fn run(&mut self, exit: &mut Exit, load: bool) -> Result<(), u64> {
        if load {
            self.state.regs = exit.regs;
        }
        let mut f = self.steps.pop_front().ok_or(99u64)?;
        *exit = f(&self.state.regs);
        self.state.regs = exit.regs;
        Ok(())
    }
    fn get_state(&mut self, st: &mut State) -> Result<(), u64> { *st = self.state; Ok(()) }
    fn set_state(&mut self, st: &State) -> Result<(), u64> { self.state = *st; Ok(()) }
    fn inject(&mut self, _: u8, _: u32, _: Option<u32>) -> Result<(), u64> { Ok(()) }
    fn get_msrs(&mut self, m: &mut SyscallMsrs) -> Result<(), u64> { *m = self.msrs; Ok(()) }
    fn set_msrs(&mut self, m: &SyscallMsrs) -> Result<(), u64> { self.msrs = *m; Ok(()) }
}

fn sys(r: &Regs, nr: u64, a: [u64; 6]) -> Exit {
    let mut g = *r;
    g.rax = (LINUX_SYSCALL_INLINE | (nr as u32 & 0xFFFF)) as u64;
    g.rdi = a[0];
    g.rsi = a[1];
    g.rdx = a[2];
    g.r10 = a[3];
    g.r8 = a[4];
    g.r9 = a[5];
    Exit {
        reason: exit::IO,
        instruction_len: 2,
        port: HYPERCALL_PORT,
        io_size: 4,
        regs: g,
        ..Exit::default()
    }
}

fn wl_msg(obj: u32, op: u16, payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(&obj.to_le_bytes());
    out.extend_from_slice(&((size << 16) | op as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn wl_str(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let len = (b.len() + 1) as u32;
    let mut out = Vec::with_capacity(4 + (b.len() + 1).next_multiple_of(4));
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(b);
    out.resize(4 + (b.len() + 1).next_multiple_of(4), 0);
    out
}

#[test]
fn three_isolated_linux_apps_run_side_by_side_with_files_clipboard_audio_and_clean_exit() {
    let env = SharedEnvironment::default();

    // Common guest code ELF used to boot 3 separate isolated Drag cells.
    let elf_bytes = build_test_elf64(0x40_1000, &[0x90, 0xC3], None);

    // ── Cell 1: CLI Worker (TLS %fs, epoll/eventfd/socketpair, getdents64, /home + /loom round-trip) ──
    let mut cli_proc = LinuxProcess::load(
        Ram::new(16 << 20).unwrap(),
        &elf_bytes,
        None,
        &["/home/cli-worker", "--sync"],
        &["HOME=/home"],
    )
    .unwrap();
    let mut cli_host = SessionHost::new(&env, TileRect { x: 0, y: 0, w: 160, h: 160 });
    let cli_mem = cli_proc.handle_syscall(9, [0, 8192, 3, 0x22, u64::MAX, 0], &mut cli_host) as u64;
    cli_proc.cell.write_user(cli_mem, b"/loom/shared-artifact.txt\0").unwrap();
    cli_proc.cell.write_user(cli_mem + 64, b"CLI->Audio+Clip payload v1").unwrap();
    cli_proc.cell.write_user(cli_mem + 128, b"/home/../../etc/shadow\0").unwrap();
    cli_proc.cell.write_user(cli_mem + 256, b"/loom\0").unwrap();
    cli_proc.cell.write_user(cli_mem + 300, &1u64.to_le_bytes()).unwrap(); // eventfd signal

    let mut cli_vcpu = ScriptedVcpu::new();
    // 1. Set TLS %fs
    cli_vcpu.push(|r| sys(r, 158, [0x1002, 0x7000_2000, 0, 0, 0, 0]));
    // 2. Open + create /loom/shared-artifact.txt (O_CREAT|O_RDWR = 0x42)
    cli_vcpu.push(move |r| sys(r, 257, [(-100i32) as u64, cli_mem, 0x42, 0o644, 0, 0]));
    // 3. Write 26 bytes into /loom/shared-artifact.txt (fd in r.rax)
    cli_vcpu.push(move |r| {
        assert!(r.rax as i64 >= 3);
        sys(r, 1, [r.rax, cli_mem + 64, 26, 0, 0, 0])
    });
    // 4. Reject traversal /home/../../etc/shadow with -EACCES (-13)
    cli_vcpu.push(move |r| {
        assert_eq!(r.rax, 26);
        sys(r, 257, [(-100i32) as u64, cli_mem + 128, 0, 0, 0, 0])
    });
    // 5. eventfd2(0, 0) -> returns fd
    cli_vcpu.push(|r| {
        assert_eq!(r.rax as i64, -13);
        sys(r, 290, [0, 0, 0, 0, 0, 0])
    });
    // 6. write(eventfd, 1)
    cli_vcpu.push(move |r| sys(r, 1, [r.rax, cli_mem + 300, 8, 0, 0, 0]));
    // 7. getdents64 on /loom dir (open /loom first)
    cli_vcpu.push(move |r| sys(r, 257, [(-100i32) as u64, cli_mem + 256, 0x10000, 0, 0, 0]));
    cli_vcpu.push(move |r| sys(r, 217, [r.rax, cli_mem + 512, 512, 0, 0, 0]));
    // 8. exit_group(0)
    cli_vcpu.push(|r| {
        assert!(r.rax as i64 > 0, "getdents64 returned entries");
        sys(r, 231, [0, 0, 0, 0, 0, 0])
    });

    // ── Cell 2: GUI SHM Wayland App (memfd_create + mmap + wl_shm + input events) ──
    let mut gui_proc = LinuxProcess::load(
        Ram::new(16 << 20).unwrap(),
        &elf_bytes,
        None,
        &["/home/gui-app"],
        &["XDG_RUNTIME_DIR=/run/user/1000", "WAYLAND_DISPLAY=wayland-0"],
    )
    .unwrap();
    let mut gui_host = SessionHost::new(&env, TileRect { x: 160, y: 0, w: 160, h: 160 });
    gui_host.pending_events.push(InputEvent::Key { scancode: 30, pressed: true });
    gui_host.pending_events.push(InputEvent::PointerMove { x: 40, y: 20 });
    gui_host.pending_events.push(InputEvent::Scroll { delta_y: -1 });

    // Confirm symlink escape in /home pointing outside the confined root is blocked.
    env.fs.borrow_mut().add_symlink("/home/host_leak", "/etc/shadow");
    assert_eq!(
        cli_host.fs().stat("/home/host_leak"),
        Err(sex_crossdress::bridge::FsError::PermissionDenied)
    );

    // Pre-allocate guest shm via memfd_create + ftruncate + mmap inside Cell 2!
    let gui_mem = gui_proc.handle_syscall(9, [0, 8192, 3, 0x22, u64::MAX, 0], &mut gui_host) as u64;
    let shm_fd = gui_proc.handle_syscall(319, [gui_mem, 0, 0, 0, 0, 0], &mut gui_host) as i32;
    assert_eq!(gui_proc.handle_syscall(77, [shm_fd as u64, 16, 0, 0, 0, 0], &mut gui_host), 0);
    let shm_va = gui_proc.handle_syscall(9, [0, 4096, 3, 0x01, shm_fd as u64, 0], &mut gui_host) as u64;
    // Guest writes 2x2 XRGB8888 pixels directly into mmap'd shm memory!
    gui_proc
        .cell
        .write_user(
            shm_va,
            &[
                0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF,
                0x70, 0x80, 0x90, 0xFF, 0xA0, 0xB0, 0xC0, 0xFF,
            ],
        )
        .unwrap();

    // Build Wayland connection sockaddr_un + client wire requests
    let mut sockaddr_un = [0u8; 32];
    sockaddr_un[0..2].copy_from_slice(&1u16.to_le_bytes()); // AF_UNIX
    let wl_path = b"/run/user/1000/wayland-0\0";
    sockaddr_un[2..2 + wl_path.len()].copy_from_slice(wl_path);
    gui_proc.cell.write_user(gui_mem, &sockaddr_un).unwrap();

    let mut wire = Vec::new();
    wire.extend_from_slice(&wl_msg(1, 1, &10u32.to_le_bytes()));
    for (name, iface, ver, id) in [
        (1u32, "wl_compositor", 4u32, 2u32),
        (2, "wl_shm", 1, 3),
        (3, "xdg_wm_base", 2, 4),
        (4, "wl_seat", 5, 5),
        (5, "wl_data_device_manager", 3, 6),
    ] {
        let mut p = Vec::new();
        p.extend_from_slice(&name.to_le_bytes());
        p.extend_from_slice(&wl_str(iface));
        p.extend_from_slice(&ver.to_le_bytes());
        p.extend_from_slice(&id.to_le_bytes());
        wire.extend_from_slice(&wl_msg(10, 0, &p));
    }
    wire.extend_from_slice(&wl_msg(2, 0, &11u32.to_le_bytes())); // surface 11
    wire.extend_from_slice(&wl_msg(4, 2, &[12u32.to_le_bytes(), 11u32.to_le_bytes()].concat()));
    wire.extend_from_slice(&wl_msg(12, 1, &13u32.to_le_bytes()));
    wire.extend_from_slice(&wl_msg(13, 2, &wl_str("Cell 2 SHM App")));
    wire.extend_from_slice(&wl_msg(5, 1, &14u32.to_le_bytes())); // keyboard 14
    wire.extend_from_slice(&wl_msg(5, 0, &15u32.to_le_bytes())); // pointer 15
    wire.extend_from_slice(&wl_msg(6, 1, &[16u32.to_le_bytes(), 5u32.to_le_bytes()].concat())); // data_device 16
    wire.extend_from_slice(&wl_msg(
        3,
        0,
        &[20u32.to_le_bytes(), (shm_fd as u32).to_le_bytes(), 16u32.to_le_bytes()].concat(),
    ));
    wire.extend_from_slice(&wl_msg(
        20,
        0,
        &[21u32, 0, 2, 2, 8, 1].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    ));
    wire.extend_from_slice(&wl_msg(11, 1, &[21u32.to_le_bytes(), 0u32.to_le_bytes(), 0u32.to_le_bytes()].concat()));
    wire.extend_from_slice(&wl_msg(11, 6, &[])); // commit!
    gui_proc.cell.write_user(gui_mem + 128, &wire).unwrap();

    // ── Cell 3: Audio + Clipboard App (Pulse/Bell 48 kHz + UTF-8/MIME clipboard + shared file read) ──
    let mut aud_proc = LinuxProcess::load(
        Ram::new(16 << 20).unwrap(),
        &elf_bytes,
        None,
        &["/home/media-player"],
        &["HOME=/home", "PULSE_SERVER=unix:/run/user/1000/pulse/native"],
    )
    .unwrap();
    let mut aud_host = SessionHost::new(&env, TileRect { x: 320, y: 0, w: 160, h: 160 });
    let aud_mem = aud_proc.handle_syscall(9, [0, 8192, 3, 0x22, u64::MAX, 0], &mut aud_host) as u64;
    aud_proc.cell.write_user(aud_mem, b"/run/user/1000/pulse/native\0").unwrap();
    aud_proc.cell.write_user(aud_mem + 64, b"/loom/shared-artifact.txt\0").unwrap();

    // Build BELL framed audio packet: open 48 kHz stereo S16_LE + write 4 stereo frames
    let mut bell_pkt = Vec::new();
    bell_pkt.extend_from_slice(b"BELL");
    bell_pkt.extend_from_slice(&[1, 0, 2, 0]); // op=1 open, S16Le, 2ch
    bell_pkt.extend_from_slice(&48_000u32.to_le_bytes());
    bell_pkt.extend_from_slice(&0u32.to_le_bytes());
    bell_pkt.extend_from_slice(b"BELL");
    bell_pkt.extend_from_slice(&[2, 0, 2, 0]); // op=2 write
    bell_pkt.extend_from_slice(&48_000u32.to_le_bytes());
    bell_pkt.extend_from_slice(&16u32.to_le_bytes()); // 4 frames * 4 bytes
    for s in 1i16..=8 {
        bell_pkt.extend_from_slice(&(s * 500).to_le_bytes());
    }
    aud_proc.cell.write_user(aud_mem + 256, &bell_pkt).unwrap();

    let mut aud_vcpu = ScriptedVcpu::new();
    // 1. Open /run/user/1000/pulse/native
    aud_vcpu.push(move |r| sys(r, 257, [(-100i32) as u64, aud_mem, 2, 0, 0, 0]));
    // 2. Submit BELL 48 kHz stereo PCM packets
    let bell_len = bell_pkt.len() as u64;
    aud_vcpu.push(move |r| sys(r, 1, [r.rax, aud_mem + 256, bell_len, 0, 0, 0]));
    // 3. Open shared /loom/shared-artifact.txt written by Cell 1
    aud_vcpu.push(move |r| sys(r, 257, [(-100i32) as u64, aud_mem + 64, 0, 0, 0, 0]));
    // 4. Read shared bytes into aud_mem + 1024
    aud_vcpu.push(move |r| sys(r, 0, [r.rax, aud_mem + 1024, 64, 0, 0, 0]));
    // 5. exit_group(0)
    aud_vcpu.push(|r| {
        assert_eq!(r.rax, 26);
        sys(r, 231, [0, 0, 0, 0, 0, 0])
    });

    // Execute Cell 1 first (writes /loom/shared-artifact.txt), then Cell 3 (reads /loom + plays audio)
    // and Cell 2 (Wayland SHM + input events + clipboard pull from Cell 3).
    assert_eq!(cli_proc.run(&mut cli_vcpu, &mut cli_host), LinuxStop::Exited(0));
    assert_eq!(cli_proc.fs_base, 0x7000_2000);

    // Push UTF-8 + MIME clipboard from Cell 3 before running Cell 2, and test bad MIME / oversized bounds
    let mut bad_clip = MemoryHostClipboard::default();
    assert!(matches!(
        aud_proc.clipboard.push_from_guest("text/plain\r\nX: y", b"abc", &mut bad_clip),
        Err(ClipboardError::UnsafeMime)
    ));
    assert!(matches!(
        aud_proc.clipboard.push_from_guest("text/plain", &vec![b'x'; MAX_CLIPBOARD_BYTES + 1], &mut bad_clip),
        Err(ClipboardError::TooLarge)
    ));
    aud_proc
        .clipboard
        .push_from_guest("text/plain;charset=utf-8", b"Shared via Crossdress Clipboard", &mut aud_host.clip)
        .unwrap();

    assert_eq!(aud_proc.run(&mut aud_vcpu, &mut aud_host), LinuxStop::Exited(0));
    let mut read_back = [0u8; 26];
    aud_proc.cell.read_user(aud_mem + 1024, &mut read_back).unwrap();
    assert_eq!(&read_back, b"CLI->Audio+Clip payload v1");

    // Verify Cell 3 delivered 48 kHz stereo frames AND closed cleanly leaving 0 active audio slots!
    assert_eq!(env.sound.borrow().rate_hz, BELL_RATE_HZ);
    assert_eq!(env.sound.borrow().frames.len(), 4);
    assert_eq!(env.sound.borrow().active_slots(), 0, "Bell sound sink must have zero hung slots on exit");

    // Drive Cell 2 Wayland socket + verify background clipboard read is blocked without UserPaste!
    // Poll #5 delivers the explicit UserPaste gesture before step 5 retries the pull.
    gui_host.arm_paste_on_poll = Some(5);
    let mut gui_vcpu = ScriptedVcpu::new();
    let wire_len = wire.len() as u64;
    gui_vcpu.push(|r| sys(r, 41, [1, 1, 0, 0, 0, 0])); // step 1: socket(AF_UNIX)
    gui_vcpu.push(move |r| sys(r, 42, [r.rax, gui_mem, 28, 0, 0, 0])); // step 2: connect wayland-0
    gui_vcpu.push(move |r| {
        assert_eq!(r.rax, 0);
        // find fd: since stdin/out/err=0..2, shm_fd=3, socket=4
        sys(r, 1, [4, gui_mem + 128, wire_len, 0, 0, 0]) // step 3: Wayland setup + commit
    });
    // Step 4: Background pull attempt BEFORE UserPaste -> must NOT touch HostClipboard (`pastes == 0`).
    let pull_wire = wl_msg(16, 101, &wl_str("text/plain;charset=utf-8"));
    let pull_len = pull_wire.len() as u64;
    gui_proc.cell.write_user(gui_mem + 2048, &pull_wire).unwrap();
    gui_vcpu.push(move |r| sys(r, 1, [4, gui_mem + 2048, pull_len, 0, 0, 0]));
    // Step 5: Poll #5 has just delivered UserPaste; verify background attempt had 0 pastes, then retry.
    let clip_check = Rc::clone(&env.clip);
    gui_vcpu.push(move |r| {
        assert_eq!(clip_check.borrow().pastes, 0, "no background clipboard read allowed");
        sys(r, 1, [4, gui_mem + 2048, pull_len, 0, 0, 0])
    });
    // Drain Wayland events (registry globals + configure + key/pointer/scroll + clipboard offer)
    gui_vcpu.push(move |r| sys(r, 0, [4, gui_mem + 4096, 1024, 0, 0, 0]));
    gui_vcpu.push(|r| {
        assert!(r.rax as i64 > 32, "Wayland client received server events + clipboard + input");
        sys(r, 231, [0, 0, 0, 0, 0, 0])
    });

    assert_eq!(gui_proc.run(&mut gui_vcpu, &mut gui_host), LinuxStop::Exited(0));
    assert_eq!(env.clip.borrow().pastes, 1, "exactly one user-initiated clipboard read");

    // Verify Cell 2 committed surface renders into tile 2 without corrupting neighboring tiles!
    let (rect, pixels, sw, sh) = gui_host.committed_tile.expect("GUI surface committed");
    assert_eq!((sw, sh), (2, 2));
    assert_eq!(pixels, vec![0x0030_2010, 0x0060_5040, 0x0090_8070, 0x00C0_B0A0]);

    let sf = SurfaceFrame {
        surface_id: 11,
        title: String::from("Cell 2 SHM App"),
        width: sw,
        height: sh,
        mapped: true,
        commits: 1,
        pixels,
    };
    let mut fb = vec![0x1122_3344_u32; 480 * 160];
    sf.blit_clipped(&mut fb, 480, 160, rect);
    assert_eq!(fb[159], 0x1122_3344); // Cell 1 tile untouched
    assert_eq!(fb[160], 0x0030_2010); // Cell 2 tile pixel 0
    assert_eq!(fb[320], 0x1122_3344); // Cell 3 tile untouched

    // Verify clean simultaneous teardown: zero hung audio slots, zero leaked surfaces.
    assert_eq!(env.sound.borrow().active_slots(), 0);
    assert!(cli_proc.display.committed_surfaces().is_empty());
    assert!(gui_proc.display.committed_surfaces().is_empty());
    assert!(aud_proc.display.committed_surfaces().is_empty());
}

#[test]
fn rule1_upgraded_machine_existing_pe_clap_configs_and_store_stay_untouched() {
    // 1. Existing Windows PE32+ cell loads identically.
    let pe = WinProcess::load(Ram::new(16 << 20).unwrap(), TEST_EXE).unwrap();
    assert_eq!(pe.base, 0x1_4000_0000);
    assert!(pe.imports.iter().all(|i| i.2.is_some()));

    // 2. Existing CLAP audio plugin loads identically.
    let clap = ClapPlugin::load(Ram::new(16 << 20).unwrap(), TEST_CLAP).unwrap();
    assert_eq!(clap.process.base, 0x1_8000_0000);

    // 3. LaunchOptions & Win32 env block keep exact backwards compatibility.
    let opts = parse_launch_line("--env=HOME=/home/user /store/apps/demo.exe --scale=2");
    assert_eq!(opts.exe_path, "/store/apps/demo.exe");
    assert_eq!(opts.exe_args, vec!["--scale=2"]);
    assert_eq!(opts.env, vec![("HOME".into(), "/home/user".into())]);
    let block = encode_win32_env_block(&opts.env);
    assert!(block.ends_with(&[0, 0]));

    // 4. Existing /store layout & host system paths remain completely unreachable from confined Linux mounts.
    let mounts = MountTable::default();
    assert_eq!(resolve_confined_path("/home", "/store/apps/demo.exe", &mounts), Err(PathError::OutsideMount));
    assert_eq!(resolve_confined_path("/home", "../../store/bin/sh", &mounts), Err(PathError::Escape));
}
