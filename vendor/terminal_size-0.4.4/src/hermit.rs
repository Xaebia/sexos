// SexOS: terminal size on std's Hermit target (SexOS's x86_64-sex-std.json).
use super::{Height, Width};
use std::os::hermit::io::AsFd;

extern "C" {
    // sex-std (crates/sex-std/src/sys.rs): TIOCGWINSZ fills `struct winsize` for the console.
    fn sys_ioctl(fd: i32, cmd: i32, argp: *mut core::ffi::c_void) -> i32;
}

const TIOCGWINSZ: i32 = 0x5413;

fn size_of_fd(fd: i32) -> Option<(Width, Height)> {
    let mut ws = [0u16; 4];
    if unsafe { sys_ioctl(fd, TIOCGWINSZ, ws.as_mut_ptr().cast()) } != 0 { return None; }
    let (rows, cols) = (ws[0], ws[1]);
    if rows > 0 && cols > 0 { Some((Width(cols), Height(rows))) } else { None }
}

/// The console's size, asked through standard output, then error, then input.
pub fn terminal_size() -> Option<(Width, Height)> {
    size_of_fd(1).or_else(|| size_of_fd(2)).or_else(|| size_of_fd(0))
}

/// The size of the terminal `fd` is, if it is one.
pub fn terminal_size_of<Fd: AsFd>(fd: Fd) -> Option<(Width, Height)> {
    use std::os::hermit::io::AsRawFd;
    size_of_fd(fd.as_fd().as_raw_fd())
}
