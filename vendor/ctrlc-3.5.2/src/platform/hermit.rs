// SexOS: Ctrl+C on std's Hermit target (SexOS's x86_64-sex-std.json).
//
// SexOS has no signals. Spindle's terminal tells the program about Ctrl+C through its
// console relay, which sex-std looks at whenever the program reads, writes or sleeps
// (and then ends the run with status 130). With a handler set, the waiting thread looks
// itself every 20 ms and takes the press first, so the handler runs instead, as SIGINT's
// handler would. A press can still end the run directly when another thread happens to
// look in the same moment.
use std::io;

pub type Error = io::Error;
/// Only Ctrl+C exists; there are no other signals to name.
pub type Signal = i32;

#[inline]
pub unsafe fn init_os_handler(_overwrite: bool) -> Result<(), Error> { Ok(()) }

#[inline]
pub unsafe fn block_ctrl_c() -> Result<(), Error> {
    loop {
        if sex_std::terminal::interrupted() { return Ok(()); }
        // A pause that is not a std sleep: std's sleep is itself a place where sex-std
        // ends the run on Ctrl+C, before this thread could hand it to the handler.
        let until = std::time::Instant::now() + std::time::Duration::from_millis(20);
        while std::time::Instant::now() < until { std::thread::yield_now(); }
    }
}
