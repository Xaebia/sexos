//! SexOS: wakes `try_read` through an eventfd that the event source polls with the
//! console (sys_poll ends a wait at once when another thread writes the eventfd).

use std::sync::Arc;

extern "C" {
    fn sys_eventfd(initial: u64, flags: i16) -> i32;
    fn sys_write(fd: i32, buf: *const u8, len: usize) -> isize;
    fn sys_read(fd: i32, buf: *mut u8, len: usize) -> isize;
    fn sys_close(fd: i32) -> i32;
}

/// O_NONBLOCK as sex-std's eventfd takes it (Hermit's value).
const EFD_NONBLOCK: i16 = 0o4000;

#[derive(Debug)]
struct Fd(i32);

impl Drop for Fd {
    fn drop(&mut self) {
        unsafe { sys_close(self.0) };
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Waker {
    fd: Arc<Fd>,
}

impl Waker {
    pub(crate) fn new() -> std::io::Result<Self> {
        let fd = unsafe { sys_eventfd(0, EFD_NONBLOCK) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { fd: Arc::new(Fd(fd)) })
    }

    pub(crate) fn fd(&self) -> i32 {
        self.fd.0
    }

    /// Wake up the source's poll.
    pub(crate) fn wake(&self) -> std::io::Result<()> {
        let one = 1u64.to_ne_bytes();
        unsafe { sys_write(self.fd.0, one.as_ptr(), one.len()) };
        Ok(())
    }

    /// Empties the count so the next poll waits again.
    pub(crate) fn reset(&self) -> std::io::Result<()> {
        let mut count = [0u8; 8];
        unsafe { sys_read(self.fd.0, count.as_mut_ptr(), count.len()) };
        Ok(())
    }
}
