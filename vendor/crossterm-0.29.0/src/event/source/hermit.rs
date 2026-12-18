//! SexOS: events from the console (fd 0) on std's Hermit target. sex-std's sys_poll
//! says when typed bytes wait (raw mode hands them over as typed); the bytes go through
//! the Unix parser (`event/sys/unix/parse.rs`), since Spindle speaks the same VT
//! sequences. There is no SIGWINCH: the terminal's resize count is looked at between
//! short waits, and a change becomes `Event::Resize`.

use std::{collections::VecDeque, io, time::Duration};

use crate::event::timeout::PollTimeout;
use crate::event::Event;
#[cfg(feature = "event-stream")]
use crate::event::sys::Waker;
use crate::event::{source::EventSource, sys::unix::parse::parse_event, InternalEvent};

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

const POLLIN: i16 = 0x1;

extern "C" {
    fn sys_poll(fds: *mut PollFd, n: usize, timeout: i32) -> i32;
    fn sys_read(fd: i32, buf: *mut u8, len: usize) -> isize;
}

/// How long one wait lasts before the resize count is looked at again.
const RESIZE_LOOK: Duration = Duration::from_millis(50);

const TTY_BUFFER_SIZE: usize = 1_024;

pub(crate) struct UnixInternalEventSource {
    parser: Parser,
    tty_buffer: [u8; TTY_BUFFER_SIZE],
    size_changes: u32,
    #[cfg(feature = "event-stream")]
    waker: Waker,
}

impl UnixInternalEventSource {
    pub fn new() -> io::Result<Self> {
        Ok(UnixInternalEventSource {
            parser: Parser::default(),
            tty_buffer: [0u8; TTY_BUFFER_SIZE],
            size_changes: sex_std::terminal::size_changes(),
            #[cfg(feature = "event-stream")]
            waker: Waker::new()?,
        })
    }
}

impl EventSource for UnixInternalEventSource {
    fn try_read(&mut self, timeout: Option<Duration>) -> io::Result<Option<InternalEvent>> {
        let timeout = PollTimeout::new(timeout);

        loop {
            if let Some(event) = self.parser.next() {
                return Ok(Some(event));
            }

            let changes = sex_std::terminal::size_changes();
            if changes != self.size_changes {
                self.size_changes = changes;
                let (cols, rows) = sex_std::terminal::size();
                return Ok(Some(InternalEvent::Event(Event::Resize(cols, rows))));
            }

            let wait = match timeout.leftover() {
                Some(left) => left.min(RESIZE_LOOK),
                None => RESIZE_LOOK,
            };
            let mut fds = [
                PollFd { fd: 0, events: POLLIN, revents: 0 },
                #[cfg(feature = "event-stream")]
                PollFd { fd: self.waker.fd(), events: POLLIN, revents: 0 },
            ];
            let n = unsafe { sys_poll(fds.as_mut_ptr(), fds.len(), wait.as_millis() as i32) };
            if n < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }

            #[cfg(feature = "event-stream")]
            if fds[1].revents & POLLIN != 0 {
                self.waker.reset()?;
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Poll operation was woken up by `Waker::wake`",
                ));
            }

            if fds[0].revents & POLLIN != 0 {
                let read = unsafe { sys_read(0, self.tty_buffer.as_mut_ptr(), TTY_BUFFER_SIZE) };
                if read > 0 {
                    let read = read as usize;
                    self.parser.advance(&self.tty_buffer[..read], read == TTY_BUFFER_SIZE);
                    if let Some(event) = self.parser.next() {
                        return Ok(Some(event));
                    }
                }
            }

            if timeout.elapsed() {
                return Ok(None);
            }
        }
    }

    #[cfg(feature = "event-stream")]
    fn waker(&self) -> Waker {
        self.waker.clone()
    }
}

// The same byte-to-event parser as the Unix sources.
#[derive(Debug)]
struct Parser {
    buffer: Vec<u8>,
    internal_events: VecDeque<InternalEvent>,
}

impl Default for Parser {
    fn default() -> Self {
        Parser { buffer: Vec::with_capacity(256), internal_events: VecDeque::with_capacity(128) }
    }
}

impl Parser {
    fn advance(&mut self, buffer: &[u8], more: bool) {
        for (idx, byte) in buffer.iter().enumerate() {
            let more = idx + 1 < buffer.len() || more;
            self.buffer.push(*byte);
            match parse_event(&self.buffer, more) {
                Ok(Some(ie)) => {
                    self.internal_events.push_back(ie);
                    self.buffer.clear();
                }
                Ok(None) => {}
                Err(_) => self.buffer.clear(),
            }
        }
    }
}

impl Iterator for Parser {
    type Item = InternalEvent;

    fn next(&mut self) -> Option<Self::Item> {
        self.internal_events.pop_front()
    }
}
