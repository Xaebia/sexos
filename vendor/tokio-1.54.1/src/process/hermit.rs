//! SexOS (std's Hermit target) asynchronous process handling.
//!
//! SexOS has no SIGCHLD and its child pipes are relay slots, not descriptors the
//! reactor can watch, so this follows the Windows design: pipe I/O runs on the
//! blocking pool (`io::blocking::Blocking`, like `tokio::io::stdin`), and waiting for
//! exit is a blocking-pool task that asks the child with `try_wait` and backs off from
//! 1 ms to 16 ms between asks. Dropping the wait (or the child) tells that task to stop.
//!
//! SexOS: added for tokio::process on SexOS (vendor/tokio-1.54.1/SEXOS_CHANGES.md).

use crate::io::{blocking::Blocking, AsyncRead, AsyncWrite, ReadBuf};
use crate::process::kill::Kill;
use crate::process::SpawnedChild;
use crate::blocking::JoinHandle;

use std::fmt;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::process::Stdio;
use std::process::{Child as StdChild, ExitStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

#[must_use = "futures do nothing unless polled"]
pub(crate) struct Child {
    child: Arc<Mutex<StdChild>>,
    id: u32,
    waiting: Option<Waiting>,
}

struct Waiting {
    task: JoinHandle<io::Result<ExitStatus>>,
    stop: Arc<AtomicBool>,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

impl fmt::Debug for Child {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("Child")
            .field("pid", &self.id)
            .field("waiting", &self.waiting.is_some())
            .finish()
    }
}

pub(crate) fn build_child(mut child: StdChild) -> io::Result<SpawnedChild> {
    let stdin = child.stdin.take().map(stdio).transpose()?;
    let stdout = child.stdout.take().map(stdio).transpose()?;
    let stderr = child.stderr.take().map(stdio).transpose()?;
    let id = child.id();

    Ok(SpawnedChild {
        child: Child {
            child: Arc::new(Mutex::new(child)),
            id,
            waiting: None,
        },
        stdin,
        stdout,
        stderr,
    })
}

fn lock(child: &Mutex<StdChild>) -> std::sync::MutexGuard<'_, StdChild> {
    child.lock().unwrap_or_else(|e| e.into_inner())
}

impl Child {
    pub(crate) fn id(&self) -> u32 {
        self.id
    }

    pub(crate) fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        lock(&self.child).try_wait()
    }
}

impl Kill for Child {
    fn kill(&mut self) -> io::Result<()> {
        lock(&self.child).kill()
    }
}

impl Future for Child {
    type Output = io::Result<ExitStatus>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let inner = Pin::get_mut(self);
        loop {
            if let Some(ref mut w) = inner.waiting {
                let res = match Pin::new(&mut w.task).poll(cx) {
                    Poll::Ready(Ok(res)) => res,
                    Poll::Ready(Err(e)) => Err(io::Error::new(io::ErrorKind::Other, e)),
                    Poll::Pending => return Poll::Pending,
                };
                inner.waiting = None;
                return Poll::Ready(res);
            }

            if let Some(status) = inner.try_wait()? {
                return Poll::Ready(Ok(status));
            }

            let child = inner.child.clone();
            let stop = Arc::new(AtomicBool::new(false));
            let stop2 = stop.clone();
            let task = crate::blocking::spawn_blocking(move || {
                let mut pause = 1u64;
                loop {
                    if let Some(status) = lock(&child).try_wait()? {
                        return Ok(status);
                    }
                    if stop2.load(Ordering::Acquire) {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "wait dropped"));
                    }
                    std::thread::sleep(Duration::from_millis(pause));
                    pause = (pause * 2).min(16);
                }
            });
            inner.waiting = Some(Waiting { task, stop });
        }
    }
}

/// One end of a child's stdin, stdout or stderr, read or written on the blocking pool.
pub(crate) struct ChildStdio<T> {
    io: Blocking<T>,
}

impl<T> fmt::Debug for ChildStdio<T> {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("ChildStdio").finish()
    }
}

pub(crate) type ChildStdin = ChildStdio<std::process::ChildStdin>;
pub(crate) type ChildStdout = ChildStdio<std::process::ChildStdout>;
pub(crate) type ChildStderr = ChildStdio<std::process::ChildStderr>;

impl<T> ChildStdio<T> {
    pub(super) fn into_stdio(self) -> io::Result<Stdio> {
        // SexOS child pipes are relay slots owned by the running read/write; they
        // cannot be handed on to another child yet.
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "SexOS: a tokio child pipe cannot be passed to another child",
        ))
    }
}

impl<T: io::Read + Unpin + Send + 'static> AsyncRead for ChildStdio<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_read(cx, buf)
    }
}

impl<T: io::Write + Unpin + Send + 'static> AsyncWrite for ChildStdio<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

pub(super) fn stdio<T>(io: T) -> io::Result<ChildStdio<T>> {
    // SAFETY: std's `Read` for a child pipe writes into the buffer it is given and
    // reports how many bytes it wrote; it never reads from it.
    let io = unsafe { Blocking::new(io) };
    Ok(ChildStdio { io })
}
