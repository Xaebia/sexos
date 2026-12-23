//! Main entrypoint for the application.

use bottom::{reset_stdout, start_bottom};
#[cfg(target_os = "hermit")]
use sex_std as _; // SexOS: links the program entry

fn main() -> anyhow::Result<()> {
    let mut run_error_hook = false;

    start_bottom(&mut run_error_hook).inspect_err(|_| {
        if run_error_hook {
            reset_stdout();
        }
    })
}
