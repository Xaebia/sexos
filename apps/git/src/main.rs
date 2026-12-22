// SPDX-License-Identifier: GPL-3.0-only
//! `git` for SexOS, on gitoxide (the `gix` crate): pure Rust, no libgit2, no curl.
//!
//! Commands (the everyday subset, same words and output shape as git):
//!   git init [DIR]
//!   git clone URL [DIR]            (https:// through SexOS's TLS, http://, or a local path)
//!   git fetch [REMOTE]
//!   git push [-u] [-f|--force-with-lease] [-n] [-d] [REMOTE] [REFSPEC...]
//!   git remote [-v | add|get-url|set-url|remove] ...
//!   git status [-s]
//!   git diff [--staged|--cached] [--stat] [--] [PATH...]
//!   git add PATH...                (files or folders; `.` for everything)
//!   git commit -m MESSAGE [-a]
//!   git log [--oneline] [-n N] [REV]
//!   git branch [-d|-D|-m] [NAME [START]]
//!   git checkout [-b] [-f] BRANCH|REV [-- PATH...]
//!   git switch [-c] [-f] BRANCH
//!   git config KEY [VALUE]         (this repository's config)
//!   git rev-parse REV
//!   git --version
//!   git -C PATH ...                (run in PATH)
//!
//! The author is `user.name`/`user.email` from config, or GIT_AUTHOR_NAME/EMAIL.
#[cfg(target_os = "hermit")]
use sex_std as _;

mod commands;
mod diff;
mod push;

#[cfg(test)]
mod tests;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match commands::run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("fatal: {e}");
            // The causes too, so a failure on SexOS says which step refused.
            let mut cause = e.source();
            while let Some(c) = cause {
                eprintln!("  caused by: {c}");
                cause = c.source();
            }
            ExitCode::from(128)
        }
    }
}
