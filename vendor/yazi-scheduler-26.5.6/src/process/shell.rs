use std::{ffi::OsString, process::Stdio};

use anyhow::Result;
use tokio::process::{Child, Command};
use yazi_fs::Cwd;
use yazi_shared::url::{AsUrl, UrlBuf, UrlCow};

pub(crate) struct ShellOpt {
	pub(crate) cwd:    UrlBuf,
	pub(crate) cmd:    OsString,
	pub(crate) args:   Vec<UrlCow<'static>>,
	pub(crate) piped:  bool,
	pub(crate) orphan: bool,
}

impl ShellOpt {
	#[inline]
	fn stdio(&self) -> Stdio {
		if self.orphan {
			Stdio::null()
		} else if self.piped {
			Stdio::piped()
		} else {
			Stdio::inherit()
		}
	}
}

pub(crate) async fn shell(opt: ShellOpt) -> Result<Child> {
	tokio::task::spawn_blocking(move || {
		let cwd = Cwd::ensure(opt.cwd.as_url());

		#[cfg(unix)]
		return Ok(unsafe {
			use yazi_fs::FsUrl;
			use yazi_shared::url::AsUrl;

			Command::new("sh")
				.stdin(opt.stdio())
				.stdout(opt.stdio())
				.stderr(opt.stdio())
				.arg("-c")
				.arg(opt.cmd)
				// TODO: remove
				.args(opt.args.iter().map(|u| u.as_url().unified_path_str()))
				.current_dir(cwd)
				.kill_on_drop(!opt.orphan)
				.pre_exec(move || {
					if (opt.piped || opt.orphan) && libc::setsid() < 0 {
						return Err(std::io::Error::last_os_error());
					}
					Ok(())
				})
				.spawn()?
		});

		// SexOS: there is no `sh`. The command's words run directly: the first is the
		// program, `$@` (or `"$@"`) stands for the selected files and `$1`.. for one each,
		// `$0` for the first; quotes group words. Pipes, `&&` and variables need a shell.
		#[cfg(target_os = "hermit")]
		return Ok({
			use yazi_fs::FsUrl;
			use yazi_shared::url::AsUrl;

			let files: Vec<String> =
				opt.args.iter().map(|u| u.as_url().unified_path_str().to_string_lossy().into_owned()).collect();
			let mut words = Vec::new();
			for w in sexos_words(&opt.cmd.to_string_lossy()) {
				match w.as_str() {
					"$@" | "$*" => words.extend(files.iter().cloned()),
					_ if w.len() > 1 && w.starts_with('$') && w[1..].bytes().all(|b| b.is_ascii_digit()) => {
						let n: usize = w[1..].parse().unwrap_or(0);
						words.extend(files.get(n.saturating_sub(if n == 0 { 0 } else { 1 })).cloned());
					}
					_ => words.push(w),
				}
			}
			let Some((program, rest)) = words.split_first() else {
				return Err(anyhow::anyhow!("empty command"));
			};
			Command::new(program)
				.stdin(opt.stdio())
				.stdout(opt.stdio())
				.stderr(opt.stdio())
				.args(rest)
				.current_dir(cwd)
				.kill_on_drop(!opt.orphan)
				.spawn()?
		});

		#[cfg(windows)]
		return Ok(
			Command::new("cmd.exe")
				.stdin(opt.stdio())
				.stdout(opt.stdio())
				.stderr(opt.stdio())
				.env("=", r#""^\n\n""#)
				.raw_arg(r#"/Q /S /D /V:OFF /E:ON /C ""#)
				.raw_arg(opt.cmd)
				.raw_arg(r#"""#)
				.current_dir(cwd)
				.kill_on_drop(!opt.orphan)
				.spawn()?,
		);
	})
	.await?
}

/// SexOS: a command line split into words; single and double quotes group, a backslash
/// escapes the next character.
#[cfg(target_os = "hermit")]
fn sexos_words(line: &str) -> Vec<String> {
	let (mut out, mut cur, mut quote, mut any, mut esc) = (Vec::new(), String::new(), None, false, false);
	for c in line.chars() {
		if esc {
			cur.push(c);
			esc = false;
			continue;
		}
		match (quote, c) {
			(_, '\\') if quote != Some('\'') => esc = true,
			(None, '\'' | '"') => {
				quote = Some(c);
				any = true;
			}
			(Some(q), c) if c == q => quote = None,
			(None, c) if c.is_whitespace() => {
				if any || !cur.is_empty() {
					out.push(std::mem::take(&mut cur));
				}
				any = false;
			}
			(_, c) => cur.push(c),
		}
	}
	if any || !cur.is_empty() {
		out.push(cur);
	}
	out
}
