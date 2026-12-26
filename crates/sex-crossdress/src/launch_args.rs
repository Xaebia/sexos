// SPDX-License-Identifier: GPL-3.0-only
//! Launch argument and Win32 environment block parser for Crossdress (`apps/sexport` -> `apps/crossdress`).
//!
//! Parses Sexport's `--profile=...`, `--vk-icd=...`, `--dxvk-conf=...`,
//! `--cache-dir=...`, `--fullscreen`, `--env=KEY=VALUE`, and the positional guest
//! `.exe` + arguments, and encodes the Windows UTF-16LE `RTL_USER_PROCESS_PARAMETERS`
//! environment block so DXVK / vkd3d-proton / Win32 games see every override.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaunchOptions {
    pub exe_path: String,
    pub exe_args: Vec<String>,
    pub profile: Option<String>,
    pub vk_icd: Option<String>,
    pub dxvk_conf: Option<String>,
    pub cache_dir: Option<String>,
    pub fullscreen: bool,
    pub env: Vec<(String, String)>,
}

/// Splits a command line string into words, preserving single- and double-quoted tokens.
pub fn split_shell_words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;

    for ch in line.chars() {
        match quote {
            Some(q) if ch == q => {
                quote = None;
                in_token = true;
            }
            Some(_) => {
                cur.push(ch);
                in_token = true;
            }
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
                in_token = true;
            }
            None if ch.is_ascii_whitespace() => {
                if in_token {
                    out.push(core::mem::take(&mut cur));
                    in_token = false;
                }
            }
            None => {
                cur.push(ch);
                in_token = true;
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

fn upsert_env(env: &mut Vec<(String, String)>, key: &str, val: &str) {
    if key.is_empty() {
        return;
    }
    if let Some(slot) = env.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
        slot.1 = String::from(val);
    } else {
        env.push((String::from(key), String::from(val)));
    }
}

/// Parses Crossdress launch arguments emitted by `sexport` or typed directly.
pub fn parse_launch_line(line: &str) -> LaunchOptions {
    let mut opts = LaunchOptions::default();
    let words = split_shell_words(line);
    let mut i = 0;
    let mut end_of_flags = false;

    while i < words.len() {
        let w = &words[i];
        if !end_of_flags && opts.exe_path.is_empty() && w == "--" {
            end_of_flags = true;
            i += 1;
            continue;
        }
        if !end_of_flags && opts.exe_path.is_empty() && w.starts_with("--") {
            if let Some(v) = w.strip_prefix("--profile=") {
                opts.profile = Some(String::from(v));
            } else if let Some(v) = w.strip_prefix("--vk-icd=") {
                opts.vk_icd = Some(String::from(v));
            } else if let Some(v) = w.strip_prefix("--dxvk-conf=") {
                opts.dxvk_conf = Some(String::from(v));
            } else if let Some(v) = w.strip_prefix("--cache-dir=") {
                opts.cache_dir = Some(String::from(v));
            } else if w == "--fullscreen" {
                opts.fullscreen = true;
            } else if let Some(kv) = w.strip_prefix("--env=") {
                if let Some((k, v)) = kv.split_once('=') {
                    upsert_env(&mut opts.env, k, v);
                }
            } else if w == "--env" {
                if let Some(kv) = words.get(i + 1) {
                    if let Some((k, v)) = kv.split_once('=') {
                        upsert_env(&mut opts.env, k, v);
                    }
                    i += 1;
                }
            }
            i += 1;
            continue;
        }

        if opts.exe_path.is_empty() {
            opts.exe_path = w.clone();
        } else {
            opts.exe_args.push(w.clone());
        }
        i += 1;
    }

    // Backfill standard DXVK/Vulkan environment keys from explicit flags if not already overridden.
    if let Some(ref icd) = opts.vk_icd {
        if !opts.env.iter().any(|(k, _)| k.eq_ignore_ascii_case("VK_ICD_FILENAMES")) {
            upsert_env(&mut opts.env, "VK_ICD_FILENAMES", icd);
        }
        if !opts.env.iter().any(|(k, _)| k.eq_ignore_ascii_case("VK_DRIVER_FILES")) {
            upsert_env(&mut opts.env, "VK_DRIVER_FILES", icd);
        }
    }
    if let Some(ref conf) = opts.dxvk_conf {
        if !opts.env.iter().any(|(k, _)| k.eq_ignore_ascii_case("DXVK_CONFIG_FILE")) {
            upsert_env(&mut opts.env, "DXVK_CONFIG_FILE", conf);
        }
    }
    if let Some(ref cache) = opts.cache_dir {
        if !opts.env.iter().any(|(k, _)| k.eq_ignore_ascii_case("DXVK_STATE_CACHE_PATH")) {
            upsert_env(&mut opts.env, "DXVK_STATE_CACHE_PATH", &format!("{cache}/dxvk"));
        }
    }
    if opts.fullscreen && !opts.env.iter().any(|(k, _)| k.eq_ignore_ascii_case("DXVK_FULLSCREEN")) {
        upsert_env(&mut opts.env, "DXVK_FULLSCREEN", "1");
    }

    opts
}

/// Builds a Windows guest command line string from parsed `LaunchOptions`.
pub fn build_guest_cmdline(opts: &LaunchOptions) -> String {
    let exe = if opts.exe_path.is_empty() {
        "crossdress_guest.exe"
    } else {
        opts.exe_path.as_str()
    };
    let mut cmd = if exe.contains(' ') {
        format!("\"{exe}\"")
    } else {
        String::from(exe)
    };
    for arg in &opts.exe_args {
        cmd.push(' ');
        if arg.contains(' ') {
            cmd.push('"');
            cmd.push_str(arg);
            cmd.push('"');
        } else {
            cmd.push_str(arg);
        }
    }
    cmd
}

/// Encodes `(KEY, VALUE)` pairs into a Win32 double-NUL-terminated UTF-16LE environment block.
pub fn encode_win32_env_block(env: &[(String, String)]) -> Vec<u8> {
    let mut base: Vec<(String, String)> = alloc::vec![
        (String::from("PATH"), String::from("C:\\windows\\system32;C:\\windows")),
        (String::from("SystemRoot"), String::from("C:\\windows")),
        (String::from("WINEDEBUG"), String::from("-all")),
    ];
    for (k, v) in env {
        upsert_env(&mut base, k, v);
    }

    let mut out = Vec::new();
    for (k, v) in base {
        let entry = format!("{k}={v}");
        for u in entry.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sexport_dxvk_launch_flags_env_and_exe_path() {
        let line = concat!(
            "--profile=dxvk ",
            "--vk-icd=/data/sexport/runtime/vulkan/icd.d/sexos_nvk_icd.json ",
            "--dxvk-conf=/data/sexport/runtime/dxvk/dxvk.conf ",
            "--cache-dir=/data/sexport/runtime/cache/elden-dx11 ",
            "--env=WINEDLLOVERRIDES=dxgi,d3d9,d3d10core,d3d11,winevulkan=n ",
            "--env=DXVK_HUD=fps ",
            "--fullscreen ",
            "\"/data/sexport/games/elden-dx11/My Game.exe\" ",
            "-novid -dx11"
        );
        let opts = parse_launch_line(line);
        assert_eq!(opts.profile.as_deref(), Some("dxvk"));
        assert_eq!(opts.exe_path, "/data/sexport/games/elden-dx11/My Game.exe");
        assert_eq!(opts.exe_args, alloc::vec!["-novid", "-dx11"]);
        assert!(opts.fullscreen);
        assert!(opts
            .env
            .iter()
            .any(|(k, v)| k == "WINEDLLOVERRIDES" && v == "dxgi,d3d9,d3d10core,d3d11,winevulkan=n"));
        assert!(opts
            .env
            .iter()
            .any(|(k, v)| k == "VK_ICD_FILENAMES" && v.ends_with("sexos_nvk_icd.json")));
        assert!(opts
            .env
            .iter()
            .any(|(k, v)| k == "DXVK_CONFIG_FILE" && v.ends_with("dxvk.conf")));
        assert!(opts.env.iter().any(|(k, v)| k == "DXVK_HUD" && v == "fps"));

        let cmd = build_guest_cmdline(&opts);
        assert_eq!(cmd, "\"/data/sexport/games/elden-dx11/My Game.exe\" -novid -dx11");

        let block = encode_win32_env_block(&opts.env);
        assert!(block.ends_with(&[0, 0, 0, 0]));
        let u16s: Vec<u16> = block
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let text = String::from_utf16_lossy(&u16s);
        assert!(text.contains("DXVK_HUD=fps\0"));
        assert!(text.contains("SystemRoot=C:\\windows\0"));
    }
}
