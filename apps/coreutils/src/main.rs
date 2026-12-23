// uutils coreutils 0.13.0 as one SexOS program (lane L20).
//
// `coreutils UTIL ARGS...` runs one utility. A program started under a utility's
// own name runs that utility.
//
// Typed in Spindle (`cp a b`, `head -n 3 notes.txt`), the line becomes
// `coreutils --sexos-shell @/ @CWD UTIL ARGS...`: the person's shell hands the run
// the whole filesystem (`@/`, what Spindle's own `rm` and `mv` reach) and its working
// folder. A SexOS program sees its own folder as `/` and reaches the person's files
// only through such grants, spelled `@/path`; so here the working folder becomes
// CWD and every absolute path the person typed (`/media/sd/a.txt`, `--target=/x`)
// is spelled `@/media/sd/a.txt`. Utilities whose words are text, not paths (echo,
// tr, seq...), get their words unchanged. Utilities left out need what SexOS does not
// have (symbolic links, mount tables, inode numbers, process ids): ln, ls
// (eza and the shell's ls), df, du (dust), touch, split, env.

#[cfg(target_os = "hermit")]
use sex_std as _;

use std::ffi::OsString;
use std::io::Write;
use std::path::Path;

type UMain = fn(std::vec::IntoIter<OsString>) -> i32;

const UTILS: &[(&str, UMain)] = &[
    ("base32", uu_base32::uumain),
    ("base64", uu_base64::uumain),
    ("basename", uu_basename::uumain),
    ("cat", uu_cat::uumain),
    ("cksum", uu_cksum::uumain),
    ("comm", uu_comm::uumain),
    ("cp", uu_cp::uumain),
    ("cut", uu_cut::uumain),
    ("dirname", uu_dirname::uumain),
    ("echo", uu_echo::uumain),
    ("expand", uu_expand::uumain),
    ("false", uu_false::uumain),
    ("fmt", uu_fmt::uumain),
    ("fold", uu_fold::uumain),
    ("head", uu_head::uumain),
    ("join", uu_join::uumain),
    ("mkdir", uu_mkdir::uumain),
    ("mv", uu_mv::uumain),
    ("nl", uu_nl::uumain),
    ("numfmt", uu_numfmt::uumain),
    ("od", uu_od::uumain),
    ("paste", uu_paste::uumain),
    ("printf", uu_printf::uumain),
    ("pwd", uu_pwd::uumain),
    ("readlink", uu_readlink::uumain),
    ("realpath", uu_realpath::uumain),
    ("rm", uu_rm::uumain),
    ("rmdir", uu_rmdir::uumain),
    ("seq", uu_seq::uumain),
    ("shuf", uu_shuf::uumain),
    ("sleep", uu_sleep::uumain),
    ("sort", uu_sort::uumain),
    ("sum", uu_sum::uumain),
    ("tac", uu_tac::uumain),
    ("tail", uu_tail::uumain),
    ("tee", uu_tee::uumain),
    ("tr", uu_tr::uumain),
    ("true", uu_true::uumain),
    ("truncate", uu_truncate::uumain),
    ("uniq", uu_uniq::uumain),
    ("unexpand", uu_unexpand::uumain),
    ("wc", uu_wc::uumain),
    ("yes", uu_yes::uumain),
    ("mktemp", uu_mktemp::uumain),
];

fn usage() {
    let names: Vec<&str> = UTILS.iter().map(|(n, _)| *n).collect();
    println!("coreutils {} (uutils) on SexOS", env!("CARGO_PKG_VERSION"));
    println!("usage: coreutils UTILITY [ARGS]...");
    println!("utilities: {}", names.join(" "));
}

fn find(name: &std::ffi::OsStr) -> Option<UMain> {
    let name = Path::new(name).file_name()?.to_str()?;
    UTILS.iter().find(|(n, _)| *n == name).map(|(_, f)| *f)
}

/// Utilities whose operands are text, never paths.
const TEXT_ONLY: &[&str] = &["basename", "dirname", "echo", "false", "numfmt", "printf", "seq", "sleep", "tr", "true", "yes"];

/// `coreutils --sexos-shell @/ @CWD UTIL ARGS...` (see the top of this file): the
/// working folder set, the shell words taken out, absolute paths spelled as grants.
fn shell_words(mut args: Vec<OsString>) -> Vec<OsString> {
    if args.get(1).map(|a| a.as_os_str()) != Some("--sexos-shell".as_ref()) { return args; }
    args.remove(1);
    let mut whole = false;
    while args.get(1).is_some_and(|a| a.as_encoded_bytes().starts_with(b"@")) {
        let grant = args.remove(1);
        if grant == "@/" { whole = true; continue; }
        if let Err(e) = std::env::set_current_dir(&grant) {
            eprintln!("coreutils: working folder {}: {e}", grant.to_string_lossy());
        }
    }
    let text = args.get(1).and_then(|u| u.to_str()).is_some_and(|u| TEXT_ONLY.contains(&u));
    if !whole || text { return args; }
    let granted = |w: &str| -> String {
        match w.split_once('=') {
            Some((opt, path)) if opt.starts_with("--") && path.starts_with('/') => format!("{opt}=@{path}"),
            _ if w.starts_with('/') => format!("@{w}"),
            _ => w.to_string(),
        }
    };
    args.into_iter().enumerate().map(|(i, a)| match (i, a.to_str()) {
        (0 | 1, _) | (_, None) => a,
        (_, Some(w)) => OsString::from(granted(w)),
    }).collect()
}

fn main() {
    let mut args: Vec<OsString> = shell_words(std::env::args_os().collect());
    // Started under a utility's own name, or as `coreutils UTIL ...` (on SexOS a
    // program's first word is always `program`).
    if args.first().and_then(|a| find(a)).is_none() && !args.is_empty() { args.remove(0); }
    let code = match args.first().map(|a| (a.clone(), find(a))) {
        Some((name, Some(util))) => {
            let name = Path::new(&name).file_name().unwrap_or(&name).to_string_lossy().into_owned();
            run(&name, util, args)
        }
        Some((name, None)) if name != "--help" && name != "-h" && name != "--list" => {
            eprintln!("coreutils: {}: no such utility", name.to_string_lossy());
            usage();
            1
        }
        _ => { usage(); 0 }
    };
    let _ = std::io::stdout().flush();
    std::process::exit(code);
}

/// `args[0]` is the utility's name, as uutils' own programs see it.
fn run(name: &str, util: UMain, args: Vec<OsString>) -> i32 {
    uucore::set_util_name(name);
    if let Err(e) = uucore::locale::setup_localization(uucore::get_canonical_util_name(&format!("uu_{name}"))) {
        eprintln!("coreutils: no messages for {name}: {e}");
    }
    util(args.into_iter())
}
