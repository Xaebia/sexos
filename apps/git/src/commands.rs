// SPDX-License-Identifier: GPL-3.0-only
//! The git commands, each on gix.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use gix::bstr::{BStr, BString, ByteSlice};
use gix::progress::Discard;

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

static INTERRUPT: AtomicBool = AtomicBool::new(false);

pub fn run(mut args: &[String]) -> Res<u8> {
    // SexOS: `--trace` (first) writes each step of a clone or fetch, and each HTTP request,
    // to stderr as `trace: ...` lines (the gate reads them when a step stops).
    if args.first().map(String::as_str) == Some("--trace") {
        TRACE.store(true, Ordering::Relaxed);
        gix_transport::client::blocking_io::http::sexos::TRACE.store(true, Ordering::Relaxed);
        args = &args[1..];
    }
    // `-C PATH` (repeatable): run as if started in PATH.
    while args.first().map(String::as_str) == Some("-C") {
        let dir = args.get(1).ok_or("option '-C' requires a value")?;
        std::env::set_current_dir(dir).map_err(|e| format!("cannot change to '{dir}': {e}"))?;
        args = &args[2..];
    }
    let Some((cmd, rest)) = args.split_first() else {
        usage();
        return Ok(1);
    };
    match cmd.as_str() {
        "--version" | "version" => {
            println!("git version 2.47.0 (gitoxide gix {}, SexOS)", GIX_VERSION);
            Ok(0)
        }
        "init" => init(rest),
        "clone" => clone(rest),
        "fetch" => fetch(rest),
        "push" => crate::push::run_push(&open()?, rest),
        "remote" => crate::push::run_remote(&open()?, rest),
        "status" => status(rest),
        "diff" => crate::diff::run(&open()?, rest),
        "add" => add(rest),
        "commit" => commit(rest),
        "log" => log(rest),
        "branch" => branch(rest),
        "checkout" => checkout(rest),
        "switch" => switch(rest),
        "config" => config(rest),
        "rev-parse" => rev_parse(rest),
        "help" | "--help" | "-h" => {
            usage();
            Ok(0)
        }
        other => {
            eprintln!("git: '{other}' is not a git command here. See 'git --help'.");
            Ok(1)
        }
    }
}

const GIX_VERSION: &str = "0.91";

fn usage() {
    println!("usage: git <command> [<args>]\n");
    println!("   init [DIR]            Create an empty repository");
    println!("   clone URL [DIR]       Clone a repository (https, http or a folder)");
    println!("   fetch [REMOTE]        Download objects and refs from a remote");
    println!("   push [OPTS] [REMOTE] [REFSPEC...]  Update remote refs and objects");
    println!("   remote [-v | add|get-url|set-url|remove]  Manage remotes");
    println!("   status [-s]           Show the working tree status");
    println!("   diff [--staged] [--stat] [PATH...]  Show changes");
    println!("   add PATH...           Add file contents to the index");
    println!("   commit -m MSG [-a]    Record changes to the repository");
    println!("   log [--oneline] [-n N] [REV]  Show commit logs");
    println!("   branch [-d|-D|-m] [NAME [START]]  List, create, rename or delete branches");
    println!("   checkout [-b] [-f] BRANCH|REV     Switch branches or restore files");
    println!("   switch [-c] [-f] BRANCH           Switch or create a branch");
    println!("   config KEY [VALUE]    Get or set a repository option");
    println!("   rev-parse REV         Print the object id REV names");
}

fn open() -> Res<gix::Repository> {
    Ok(gix::discover(".")?)
}

fn init(args: &[String]) -> Res<u8> {
    let dir = PathBuf::from(args.first().map_or(".", String::as_str));
    std::fs::create_dir_all(&dir)?;
    let repo = gix::init(&dir)?;
    println!("Initialized empty Git repository in {}", display_dir(repo.git_dir()));
    Ok(0)
}

fn display_dir(p: &Path) -> String {
    let s = p.display().to_string();
    if s.ends_with('/') { s } else { s + "/" }
}

fn default_dir(url: &str) -> String {
    let t = url.trim_end_matches('/');
    let last = t.rsplit(['/', ':']).next().unwrap_or(t);
    last.strip_suffix(".git").unwrap_or(last).to_string()
}

static TRACE: AtomicBool = AtomicBool::new(false);

fn trace(step: &str) {
    if TRACE.load(Ordering::Relaxed) {
        eprintln!("trace: {step}");
    }
}

fn clone(args: &[String]) -> Res<u8> {
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let Some(url) = pos.first() else {
        eprintln!("usage: git clone URL [DIR]");
        return Ok(129);
    };
    let dir = pos.get(1).map(|s| s.to_string()).unwrap_or_else(|| default_dir(url));
    if Path::new(&dir).exists() && std::fs::read_dir(&dir)?.next().is_some() {
        eprintln!("fatal: destination path '{dir}' already exists and is not an empty directory.");
        return Ok(128);
    }
    println!("Cloning into '{dir}'...");
    let url = url.as_str();
    // Not `gix::prepare_clone`: it asks the `git` program for its installation config
    // (`git config -lz --show-origin ...`), and on SexOS `git` is this program, which then
    // asks itself again without end. Same options, without the git binary.
    let mut prepare = gix::clone::PrepareFetch::new(
        url,
        &dir,
        gix::create::Kind::WithWorktree,
        gix::create::Options::default(),
        gix::open::Options::default_for_level(gix::sec::Trust::Full),
    )?;
    trace("clone: fetching");
    let (mut checkout, _outcome) = prepare.fetch_then_checkout(Discard, &INTERRUPT)?;
    trace("clone: fetched, checking out");
    let (repo, _) = checkout.main_worktree(Discard, &INTERRUPT)?;
    trace("clone: checked out");
    let head = repo.head_id().ok().map(|id| id.shorten_or_id().to_string());
    let files = repo.index_or_empty()?.entries().len();
    match head {
        Some(h) => println!("Checked out {files} files at {h}."),
        None => println!("warning: You appear to have cloned an empty repository."),
    }
    Ok(0)
}

fn fetch(args: &[String]) -> Res<u8> {
    let repo = open()?;
    let name = args.iter().find(|a| !a.starts_with('-')).map_or("origin", String::as_str);
    let remote = repo.find_remote(name)?;
    let outcome = remote
        .connect(gix::remote::Direction::Fetch)?
        .prepare_fetch(Discard, Default::default())?
        .receive(Discard, &INTERRUPT)?;
    use gix::remote::fetch::Status;
    let update_refs = match &outcome.status {
        Status::NoPackReceived { update_refs, .. } | Status::Change { update_refs, .. } => update_refs,
    };
    if update_refs.edits.is_empty() {
        println!("Already up to date with {name}.");
    }
    for edit in &update_refs.edits {
        println!(" * {}", edit.name.shorten());
    }
    Ok(0)
}

fn status(args: &[String]) -> Res<u8> {
    let short = args.iter().any(|a| a == "-s" || a == "--short" || a == "--porcelain");
    let repo = open()?;
    let mut lines: Vec<(BString, String)> = Vec::new();
    let iter = repo.status(Discard)?.untracked_files(gix::status::UntrackedFiles::Files).into_iter(None)?;
    for item in iter {
        let item = item?;
        match item {
            gix::status::Item::TreeIndex(change) => {
                use gix::diff::index::ChangeRef;
                let (code, path) = match change {
                    ChangeRef::Addition { location, .. } => ("A ", location.into_owned()),
                    ChangeRef::Deletion { location, .. } => ("D ", location.into_owned()),
                    ChangeRef::Modification { location, .. } => ("M ", location.into_owned()),
                    ChangeRef::Rewrite { location, .. } => ("R ", location.into_owned()),
                };
                lines.push((path, code.to_string()));
            }
            gix::status::Item::IndexWorktree(item) => {
                use gix::status::index_worktree::iter::Summary;
                let code = match item.summary() {
                    Some(Summary::Added) => "??",
                    Some(Summary::Removed) => " D",
                    Some(Summary::Modified) | Some(Summary::TypeChange) => " M",
                    Some(Summary::Renamed) => " R",
                    Some(Summary::Copied) => " C",
                    Some(Summary::IntentToAdd) => " A",
                    Some(Summary::Conflict) => "UU",
                    None => continue,
                };
                lines.push((item.rela_path().to_owned(), code.to_string()));
            }
        }
    }
    lines.sort();
    let branch = repo.head_name()?.map(|n| n.shorten().to_string()).unwrap_or_else(|| "HEAD (no branch)".into());
    if short {
        for (path, code) in &lines {
            println!("{code} {path}");
        }
        return Ok(0);
    }
    println!("On branch {branch}");
    if lines.is_empty() {
        println!("nothing to commit, working tree clean");
        return Ok(0);
    }
    let staged: Vec<_> = lines.iter().filter(|(_, c)| !c.starts_with(' ') && c != "??").collect();
    let changed: Vec<_> = lines.iter().filter(|(_, c)| c.starts_with(' ')).collect();
    let untracked: Vec<_> = lines.iter().filter(|(_, c)| c == "??").collect();
    let word = |c: &str| match c.trim() {
        "A" => "new file:",
        "D" => "deleted:",
        "R" => "renamed:",
        _ => "modified:",
    };
    if !staged.is_empty() {
        println!("Changes to be committed:");
        for (p, c) in staged {
            println!("\t{:<12}{p}", word(c));
        }
    }
    if !changed.is_empty() {
        println!("Changes not staged for commit:");
        for (p, c) in changed {
            println!("\t{:<12}{p}", word(c));
        }
    }
    if !untracked.is_empty() {
        println!("Untracked files:");
        for (p, _) in untracked {
            println!("\t{p}");
        }
    }
    Ok(0)
}

/// Every file under `path` (relative to the work tree), skipping `.git`.
fn files_under(root: &Path, rel: &Path, out: &mut Vec<PathBuf>) -> Res<()> {
    let full = root.join(rel);
    let md = std::fs::symlink_metadata(&full)?;
    if md.is_dir() {
        for e in std::fs::read_dir(&full)? {
            let e = e?;
            if e.file_name() == ".git" {
                continue;
            }
            let r = if rel.as_os_str().is_empty() || rel == Path::new(".") { PathBuf::from(e.file_name()) } else { rel.join(e.file_name()) };
            files_under(root, &r, out)?;
        }
    } else {
        out.push(rel.to_path_buf());
    }
    Ok(())
}

fn rel_to_bstr(p: &Path) -> BString {
    let s = p.to_string_lossy().replace('\\', "/");
    s.trim_start_matches("./").to_string().into()
}

fn add(args: &[String]) -> Res<u8> {
    let repo = open()?;
    let root = repo.workdir().ok_or("this operation must be run in a work tree")?.to_path_buf();
    let cwd = std::env::current_dir()?;
    let prefix = cwd.strip_prefix(&root).map(Path::to_path_buf).unwrap_or_default();
    let mut index = repo.open_index().or_else(|_| -> Res<_> {
        Ok(gix::index::File::from_state(gix::index::State::new(repo.object_hash()), repo.index_path()))
    })?;
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if paths.is_empty() {
        eprintln!("Nothing specified, nothing added.");
        return Ok(0);
    }
    let mut files = Vec::new();
    for p in paths {
        let rel = prefix.join(p);
        let rel = if rel.as_os_str() == "." { PathBuf::new() } else { rel };
        if !root.join(&rel).exists() {
            // A path the index has but the disk doesn't: staged as deleted.
            let key = rel_to_bstr(&rel);
            let before = index.entries().len();
            index.remove_entries(|_, path, _| path == key.as_bstr() || path.starts_with(format!("{key}/").as_bytes()));
            if index.entries().len() == before {
                eprintln!("fatal: pathspec '{p}' did not match any files");
                return Ok(128);
            }
            continue;
        }
        files_under(&root, &rel, &mut files)?;
    }
    for rel in files {
        let full = root.join(&rel);
        let data = std::fs::read(&full)?;
        let id = repo.write_blob(&data)?.detach();
        let md = std::fs::symlink_metadata(&full)?;
        let stat = gix::index::entry::Stat::from_fs(&gix::index::fs::Metadata::from_path_no_follow(&full)?)?;
        let mode = if is_executable(&md) { gix::index::entry::Mode::FILE_EXECUTABLE } else { gix::index::entry::Mode::FILE };
        let key = rel_to_bstr(&rel);
        match index.entry_index_by_path(key.as_bstr()) {
            Ok(i) => {
                let e = &mut index.entries_mut()[i];
                e.id = id;
                e.stat = stat;
                e.mode = mode;
            }
            Err(_) => index.dangerously_push_entry(stat, id, gix::index::entry::Flags::empty(), mode, key.as_bstr()),
        }
    }
    index.sort_entries();
    index.write(Default::default(), gix_fs::SharedPermissions::Umask)?;
    Ok(0)
}

#[cfg(unix)]
fn is_executable(md: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    md.permissions().mode() & 0o111 != 0
}
#[cfg(not(unix))]
fn is_executable(_: &std::fs::Metadata) -> bool {
    false
}

fn signature(repo: &gix::Repository, who: &str) -> Res<(String, String)> {
    let env = |k: &str| std::env::var(format!("GIT_{who}_{k}")).ok().filter(|v| !v.is_empty());
    let cfg = repo.config_snapshot();
    let name = env("NAME").or_else(|| cfg.string("user.name").map(|s| s.to_string()));
    let email = env("EMAIL").or_else(|| cfg.string("user.email").map(|s| s.to_string()));
    match (name, email) {
        (Some(n), Some(e)) => Ok((n, e)),
        _ => Err("Author identity unknown\n\n*** Please tell me who you are.\n\nRun\n\n  git config user.email \"you@example.com\"\n  git config user.name \"Your Name\"\n\nto set your identity for this repository.".into()),
    }
}

fn commit(args: &[String]) -> Res<u8> {
    let repo = open()?;
    let mut message = None;
    let mut all = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--message" => {
                message = args.get(i + 1).cloned();
                i += 1;
            }
            "-a" | "--all" => all = true,
            "-am" => {
                all = true;
                message = args.get(i + 1).cloned();
                i += 1;
            }
            s if s.starts_with("-m") => message = Some(s[2..].to_string()),
            _ => {}
        }
        i += 1;
    }
    let Some(message) = message else {
        eprintln!("error: commit needs a message: git commit -m MESSAGE");
        return Ok(1);
    };
    if all {
        // Every tracked file as it is on disk now (deleted ones leave the index).
        let index = repo.index_or_empty()?;
        let tracked: Vec<String> = index.entries().iter().map(|e| e.path(&index).to_string()).collect();
        drop(index);
        let root = repo.workdir().ok_or("no work tree")?.to_path_buf();
        let saved = std::env::current_dir()?;
        std::env::set_current_dir(&root)?;
        let r = add(&tracked);
        std::env::set_current_dir(saved)?;
        r?;
    }
    let repo = open()?;
    let index = repo.index_or_empty()?;
    let mut editor = repo.edit_tree(gix::ObjectId::empty_tree(repo.object_hash()))?;
    for e in index.entries() {
        let kind = match e.mode {
            m if m == gix::index::entry::Mode::FILE_EXECUTABLE => gix::object::tree::EntryKind::BlobExecutable,
            m if m == gix::index::entry::Mode::SYMLINK => gix::object::tree::EntryKind::Link,
            m if m == gix::index::entry::Mode::COMMIT => gix::object::tree::EntryKind::Commit,
            _ => gix::object::tree::EntryKind::Blob,
        };
        editor.upsert(e.path(&index), kind, e.id)?;
    }
    let tree = editor.write()?.detach();
    let parent = repo.head_id().ok().map(|id| id.detach());
    if let Some(p) = parent {
        if repo.find_commit(p)?.tree_id()?.detach() == tree {
            let branch = repo.head_name()?.map(|n| n.shorten().to_string()).unwrap_or_default();
            println!("On branch {branch}\nnothing to commit, working tree clean");
            return Ok(1);
        }
    }
    let (an, ae) = signature(&repo, "AUTHOR")?;
    let (cn, ce) = signature(&repo, "COMMITTER").unwrap_or((an.clone(), ae.clone()));
    let now = gix::date::Time::now_local_or_utc();
    let mut time_buf = gix::date::parse::TimeBuf::default();
    let time = now.to_str(&mut time_buf);
    let author = gix::actor::SignatureRef { name: an.as_str().into(), email: ae.as_str().into(), time };
    let committer = gix::actor::SignatureRef { name: cn.as_str().into(), email: ce.as_str().into(), time };
    let mut msg = message.trim_end().to_string();
    msg.push('\n');
    let id = repo.commit_as(committer, author, "HEAD", &msg, tree, parent)?;
    let branch = repo.head_name()?.map(|n| n.shorten().to_string()).unwrap_or_else(|| "HEAD".into());
    let root = if parent.is_none() { " (root-commit)" } else { "" };
    println!("[{branch}{root} {}] {}", id.shorten_or_id(), msg.lines().next().unwrap_or(""));
    Ok(0)
}

fn log(args: &[String]) -> Res<u8> {
    let repo = open()?;
    let oneline = args.iter().any(|a| a == "--oneline");
    let mut limit = usize::MAX;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-n" {
            limit = args.get(i + 1).and_then(|n| n.parse().ok()).unwrap_or(limit);
            i += 1;
        } else if let Some(n) = a.strip_prefix("-n").or_else(|| a.strip_prefix('-')).and_then(|n| n.parse().ok()) {
            limit = n;
        }
        i += 1;
    }
    let rev = args.iter().enumerate().find(|(i, a)| {
        !a.starts_with('-') && !(i > &0 && args[i - 1] == "-n")
    });
    let start = match rev {
        Some((_, r)) => Ok(repo.rev_parse_single(r.as_str())?),
        None => repo.head_id().map_err(|e| e.to_string()),
    };
    let head = match start {
        Ok(id) => id,
        Err(_) => {
            let b = repo.head_name()?.map(|n| n.shorten().to_string()).unwrap_or_default();
            eprintln!("fatal: your current branch '{b}' does not have any commits yet");
            return Ok(128);
        }
    };
    for info in head.ancestors().all()?.take(limit) {
        let info = info?;
        let c = repo.find_commit(info.id)?;
        let msg = c.message_raw()?.to_str_lossy().to_string();
        if oneline {
            println!("{} {}", info.id().shorten_or_id(), msg.lines().next().unwrap_or(""));
        } else {
            let a = c.author()?;
            println!("commit {}", info.id);
            println!("Author: {} <{}>", a.name, a.email);
            println!("Date:   {}", a.time()?.format(gix::date::time::format::DEFAULT)?);
            println!();
            for l in msg.trim_end().lines() {
                println!("    {l}");
            }
            println!();
        }
    }
    Ok(0)
}

fn branch(args: &[String]) -> Res<u8> {
    let repo = open()?;
    let current = repo.head_name()?.map(|n| n.as_bstr().to_owned());
    let current_short = current.as_ref().map(|c| {
        let s: &BStr = c.as_ref();
        s.strip_prefix(b"refs/heads/").unwrap_or(s).to_str_lossy().into_owned()
    });
    if args.is_empty() || args == ["--list"] {
        let refs = repo.references()?;
        let mut names: Vec<(BString, bool)> = Vec::new();
        for r in refs.local_branches()? {
            let r = r?;
            let full = r.name().as_bstr().to_owned();
            let short = r.name().shorten().to_owned();
            names.push((short, current.as_ref() == Some(&full)));
        }
        if names.is_empty() {
            if let Some(c) = &current {
                let s: &BStr = c.as_ref();
                names.push((s.strip_prefix(b"refs/heads/").unwrap_or(s).into(), true));
            }
        }
        names.sort();
        for (n, cur) in names {
            println!("{} {n}", if cur { "*" } else { " " });
        }
        return Ok(0);
    }
    match args[0].as_str() {
        "-d" | "-D" | "--delete" => {
            let force = args[0] == "-D";
            let name = args.get(1).ok_or("branch name required")?;
            if current_short.as_deref() == Some(name.as_str()) {
                return Err(format!("cannot delete branch '{name}' checked out at current work tree").into());
            }
            let full = format!("refs/heads/{name}");
            let r = repo.find_reference(full.as_str())?;
            let target_id = r.id().detach();
            if !force {
                let head_id = repo.head_id()?.detach();
                if !crate::push::is_ancestor(&repo, target_id, head_id) {
                    return Err(format!("branch '{name}' is not fully merged; use -D to force delete").into());
                }
            }
            r.delete()?;
            println!("Deleted branch {name} (was {}).", &target_id.to_hex().to_string()[..7]);
            Ok(0)
        }
        "-m" | "-M" => {
            let force = args[0] == "-M";
            let (old_name, new_name) = match (args.get(1), args.get(2)) {
                (Some(old), Some(new)) => (old.clone(), new.clone()),
                (Some(new), None) => (current_short.clone().ok_or("HEAD is detached")?, new.clone()),
                _ => return Err("usage: git branch -m [OLD] NEW".into()),
            };
            let old_full = format!("refs/heads/{old_name}");
            let new_full = format!("refs/heads/{new_name}");
            let old_ref = repo.find_reference(old_full.as_str())?;
            let id = old_ref.id().detach();
            let prev = if force {
                gix::refs::transaction::PreviousValue::Any
            } else {
                gix::refs::transaction::PreviousValue::MustNotExist
            };
            repo.reference(new_full.as_str(), id, prev, format!("branch rename {old_name} -> {new_name}"))?;
            if current.as_ref().is_some_and(|c| c.as_bstr() == old_full.as_bytes()) {
                set_head_symref(&repo, &new_full)?;
            }
            if old_full != new_full {
                old_ref.delete()?;
            }
            Ok(0)
        }
        name => {
            if name.starts_with('-') {
                return Err(format!("unknown option '{name}' for git branch").into());
            }
            let start_id = match args.get(1) {
                Some(rev) => repo.rev_parse_single(rev.as_str())?.detach(),
                None => repo.head_id()?.detach(),
            };
            let full = format!("refs/heads/{name}");
            repo.reference(
                full.as_str(),
                start_id,
                gix::refs::transaction::PreviousValue::MustNotExist,
                "branch: Created",
            )?;
            Ok(0)
        }
    }
}

fn set_head_symref(repo: &gix::Repository, full_ref: &str) -> Res<()> {
    let head_path = repo.git_dir().join("HEAD");
    std::fs::write(head_path, format!("ref: {full_ref}\n"))?;
    Ok(())
}

fn collect_tree_entries(
    repo: &gix::Repository,
    tree_id: gix::ObjectId,
    prefix: &Path,
    out: &mut std::collections::BTreeMap<PathBuf, (gix::ObjectId, gix::object::tree::EntryKind)>,
) -> Res<()> {
    let tree = repo.find_tree(tree_id)?;
    for entry in tree.iter() {
        let entry = entry?;
        let name = entry.filename().to_str_lossy();
        let rel = if prefix.as_os_str().is_empty() {
            PathBuf::from(name.as_ref())
        } else {
            prefix.join(name.as_ref())
        };
        if entry.mode().is_tree() {
            collect_tree_entries(repo, entry.oid().to_owned(), &rel, out)?;
        } else if !entry.mode().is_commit() {
            out.insert(rel, (entry.oid().to_owned(), entry.mode().kind()));
        }
    }
    Ok(())
}

fn ensure_no_symlink_parents(root: &Path, rel: &Path) -> Res<()> {
    let mut cur = root.to_path_buf();
    let comps: Vec<_> = rel.components().collect();
    for c in comps.iter().take(comps.len().saturating_sub(1)) {
        cur.push(c);
        match std::fs::symlink_metadata(&cur) {
            Ok(md) if md.file_type().is_symlink() => {
                return Err(format!("refusing to write through symlink parent '{}'", cur.display()).into());
            }
            Ok(md) if !md.is_dir() => {
                return Err(format!("file '{}' blocks directory creation for '{}'", cur.display(), rel.display()).into());
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn read_worktree_entry(full: &Path) -> Res<Option<(Vec<u8>, bool)>> {
    match std::fs::symlink_metadata(full) {
        Ok(md) if md.file_type().is_symlink() => {
            let target = std::fs::read_link(full)?;
            Ok(Some((target.to_string_lossy().into_owned().into_bytes(), true)))
        }
        Ok(md) if md.is_dir() => Err(format!("directory '{}' conflicts with file checkout", full.display()).into()),
        Ok(_) => Ok(Some((std::fs::read(full)?, false))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn write_worktree_blob(full: &Path, data: &[u8], kind: gix::object::tree::EntryKind) -> Res<()> {
    if let Ok(md) = std::fs::symlink_metadata(full) {
        if md.is_dir() && !md.file_type().is_symlink() {
            std::fs::remove_dir_all(full)?;
        } else {
            // Unlink existing file or symlink so we never write through a symlink target.
            std::fs::remove_file(full)?;
        }
    }
    if kind == gix::object::tree::EntryKind::Link {
        #[cfg(unix)]
        {
            let target = std::str::from_utf8(data).map_err(|_| "non-UTF8 symlink target")?;
            std::os::unix::fs::symlink(target, full)?;
        }
        #[cfg(not(unix))]
        std::fs::write(full, data)?;
        return Ok(());
    }
    std::fs::write(full, data)?;
    #[cfg(unix)]
    if kind == gix::object::tree::EntryKind::BlobExecutable {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(full)?.permissions();
        perms.set_mode(perms.mode() | 0o111);
        std::fs::set_permissions(full, perms)?;
    }
    Ok(())
}

fn materialize_tree(repo: &gix::Repository, target_commit: gix::ObjectId, force: bool) -> Res<()> {
    let root = repo.workdir().ok_or("this operation must be run in a work tree")?.to_path_buf();
    let mut target_files = std::collections::BTreeMap::new();
    let tree_id = repo.find_commit(target_commit)?.tree_id()?.detach();
    collect_tree_entries(repo, tree_id, Path::new(""), &mut target_files)?;
    for rel in target_files.keys() {
        let rel_str = rel.to_string_lossy();
        let _ = crate::diff::validate_rel_path(&rel_str)?;
    }

    let cur_index = repo.index_or_empty()?;
    let mut old_tracked = std::collections::BTreeMap::new();
    for e in cur_index.entries() {
        let rel_str = e.path(&cur_index).to_str_lossy().into_owned();
        let rel = crate::diff::validate_rel_path(&rel_str)?;
        old_tracked.insert(rel, e.id);
    }

    if !force {
        for (rel, (new_id, _)) in &target_files {
            ensure_no_symlink_parents(&root, rel)?;
            let full = root.join(rel);
            let Some((disk, _is_link)) = read_worktree_entry(&full)? else { continue };
            match old_tracked.get(rel) {
                Some(old_id) if old_id == new_id => {}
                Some(old_id) => {
                    let disk_id = gix::objs::compute_hash(repo.object_hash(), gix::objs::Kind::Blob, &disk)?;
                    if &disk_id != old_id {
                        return Err(format!("your local changes to '{}' would be overwritten by checkout", rel.display()).into());
                    }
                }
                None => {
                    let disk_id = gix::objs::compute_hash(repo.object_hash(), gix::objs::Kind::Blob, &disk)?;
                    if &disk_id != new_id {
                        return Err(format!("untracked working tree file '{}' would be overwritten by checkout", rel.display()).into());
                    }
                }
            }
        }
    }

    // Remove tracked files no longer present in the target tree (never following symlinks).
    for rel in old_tracked.keys() {
        if !target_files.contains_key(rel) {
            if ensure_no_symlink_parents(&root, rel).is_err() {
                continue;
            }
            let full = root.join(rel);
            if let Ok(md) = std::fs::symlink_metadata(&full) {
                if !md.is_dir() || md.file_type().is_symlink() {
                    let _ = std::fs::remove_file(&full);
                }
                if let Some(mut dir) = full.parent() {
                    while dir != root && dir.starts_with(&root) {
                        if std::fs::remove_dir(dir).is_err() {
                            break;
                        }
                        match dir.parent() {
                            Some(p) => dir = p,
                            None => break,
                        }
                    }
                }
            }
        }
    }

    let mut new_index = gix::index::File::from_state(gix::index::State::new(repo.object_hash()), repo.index_path());
    for (rel, (id, kind)) in &target_files {
        let full = root.join(rel);
        // Handle file-blocking-dir on replacement when forced or after deleting old tracked file.
        let mut parent_cur = root.clone();
        let comps: Vec<_> = rel.components().collect();
        for c in comps.iter().take(comps.len().saturating_sub(1)) {
            parent_cur.push(c);
            if let Ok(md) = std::fs::symlink_metadata(&parent_cur) {
                if md.file_type().is_symlink() {
                    if force {
                        std::fs::remove_file(&parent_cur)?;
                    } else {
                        return Err(format!("refusing to write through symlink parent '{}'", parent_cur.display()).into());
                    }
                } else if !md.is_dir() {
                    std::fs::remove_file(&parent_cur)?;
                }
            }
        }
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let blob = repo.find_blob(*id)?;
        write_worktree_blob(&full, &blob.data, *kind)?;
        let stat = gix::index::entry::Stat::from_fs(&gix::index::fs::Metadata::from_path_no_follow(&full)?)?;
        let mode = match kind {
            gix::object::tree::EntryKind::BlobExecutable => gix::index::entry::Mode::FILE_EXECUTABLE,
            gix::object::tree::EntryKind::Link => gix::index::entry::Mode::SYMLINK,
            _ => gix::index::entry::Mode::FILE,
        };
        let key = rel_to_bstr(rel);
        new_index.dangerously_push_entry(stat, *id, gix::index::entry::Flags::empty(), mode, key.as_bstr());
    }
    new_index.sort_entries();
    new_index.write(Default::default(), gix_fs::SharedPermissions::Umask)?;
    Ok(())
}

fn checkout_paths(repo: &gix::Repository, paths: &[String]) -> Res<u8> {
    let root = repo.workdir().ok_or("this operation must be run in a work tree")?.to_path_buf();
    let index = repo.index_or_empty()?;
    for raw in paths {
        let rel = crate::diff::validate_rel_path(raw)?;
        ensure_no_symlink_parents(&root, &rel)?;
        let key = rel_to_bstr(&rel);
        let entry = index
            .entry_by_path(key.as_bstr())
            .ok_or_else(|| format!("pathspec '{raw}' did not match any file(s) known to git"))?;
        let full = root.join(&rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let blob = repo.find_blob(entry.id)?;
        let kind = if entry.mode == gix::index::entry::Mode::FILE_EXECUTABLE {
            gix::object::tree::EntryKind::BlobExecutable
        } else if entry.mode == gix::index::entry::Mode::SYMLINK {
            gix::object::tree::EntryKind::Link
        } else {
            gix::object::tree::EntryKind::Blob
        };
        write_worktree_blob(&full, &blob.data, kind)?;
    }
    Ok(0)
}

fn checkout(args: &[String]) -> Res<u8> {
    let repo = open()?;
    if let Some(sep) = args.iter().position(|a| a == "--") {
        let paths = &args[sep + 1..];
        if paths.is_empty() {
            return Err("usage: git checkout -- PATH...".into());
        }
        return checkout_paths(&repo, paths);
    }
    let mut create = false;
    let mut force = false;
    let mut target = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-b" => create = true,
            "-f" | "--force" => force = true,
            s if s.starts_with('-') => return Err(format!("unknown option '{s}' for git checkout").into()),
            s => target = Some(s.to_string()),
        }
        i += 1;
    }
    let target = target.ok_or("usage: git checkout [-b] [-f] BRANCH|REV")?;
    do_switch(&repo, &target, create, force, true)
}

fn switch(args: &[String]) -> Res<u8> {
    let repo = open()?;
    let mut create = false;
    let mut force = false;
    let mut target = None;
    for a in args {
        match a.as_str() {
            "-c" | "--create" => create = true,
            "-f" | "--force" => force = true,
            s if s.starts_with('-') => return Err(format!("unknown option '{s}' for git switch").into()),
            s => target = Some(s.to_string()),
        }
    }
    let target = target.ok_or("usage: git switch [-c] [-f] BRANCH")?;
    do_switch(&repo, &target, create, force, false)
}

fn do_switch(repo: &gix::Repository, target: &str, create: bool, force: bool, allow_detach: bool) -> Res<u8> {
    let full = format!("refs/heads/{target}");
    if create {
        let id = repo.head_id()?.detach();
        repo.reference(
            full.as_str(),
            id,
            gix::refs::transaction::PreviousValue::MustNotExist,
            "branch: Created",
        )?;
        set_head_symref(repo, &full)?;
        println!("Switched to a new branch '{target}'");
        return Ok(0);
    }
    if let Some(r) = repo.try_find_reference(full.as_str())? {
        let id = r.id().detach();
        materialize_tree(repo, id, force)?;
        set_head_symref(repo, &full)?;
        println!("Switched to branch '{target}'");
        return Ok(0);
    }
    if !allow_detach {
        return Err(format!("invalid reference: {target}").into());
    }
    let id = repo.rev_parse_single(target)?.detach();
    materialize_tree(repo, id, force)?;
    std::fs::write(repo.git_dir().join("HEAD"), format!("{}\n", id.to_hex()))?;
    println!("HEAD is now at {}", &id.to_hex().to_string()[..7]);
    Ok(0)
}

fn config(args: &[String]) -> Res<u8> {
    let repo = open()?;
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    match pos.as_slice() {
        [key] => match repo.config_snapshot().string(key.as_str()) {
            Some(v) => {
                println!("{v}");
                Ok(0)
            }
            None => Ok(1),
        },
        [key, value] => {
            let path = repo.git_dir().join("config");
            let mut file = gix::config::File::from_path_no_includes(path.clone(), gix::config::Source::Local)?;
            let (section, name) = key.rsplit_once('.').ok_or("key does not contain a section")?;
            let (section, sub) = match section.split_once('.') {
                Some((s, sub)) => (s, Some(BStr::new(sub))),
                None => (section, None),
            };
            file.set_raw_value_by(section, sub, name.to_string(), BStr::new(value.as_str()))?;
            let mut out = Vec::new();
            file.write_to(&mut out)?;
            std::fs::write(path, out)?;
            Ok(0)
        }
        _ => {
            eprintln!("usage: git config KEY [VALUE]");
            Ok(129)
        }
    }
}

fn rev_parse(args: &[String]) -> Res<u8> {
    let repo = open()?;
    for a in args.iter().filter(|a| !a.starts_with('-')) {
        let id = repo.rev_parse_single(a.as_str())?;
        println!("{}", id);
    }
    Ok(0)
}
