// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end tests of the `apps/git` binary against real multi-commit bare repos
//! over local path, smart HTTP (`git http-backend`), and SSH handoff (`git-receive-pack`).
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("sexos-git-it-{label}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sys_git(cwd: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .env("GIT_AUTHOR_NAME", "Host")
        .env("GIT_AUTHOR_EMAIL", "host@example.com")
        .env("GIT_COMMITTER_NAME", "Host")
        .env("GIT_COMMITTER_EMAIL", "host@example.com")
        .output()
        .expect("run system git");
    assert!(
        out.status.success(),
        "git {:?} failed: stdout={} stderr={}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn run_bin(cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> (i32, String, String) {
    let bin = env!("CARGO_BIN_EXE_git");
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .current_dir(cwd)
        .env("GIT_AUTHOR_NAME", "Andreas")
        .env("GIT_AUTHOR_EMAIL", "andreas@sexos.dev")
        .env("GIT_COMMITTER_NAME", "Andreas")
        .env("GIT_COMMITTER_EMAIL", "andreas@sexos.dev")
        .env_remove("GIT_TOKEN")
        .env_remove("GITHUB_TOKEN");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run apps/git binary");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

fn make_seed_bare(dir: &Path) -> PathBuf {
    let seed = dir.join("seed");
    std::fs::create_dir_all(&seed).unwrap();
    sys_git(&seed, &["init", "-q", "-b", "main"]);
    std::fs::write(seed.join("README.md"), "# SexOS dev desk\nline 2\n").unwrap();
    sys_git(&seed, &["add", "."]);
    sys_git(&seed, &["commit", "-q", "-m", "initial commit"]);
    std::fs::create_dir_all(seed.join("src")).unwrap();
    std::fs::write(seed.join("src/main.rs"), "fn main() {}\n").unwrap();
    sys_git(&seed, &["add", "."]);
    sys_git(&seed, &["commit", "-q", "-m", "add main.rs"]);
    let bare = dir.join("origin.git");
    sys_git(dir, &["clone", "-q", "--bare", seed.to_str().unwrap(), bare.to_str().unwrap()]);
    bare
}

#[test]
fn clone_branch_edit_diff_commit_push_and_non_ff_rejection_local_bare() {
    let tmp = TempDir::new("local");
    let bare = make_seed_bare(tmp.path());
    let work = tmp.path().join("work");

    let (code, out, err) = run_bin(tmp.path(), &["clone", bare.to_str().unwrap(), work.to_str().unwrap()], &[]);
    assert_eq!(code, 0, "out={out} err={err}");
    assert!(out.contains("Checked out 2 files"), "{out}");

    let (code, out, err) = run_bin(&work, &["switch", "-c", "feat/dev-desk"], &[]);
    assert_eq!(code, 0, "out={out} err={err}");

    let (code, out, _) = run_bin(&work, &["branch"], &[]);
    assert_eq!(code, 0);
    assert!(out.contains("* feat/dev-desk") && out.contains("  main"), "{out}");

    std::fs::write(work.join("src/main.rs"), "fn main() {\n    println!(\"x17\");\n}\n").unwrap();
    std::fs::write(work.join("notes.txt"), "hello\n").unwrap();

    let (code, out, _) = run_bin(&work, &["status", "-s"], &[]);
    assert_eq!(code, 0);
    assert!(out.contains(" M src/main.rs") && out.contains("?? notes.txt"), "{out}");

    let (code, out, _) = run_bin(&work, &["diff"], &[]);
    assert_eq!(code, 0);
    assert!(out.contains("-fn main() {}") && out.contains("+    println!(\"x17\");"), "{out}");

    let (code, out, _) = run_bin(&work, &["diff", "--stat"], &[]);
    assert_eq!(code, 0);
    assert!(out.contains("src/main.rs"), "{out}");

    let (code, _, err) = run_bin(&work, &["add", "."], &[]);
    assert_eq!(code, 0, "{err}");

    let (code, out, _) = run_bin(&work, &["diff", "--staged"], &[]);
    assert_eq!(code, 0);
    assert!(out.contains("new file mode 100644") && out.contains("+hello"), "{out}");

    let (code, out, err) = run_bin(&work, &["commit", "-m", "feat: dev desk edit"], &[]);
    assert_eq!(code, 0, "out={out} err={err}");
    assert!(out.contains("[feat/dev-desk "), "{out}");

    let (code, out, err) = run_bin(&work, &["push", "-u", "origin", "feat/dev-desk"], &[]);
    assert_eq!(code, 0, "out={out} err={err}");
    assert!(out.contains("[new branch]      feat/dev-desk -> feat/dev-desk"), "{out}");

    sys_git(&bare, &["fsck", "--strict"]);
    let bare_log = sys_git(&bare, &["log", "--oneline", "-n", "1", "refs/heads/feat/dev-desk"]);
    assert!(bare_log.contains("feat: dev desk edit"), "{bare_log}");

    let (code, out, _) = run_bin(&work, &["push", "origin", "feat/dev-desk"], &[]);
    assert_eq!(code, 0);
    assert!(out.contains("Everything up-to-date"), "{out}");

    let other = tmp.path().join("other");
    sys_git(tmp.path(), &["clone", "-q", "-b", "feat/dev-desk", bare.to_str().unwrap(), other.to_str().unwrap()]);
    std::fs::write(other.join("other.txt"), "diverged\n").unwrap();
    sys_git(&other, &["add", "."]);
    sys_git(&other, &["commit", "-q", "-m", "remote advance"]);
    sys_git(&other, &["push", "-q", "origin", "feat/dev-desk"]);

    std::fs::write(work.join("local.txt"), "local\n").unwrap();
    assert_eq!(run_bin(&work, &["add", "local.txt"], &[]).0, 0);
    assert_eq!(run_bin(&work, &["commit", "-m", "local diverge"], &[]).0, 0);

    let (code, out, err) = run_bin(&work, &["push", "origin", "feat/dev-desk"], &[]);
    assert_ne!(code, 0, "non-fast-forward must fail: out={out} err={err}");
    assert!(err.contains("non-fast-forward"), "{err}");

    let (code, out, err) = run_bin(&work, &["checkout", "main"], &[]);
    assert_eq!(code, 0, "out={out} err={err}");
    assert!(!work.join("notes.txt").exists());
    assert_eq!(std::fs::read_to_string(work.join("src/main.rs")).unwrap(), "fn main() {}\n");

    let (code, _, err) = run_bin(&work, &["branch", "-d", "feat/dev-desk"], &[]);
    assert_ne!(code, 0, "unmerged delete must fail: {err}");
    let (code, out, err) = run_bin(&work, &["branch", "-D", "feat/dev-desk"], &[]);
    assert_eq!(code, 0, "out={out} err={err}");
}

#[test]
fn smart_http_clone_branch_commit_push_against_real_git_http_backend() {
    let probe = Command::new("git").args(["http-backend"]).env("REQUEST_METHOD", "GET").output();
    if probe.is_err() {
        return;
    }
    let tmp = TempDir::new("http");
    let srv_root = tmp.path().join("srv");
    std::fs::create_dir_all(&srv_root).unwrap();
    let bare = make_seed_bare(tmp.path());
    let served_bare = srv_root.join("repo.git");
    sys_git(tmp.path(), &["clone", "-q", "--bare", bare.to_str().unwrap(), served_bare.to_str().unwrap()]);
    sys_git(&served_bare, &["config", "http.receivepack", "true"]);

    let script = r#"import http.server,os,subprocess,sys
root = sys.argv[1]
class H(http.server.BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*a): pass
    def go(self):
        path,_,query = self.path.partition('?')
        n = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(n) if n else b''
        env = dict(os.environ, GIT_PROJECT_ROOT=root, GIT_HTTP_EXPORT_ALL='1',
                   PATH_INFO=path, QUERY_STRING=query, REQUEST_METHOD=self.command,
                   CONTENT_TYPE=self.headers.get('Content-Type',''),
                   CONTENT_LENGTH=str(len(body)), REMOTE_USER='dev', REMOTE_ADDR='127.0.0.1',
                   GIT_PROTOCOL=self.headers.get('Git-Protocol',''))
        out = subprocess.run(['git','http-backend'], input=body, env=env, capture_output=True).stdout
        head,sep,data = out.partition(b'\r\n\r\n')
        if not sep: head,sep,data = out.partition(b'\n\n')
        status = 200; hs = []
        for l in head.decode().splitlines():
            k,_,v = l.partition(':')
            if k.lower()=='status': status = int(v.split()[0])
            elif k: hs.append((k,v.strip()))
        self.send_response(status)
        for k,v in hs: self.send_header(k,v)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    do_GET = do_POST = go
s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
print(s.server_address[1], flush=True)
s.serve_forever()
"#;
    let mut server = Command::new("python3")
        .args(["-u", "-c", script, srv_root.to_str().unwrap()])
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn python git http-backend");
    let mut port_line = String::new();
    {
        use std::io::BufRead;
        let mut r = std::io::BufReader::new(server.stdout.as_mut().unwrap());
        r.read_line(&mut port_line).unwrap();
    }
    let port: u16 = port_line.trim().parse().unwrap();
    let url = format!("http://127.0.0.1:{port}/repo.git");

    let work = tmp.path().join("clone");
    let res = || {
        let (code, out, err) = run_bin(tmp.path(), &["clone", &url, work.to_str().unwrap()], &[]);
        assert_eq!(code, 0, "clone out={out} err={err}");
        let (code, _, err) = run_bin(&work, &["checkout", "-b", "http-pr"], &[]);
        assert_eq!(code, 0, "{err}");
        std::fs::write(work.join("http.txt"), "pushed over smart http\n").unwrap();
        let (code, _, err) = run_bin(&work, &["add", "http.txt"], &[]);
        assert_eq!(code, 0, "{err}");
        let (code, _, err) = run_bin(&work, &["commit", "-m", "smart http push"], &[]);
        assert_eq!(code, 0, "{err}");
        let (code, out, err) = run_bin(&work, &["push", "-u", "origin", "http-pr"], &[]);
        assert_eq!(code, 0, "push out={out} err={err}");
        assert!(out.contains("[new branch]      http-pr -> http-pr"), "{out}");
        sys_git(&served_bare, &["fsck", "--strict"]);
        let log = sys_git(&served_bare, &["log", "--oneline", "-n", "1", "refs/heads/http-pr"]);
        assert!(log.contains("smart http push"), "{log}");
    };
    let result = std::panic::catch_unwind(res);
    let _ = server.kill();
    let _ = server.wait();
    result.unwrap();
}

#[cfg(unix)]
#[test]
fn ssh_handoff_pushes_to_real_git_receive_pack() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = TempDir::new("ssh");
    let bare = make_seed_bare(tmp.path());
    let work = tmp.path().join("work");
    let (code, _, err) = run_bin(tmp.path(), &["clone", bare.to_str().unwrap(), work.to_str().unwrap()], &[]);
    assert_eq!(code, 0, "{err}");

    let wrapper = tmp.path().join("fake-ssh.sh");
    let args_log = tmp.path().join("ssh-args.txt");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nwhile [ \"$1\" != \"--\" ]; do shift; done\nshift\nshift\nexec sh -c \"$1\"\n",
        args_log.display()
    );
    std::fs::write(&wrapper, script).unwrap();
    let mut perms = std::fs::metadata(&wrapper).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&wrapper, perms).unwrap();

    let ssh_url = format!("ssh://dev@x17.local:2222{}", bare.display());
    let (code, _, err) = run_bin(&work, &["remote", "add", "sshremote", &ssh_url], &[]);
    assert_eq!(code, 0, "{err}");
    let (code, out, _) = run_bin(&work, &["remote", "-v"], &[]);
    assert_eq!(code, 0);
    assert!(out.contains("sshremote\tssh://dev@x17.local:2222"), "{out}");

    let (code, _, err) = run_bin(&work, &["switch", "-c", "ssh-pr"], &[]);
    assert_eq!(code, 0, "{err}");
    std::fs::write(work.join("ssh.txt"), "via ssh handoff\n").unwrap();
    assert_eq!(run_bin(&work, &["add", "ssh.txt"], &[]).0, 0);
    assert_eq!(run_bin(&work, &["commit", "-m", "ssh handoff push"], &[]).0, 0);

    let (code, out, err) = run_bin(
        &work,
        &["push", "sshremote", "ssh-pr"],
        &[("GIT_SSH", wrapper.to_str().unwrap())],
    );
    assert_eq!(code, 0, "out={out} err={err}");
    let logged = std::fs::read_to_string(&args_log).unwrap();
    assert!(logged.contains("-p\n2222\n-o\nStrictHostKeyChecking=yes\n--\ndev@x17.local\n"), "{logged}");
    sys_git(&bare, &["fsck", "--strict"]);
    let log = sys_git(&bare, &["log", "--oneline", "-n", "1", "refs/heads/ssh-pr"]);
    assert!(log.contains("ssh handoff push"), "{log}");
}
