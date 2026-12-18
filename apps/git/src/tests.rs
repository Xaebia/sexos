// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests for `apps/git` diff and push codecs.
use gix::ObjectId;

use crate::diff::{format_stat, unified_diff};
use crate::push::{
    build_packfile, encode_update_request, parse_pkt_lines, parse_ref_advertisement,
    parse_report_status, parse_ssh_remote, pkt_flush, pkt_line, shell_single_quote,
    ssh_handoff_args, RefUpdate,
};

#[test]
fn unified_diff_handles_modify_add_delete_binary_and_stat() {
    let d = unified_diff(
        "src/lib.rs",
        Some((b"line1\nline2\nline3\n", "100644")),
        Some((b"line1\nLINE2\nline3\nline4\n", "100644")),
        3,
    )
    .unwrap();
    assert_eq!(d.insertions, 2);
    assert_eq!(d.deletions, 1);
    assert!(d.patch.contains("@@ -1,3 +1,4 @@"), "{}", d.patch);
    assert!(d.patch.contains("-line2\n+LINE2\n"), "{}", d.patch);
    assert!(d.patch.contains("+line4\n"), "{}", d.patch);

    let added = unified_diff("new.txt", None, Some((b"hello\n", "100644")), 3).unwrap();
    assert!(added.patch.contains("new file mode 100644"));
    assert!(added.patch.contains("--- /dev/null\n+++ b/new.txt\n"));

    let deleted = unified_diff("old.txt", Some((b"bye\n", "100644")), None, 3).unwrap();
    assert!(deleted.patch.contains("deleted file mode 100644"));
    assert!(deleted.patch.contains("--- a/old.txt\n+++ /dev/null\n"));

    let bin = unified_diff(
        "img.bin",
        Some((b"\x00\x01", "100644")),
        Some((b"\x00\x02", "100644")),
        3,
    )
    .unwrap();
    assert!(bin.binary);
    assert!(bin.patch.contains("Binary files a/img.bin and b/img.bin differ"));

    let stat = format_stat(&[d, added, bin]);
    assert!(stat.contains("3 files changed, 3 insertions(+), 1 deletions(-)"), "{stat}");
}

#[test]
fn pkt_line_ref_adv_pack_and_report_status_round_trip() {
    let mut adv = Vec::new();
    adv.extend_from_slice(&pkt_line(b"# service=git-receive-pack\n").unwrap());
    adv.extend_from_slice(pkt_flush());
    let oid = "1111111111111111111111111111111111111111";
    adv.extend_from_slice(
        &pkt_line(format!("{oid} refs/heads/main\0report-status agent=git/2.47\n").as_bytes())
            .unwrap(),
    );
    adv.extend_from_slice(pkt_flush());

    let (refs, caps) = parse_ref_advertisement(&adv, true).unwrap();
    assert_eq!(refs.len(), 1);
    assert_eq!(refs["refs/heads/main"], ObjectId::from_hex(oid.as_bytes()).unwrap());
    assert!(caps.iter().any(|c| c == "report-status"));

    let mut empty = Vec::new();
    empty.extend_from_slice(
        &pkt_line(b"0000000000000000000000000000000000000000 capabilities^{}\0report-status\n")
            .unwrap(),
    );
    empty.extend_from_slice(pkt_flush());
    let (empty_refs, empty_caps) = parse_ref_advertisement(&empty, false).unwrap();
    assert!(empty_refs.is_empty());
    assert_eq!(empty_caps, ["report-status"]);

    assert!(parse_pkt_lines(b"0003x").is_err());
    assert!(parse_pkt_lines(b"zzzz").is_err());
    assert!(parse_pkt_lines(b"0010short").is_err());

    let pack = build_packfile(&[(gix::objs::Kind::Blob, b"hello pack\n".to_vec())]).unwrap();
    assert_eq!(&pack[..4], b"PACK");
    assert_eq!(u32::from_be_bytes(pack[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_be_bytes(pack[8..12].try_into().unwrap()), 1);

    let update = RefUpdate {
        src: "refs/heads/feat".into(),
        dst: "refs/heads/feat".into(),
        old_oid: ObjectId::null(gix::hash::Kind::Sha1),
        new_oid: ObjectId::from_hex(oid.as_bytes()).unwrap(),
        delete: false,
        force: false,
    };
    let req = encode_update_request(&[update], &caps, &pack).unwrap();
    assert!(req.ends_with(&pack));

    let mut plain = Vec::new();
    plain.extend_from_slice(&pkt_line(b"unpack ok\n").unwrap());
    plain.extend_from_slice(&pkt_line(b"ok refs/heads/feat\n").unwrap());
    plain.extend_from_slice(&pkt_line(b"ng refs/heads/main non-fast-forward\n").unwrap());
    plain.extend_from_slice(pkt_flush());
    let st = parse_report_status(&plain).unwrap();
    assert!(st.unpack_ok);
    assert_eq!(st.refs[0], ("refs/heads/feat".into(), Ok(())));
    assert_eq!(st.refs[1], ("refs/heads/main".into(), Err("non-fast-forward".into())));

    let mut inner = Vec::new();
    inner.extend_from_slice(&pkt_line(b"unpack ok\n").unwrap());
    inner.extend_from_slice(&pkt_line(b"ok refs/heads/main\n").unwrap());
    inner.extend_from_slice(pkt_flush());
    let mut sb = Vec::new();
    let mut prog = vec![2u8];
    prog.extend_from_slice(b"updating\n");
    sb.extend_from_slice(&pkt_line(&prog).unwrap());
    let mut data = vec![1u8];
    data.extend_from_slice(&inner);
    sb.extend_from_slice(&pkt_line(&data).unwrap());
    sb.extend_from_slice(pkt_flush());
    let sb_st = parse_report_status(&sb).unwrap();
    assert!(sb_st.unpack_ok);
    assert_eq!(sb_st.progress, ["updating"]);
    assert_eq!(sb_st.refs, [("refs/heads/main".into(), Ok(()))]);
}

#[test]
fn ssh_remote_parsing_and_handoff_prevent_injection() {
    let t = parse_ssh_remote("git@github.com:Xaebia/sexos.git").unwrap();
    assert_eq!(t.user.as_deref(), Some("git"));
    assert_eq!(t.host, "github.com");
    assert_eq!(t.port, None);
    let args = ssh_handoff_args(&t, "git-receive-pack", true).unwrap();
    assert_eq!(
        args,
        ["-o", "StrictHostKeyChecking=yes", "--", "git@github.com", "git-receive-pack 'Xaebia/sexos.git'"]
    );

    let t2 = parse_ssh_remote("ssh://andreas@x17.local:2222/srv/repo's.git").unwrap();
    assert_eq!(t2.port, Some(2222));
    assert_eq!(shell_single_quote(&t2.path), "'/srv/repo'\\''s.git'");
    let args2 = ssh_handoff_args(&t2, "git-upload-pack", true).unwrap();
    assert_eq!(args2[0..4], ["-p", "2222", "-o", "StrictHostKeyChecking=yes"]);
    assert_eq!(args2[4], "--");

    assert!(parse_ssh_remote("ssh://-oProxyCommand=evil@host/repo.git").is_err());
    assert!(parse_ssh_remote("ssh://git@-evil/repo.git").is_err());
    assert!(parse_ssh_remote("ssh://git@host/repo\n.git").is_err());
    let redacted_err = parse_ssh_remote("ssh://user:TOPSECRET@host/repo\n.git");
    assert!(redacted_err.is_err());
    assert!(ssh_handoff_args(&t, "rm -rf /", true).is_err());

    // Bare HTTP(S) token and user:pass must be redacted; SSH usernames stay readable.
    assert_eq!(
        crate::push::strip_url_credentials("https://ghp_SECRET@github.com/org/repo.git"),
        "https://***@github.com/org/repo.git"
    );
    assert_eq!(
        crate::push::strip_url_credentials("https://alice:hunter2@github.com/org/repo.git"),
        "https://***@github.com/org/repo.git"
    );
    assert_eq!(
        crate::push::strip_url_credentials("ssh://dev@x17.local:2222/srv/repo.git"),
        "ssh://dev@x17.local:2222/srv/repo.git"
    );
    assert!(crate::push::same_http_origin("https://GitHub.com/a", "https://github.com:443/b"));
    assert!(!crate::push::same_http_origin("https://github.com/a", "http://github.com/b"));
    assert!(!crate::push::same_http_origin("https://github.com/a", "https://evil.example/b"));

    // Relative path validation rejects traversal, absolute, backslash, NUL, and .git.
    for bad in ["", "/etc/passwd", "../evil", "a/../b", "a/./b", "a\\b", ".git/config", "a\0b"] {
        assert!(crate::diff::validate_rel_path(bad).is_err(), "expected reject for {bad:?}");
    }
    assert!(crate::diff::validate_rel_path("crates/quil-core/src/lib.rs").is_ok());

    // Plaintext HTTP credentials are refused.
    assert!(crate::push::basic_auth_header_for_test("http://alice:secret@example.com/repo.git").is_err());

    // GITHUB_TOKEN goes only to GitHub over HTTPS; never to another host or plaintext.
    std::env::remove_var("GIT_TOKEN");
    std::env::set_var("GITHUB_TOKEN", "ghp_TEST");
    let gh = crate::push::basic_auth_header_for_test("https://github.com/org/repo.git").unwrap();
    assert!(gh.is_some_and(|h| h.starts_with("Authorization: Basic ")));
    assert_eq!(crate::push::basic_auth_header_for_test("https://evil.example/repo.git").unwrap(), None);
    assert_eq!(crate::push::basic_auth_header_for_test("https://github.com.evil.example/r.git").unwrap(), None);
    assert_eq!(crate::push::basic_auth_header_for_test("http://github.com/org/repo.git").unwrap(), None);
    std::env::remove_var("GITHUB_TOKEN");
}
