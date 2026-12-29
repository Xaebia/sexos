extern crate std;
use super::*;
use alloc::{format, vec};
use alloc::string::ToString;

const SEED: [u8; 32] = [7; 32];
fn sample() -> (Manifest, Vec<u8>) {
    let mut m = Manifest::new("lua", "5.4.7");
    m.summary = "The Lua language".into();
    m.grants = GRANT_NETWORK;
    let pkg = build(&m, &[("bin/lua", b"\x7fELF program"), ("data/lib/init.lua", b"print(1)"), ("data/README", b"hi")], SEED).unwrap();
    (m, pkg)
}

#[test]
fn round_trip() {
    let (m, pkg) = sample();
    let (layout, key) = verify(&pkg, &[public_key(SEED)]).unwrap();
    assert_eq!(key, public_key(SEED));
    assert_eq!(layout.manifest, m);
    assert_eq!(layout.entries.len(), 3);
    assert_eq!(layout.entries[0].target, Target::Program);
    let e = &layout.entries[1];
    assert_eq!(e.target, Target::Data("lib/init.lua".into()));
    assert_eq!(&pkg[e.offset as usize..(e.offset + e.size) as usize], b"print(1)");
}

#[test]
fn tampered_refused() {
    let (_, pkg) = sample();
    let k = [public_key(SEED)];
    // Every byte of the body and of the signature counts.
    for at in [3, 20, 40, pkg.len() - 120, pkg.len() - 1] {
        let mut bad = pkg.clone();
        bad[at] ^= 1;
        assert!(verify(&bad, &k).is_err(), "byte {at}");
    }
    // A program byte changed: still parses, signature fails.
    let mut bad = pkg.clone();
    let at = pkg.windows(4).position(|w| w == b"\x7fELF").unwrap() + 5;
    bad[at] ^= 0x20;
    assert_eq!(verify(&bad, &k).unwrap_err(), Error::Signature);
}

#[test]
fn untrusted_and_resigned() {
    let (_, pkg) = sample();
    assert_eq!(verify(&pkg, &[public_key([9; 32])]).unwrap_err(), Error::Untrusted);
    assert_eq!(verify(&pkg, &[]).unwrap_err(), Error::Untrusted);
    // Someone else re-signs the body with their own key: valid, but not trusted.
    let body = pkg[..pkg.len() - TRAILER].to_vec();
    let other = sign(body, [9; 32]).unwrap();
    assert_eq!(verify(&other, &[public_key(SEED)]).unwrap_err(), Error::Untrusted);
}

#[test]
fn manifest_rules() {
    assert!(Manifest::parse("name=Lua\nversion=1").is_err());
    assert!(Manifest::parse("name=lua\nversion=1.x").is_err());
    assert!(Manifest::parse("name=lua\nversion=1\ngrant=root").is_err());
    assert!(Manifest::parse("version=1").is_err());
    let m = Manifest::parse("# c\nname=ripgrep\nprogram=rg\nversion=14.1.0\ngrant=network\ngrant=microphone\nfuture=x\n").unwrap();
    assert_eq!((m.program.as_str(), m.grants), ("rg", GRANT_NETWORK | GRANT_MICROPHONE));
    assert_eq!(Manifest::parse(&m.to_text()).unwrap(), m);
    assert_eq!(m.grant_words(), "network,microphone");
}

#[test]
fn versions() {
    let v = |s| Version::parse(s).unwrap();
    assert!(v("5.4.7") < v("5.10"));
    assert!(v("1") < v("1.0.1"));
    assert_eq!(v("3.12.0").to_string(), "3.12");
    assert_eq!(v("2").to_string(), "2.0");
    assert!(Version::parse("1..2").is_none() && Version::parse("1.2.3.4.5").is_none());
}

#[test]
fn entry_rules() {
    let m = Manifest::new("lua", "1");
    let bad: &[&[(&str, &[u8])]] = &[
        &[("data/x", b"1")],                                   // no program
        &[("bin/lua", b"1"), ("bin/lua", b"2")],               // twice
        &[("bin/other", b"1")],                                // someone else's name
        &[("bin/lua", b"1"), ("data/../etc", b"x")],
        &[("bin/lua", b"1"), ("data//x", b"x")],
        &[("bin/lua", b"1"), ("data/a b", b"x")],
        &[("bin/lua", b"1"), ("etc/passwd", b"x")],
        &[("bin/lua", b"1"), ("data/a", b"x"), ("data/a/b", b"y")],
    ];
    for files in bad {
        let r = build(&m, files, SEED).and_then(|p| verify(&p, &[public_key(SEED)]));
        assert!(r.is_err(), "{files:?}");
    }
}

#[test]
fn truncated_and_padded() {
    let (_, pkg) = sample();
    let k = [public_key(SEED)];
    for n in [0, 10, HEAD + TRAILER - 1, pkg.len() - 1] { assert!(verify(&pkg[..n], &k).is_err()); }
    // Extra bytes inside the signed body that no entry accounts for.
    let mut body = pkg[..pkg.len() - TRAILER].to_vec();
    body.push(0);
    assert!(verify(&sign(body, SEED).unwrap(), &k).is_err());
}

#[test]
fn keys_file() {
    let k = public_key(SEED);
    let text = format!("# trusted\n{}\n\nnot a key\n{}  # second\n", hex(&k), hex(&[1; 32]));
    assert_eq!(parse_keys(text.as_bytes()), vec![k, [1; 32]]);
}

#[test]
fn catalog() {
    let (_, pkg) = sample();
    use sha2::Digest;
    let item = index::Item { name: "lua".into(), version: Version::parse("5.4.7").unwrap(), file: "lua-5.4.7.sexpkg".into(), bytes: pkg.len() as u64, sha256: sha2::Sha256::digest(&pkg).into(), grants: GRANT_NETWORK, summary: "The Lua language".into(), ..Default::default() };
    let text = format!("# SexOS store\n{}{}", index::line(&item), "name=fd version=10.2 file=fd.sexpkg bytes=5 sha256=".to_string() + &hex(&[0; 32]) + " grants=none summary=Find files fast\n");
    let sig = index::sign(text.as_bytes(), SEED);
    let items = index::verify(text.as_bytes(), &sig, &[public_key(SEED)]).unwrap();
    assert_eq!(items[0], item);
    assert_eq!(items[1].summary, "Find files fast");
    assert_eq!(index::search(&items, "LUA language").len(), 1);
    assert_eq!(index::search(&items, "files").len(), 1);
    let mut bad = text.clone().into_bytes();
    bad[20] ^= 1;
    assert!(index::verify(&bad, &sig, &[public_key(SEED)]).is_err());
    let hexsig = hex(&sig);
    assert!(index::verify(text.as_bytes(), hexsig.as_bytes(), &[public_key(SEED)]).is_ok());
}

#[test]
fn old_catalog_line_unchanged() {
    // A catalog an older `sexpkg index` wrote parses, and writes back byte for byte.
    let old = format!("name=fd version=10.2 file=fd.sexpkg bytes=5 sha256={} grants=network summary=Find files fast\n", hex(&[3; 32]));
    let items = index::parse(&old).unwrap();
    assert_eq!(items[0].category(), "other");
    assert!(!items[0].featured && items[0].icon.is_none() && items[0].screenshots.is_empty());
    assert_eq!(index::line(&items[0]), old);
}

#[test]
fn catalog_pages() {
    let h = hex(&[5; 32]);
    let text = format!("name=pics version=2 file=pics.sexpkg bytes=9 sha256={h} grants=none category=graphics featured=1 icon=icons/pics.png:{h} screenshot=s/1.png:{h} screenshot=s/2.jpg:{h} future=x description=Line%20one%0ALine%3D2%25 summary=Pictures and more\n");
    let items = index::parse(&text).unwrap();
    let i = &items[0];
    assert_eq!((i.category(), i.featured, i.screenshots.len()), ("graphics", true, 2));
    assert_eq!(i.icon.as_ref().unwrap().file, "icons/pics.png");
    assert_eq!(i.description, "Line one\nLine=2%");
    assert_eq!(i.summary, "Pictures and more");
    // Written and read again: the same entry (the unknown field is dropped).
    assert_eq!(&index::parse(&index::line(i)).unwrap()[0], i);
    assert_eq!(index::decode(&index::encode("a b\nc%=\u{e9}")), "a b\nc%=\u{e9}");
    // Bad pictures are refused: not a picture, a path that climbs, a short hash.
    for bad in [format!("icon=x.exe:{h}"), format!("icon=../x.png:{h}"), "screenshot=a.png:12".into()] {
        let t = format!("name=a version=1 file=a.sexpkg bytes=1 sha256={h} {bad} summary=x");
        assert!(index::parse(&t).is_err(), "{bad}");
    }
    // Searching by category and featured.
    let two = format!("{}name=b version=1 file=b.sexpkg bytes=1 sha256={h} category=games summary=Bee\n", text);
    let items = index::parse(&two).unwrap();
    assert_eq!(index::search(&items, "category:games").len(), 1);
    assert_eq!(index::search(&items, "is:featured")[0].name, "pics");
    assert_eq!(index::search(&items, "line one").len(), 1);
    assert_eq!(index::categories(&items), vec![("graphics".into(), 1), ("games".into(), 1)]);
    // The store's listing line round-trips.
    let l = index::Listing { repo: "extra".into(), base: "http://h/x/".into(), installed: Version::parse("1"), previous: None, newer: true, item: items[0].clone() };
    let back = index::Listing::parse(&l.line()).unwrap();
    assert_eq!(back, l);
    assert_eq!(back.full_name(), "extra/pics");
}

#[test]
fn repositories() {
    use repo::*;
    let (k1, k2) = (public_key([1; 32]), public_key([2; 32]));
    let r = parse_add(&format!("extra http://10.0.2.2:80/extra {}", hex(&k2))).unwrap();
    assert_eq!(r.url, "http://10.0.2.2:80/extra/");
    assert!(parse_add("main http://a/ x").is_err());
    assert!(parse_add(&format!("Bad http://a/ {}", hex(&k2))).is_err());
    assert!(parse_add(&format!("ok ftp://a/ {}", hex(&k2))).is_err());
    assert!(parse_add("ok http://a/ 1234").is_err());
    let list = add(&[], r.clone()).unwrap();
    assert!(add(&list, r.clone()).is_err());
    let mut same_url = r.clone(); same_url.name = "other".into();
    assert!(add(&list, same_url).is_err());
    let text = text(&list);
    assert_eq!(parse(text.as_bytes()), list);
    assert_eq!(parse(b"# c\nbroken line\nmain http://a/ 00\n"), vec![]);
    assert!(remove(&list, "nope").is_none());
    assert_eq!(remove(&list, "extra").unwrap(), vec![]);
    // Keys: the main store uses the trusted keys, a repository only its own.
    assert_eq!(keys_for(MAIN, &list, &[k1]), vec![k1]);
    assert_eq!(keys_for("extra", &list, &[k1]), vec![k2]);
    assert_eq!(all_keys(&list, &[k1]), vec![k1, k2]);
    assert_eq!(origin(&k1, &list, &[k1]).as_deref(), Some(MAIN));
    assert_eq!(origin(&k2, &list, &[k1]).as_deref(), Some("extra"));
    assert_eq!(origin(&[9; 32], &list, &[k1]), None);
    assert!(may_replace("extra", "extra") && !may_replace(MAIN, "extra"));
}

#[test]
fn second_repo_catalog_and_package() {
    // A second repository signs its catalog and package with its own key: both pass with
    // that key, and neither passes with only the main store's keys (nor the other way).
    let (main_seed, extra_seed) = ([1; 32], [2; 32]);
    let m = Manifest::new("hello2", "1.0");
    let pkg = build(&m, &[("bin/hello2", b"\x7fELF")], extra_seed).unwrap();
    use sha2::Digest;
    let item = index::Item { name: "hello2".into(), version: m.version, file: "hello2-1.0.sexpkg".into(), bytes: pkg.len() as u64, sha256: sha2::Sha256::digest(&pkg).into(), ..Default::default() };
    let text = index::line(&item);
    let sig = index::sign(text.as_bytes(), extra_seed);
    let repos = vec![repo::Repo { name: "extra".into(), url: "http://h/extra/".into(), key: public_key(extra_seed) }];
    let trusted = [public_key(main_seed)];
    assert!(index::verify(text.as_bytes(), &sig, &repo::keys_for("extra", &repos, &trusted)).is_ok());
    assert_eq!(index::verify(text.as_bytes(), &sig, &repo::keys_for(repo::MAIN, &repos, &trusted)).unwrap_err(), Error::Untrusted);
    let main_sig = index::sign(text.as_bytes(), main_seed);
    assert!(index::verify(text.as_bytes(), &main_sig, &repo::keys_for("extra", &repos, &trusted)).is_err());
    assert_eq!(verify(&pkg, &trusted).unwrap_err(), Error::Untrusted);
    let (_, key) = verify(&pkg, &repo::all_keys(&repos, &trusted)).unwrap();
    assert_eq!(repo::origin(&key, &repos, &trusted).as_deref(), Some("extra"));
}

#[test]
fn version_selection() {
    use repo::*;
    let it = |n: &str, v: &str| index::Item { name: n.into(), version: Version::parse(v).unwrap(), file: format!("{n}.sexpkg"), ..Default::default() };
    let sources = vec![
        Source { repo: MAIN.into(), url: "http://m/".into(), items: vec![it("lua", "5.4"), it("fd", "10")] },
        Source { repo: "extra".into(), url: "http://e/".into(), items: vec![it("lua", "9.0"), it("hello2", "1.1")] },
    ];
    let pick = |have: &[Have], w: &str| select(&sources, have, w).map(|p| (p.repo, p.item.version.to_string()));
    // Nothing installed: the main store first, then the first repository with it.
    assert_eq!(pick(&[], "lua"), Some((MAIN.into(), "5.4".into())));
    assert_eq!(pick(&[], "hello2"), Some(("extra".into(), "1.1".into())));
    assert_eq!(pick(&[], "extra/lua"), Some(("extra".into(), "9.0".into())));
    assert_eq!(pick(&[], "extra/fd"), None);
    assert_eq!(pick(&[], "nope"), None);
    // Installed from a repository: that repository's entry.
    let have = vec![Have { name: "lua".into(), version: Version::parse("5.0").unwrap(), repo: "extra".into() }, Have { name: "fd".into(), version: Version::parse("10").unwrap(), repo: MAIN.into() }];
    assert_eq!(pick(&have, "lua"), Some(("extra".into(), "9.0".into())));
    // Upgrades come only from each package's own repository.
    let up = upgrades(&sources, &have);
    assert_eq!(up.len(), 1);
    assert_eq!((up[0].repo.as_str(), up[0].url.as_str()), ("extra", "http://e/"));
    let have_main = vec![Have { name: "lua".into(), version: Version::parse("5.4").unwrap(), repo: MAIN.into() }];
    assert!(upgrades(&sources, &have_main).is_empty(), "a newer lua in another repository is not an upgrade");
}

#[test]
fn rollback_moves() {
    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use rollback::*;
    let root = "/system/packages";
    // A fake disk: path -> contents. Version 1.0 installed with two data files.
    let mut disk: BTreeMap<String, String> = BTreeMap::new();
    let put = |d: &mut BTreeMap<String, String>, p: &str, v: &str| { d.insert(p.into(), v.into()); };
    put(&mut disk, "/bin/hello", "elf 1.0");
    put(&mut disk, "/data/hello/README", "readme 1.0");
    put(&mut disk, "/data/hello/lib/a.lua", "lib 1.0");
    put(&mut disk, "/data/hello/saved.txt", "the person's own file");
    put(&mut disk, "/system/packages/hello/manifest", "version=1.0");
    put(&mut disk, "/system/packages/hello/files", "README\nlib/a.lua\n");
    let apply = |d: &mut BTreeMap<String, String>, ms: &[Move]| for m in ms {
        match d.remove(&m.from) { Some(v) => { d.insert(m.to.clone(), v); } None => assert!(m.optional, "missing {}", m.from) }
    };
    // Upgrade to 1.1: keep 1.0, then write 1.1 (only README now).
    let files_10 = disk["/system/packages/hello/files"].clone();
    apply(&mut disk, &keep(root, "hello", files_10.as_bytes()));
    assert!(!disk.contains_key("/data/hello/lib/a.lua"), "a file 1.1 lacks is not left behind");
    assert_eq!(disk["/data/hello/saved.txt"], "the person's own file");
    put(&mut disk, "/bin/hello", "elf 1.1");
    put(&mut disk, "/data/hello/README", "readme 1.1");
    put(&mut disk, "/system/packages/hello/manifest", "version=1.1");
    put(&mut disk, "/system/packages/hello/files", "README\n");
    put(&mut disk, "/system/packages/hello/repo", "extra");
    assert_eq!(disk["/system/packages/hello/prev/bin"], "elf 1.0");
    // Roll back: 1.0 is installed again, 1.1 kept.
    let (cur, prev) = (disk["/system/packages/hello/files"].clone(), disk["/system/packages/hello/prev/files"].clone());
    apply(&mut disk, &swap(root, "hello", cur.as_bytes(), prev.as_bytes()));
    assert_eq!(disk["/bin/hello"], "elf 1.0");
    assert_eq!(disk["/data/hello/README"], "readme 1.0");
    assert_eq!(disk["/data/hello/lib/a.lua"], "lib 1.0");
    assert_eq!(disk["/system/packages/hello/manifest"], "version=1.0");
    assert!(!disk.contains_key("/system/packages/hello/repo"));
    assert_eq!(disk["/system/packages/hello/prev/bin"], "elf 1.1");
    assert_eq!(disk["/system/packages/hello/prev/repo"], "extra");
    assert!(!disk.keys().any(|k| k.contains("/swap/")));
    // Rolling back again is the upgrade again.
    let (cur, prev) = (disk["/system/packages/hello/files"].clone(), disk["/system/packages/hello/prev/files"].clone());
    apply(&mut disk, &swap(root, "hello", cur.as_bytes(), prev.as_bytes()));
    assert_eq!((disk["/bin/hello"].as_str(), disk["/data/hello/README"].as_str()), ("elf 1.1", "readme 1.1"));
    assert!(!disk.contains_key("/data/hello/lib/a.lua"));
    assert_eq!(disk["/data/hello/saved.txt"], "the person's own file");
    // Bookkeeping rules.
    assert!(keeps_previous(Version::parse("1").unwrap(), Version::parse("1.1").unwrap()));
    assert!(!keeps_previous(Version::parse("1").unwrap(), Version::parse("1.0").unwrap()));
    assert!(consent_kept(GRANT_NETWORK, 0) && consent_kept(GRANT_NETWORK, GRANT_NETWORK) && !consent_kept(0, GRANT_NETWORK));
    assert_eq!(data_files(b"a\n../b\n\nc/d\n"), vec!["a", "c/d"]);
}

#[test]
fn foreplay_manifest_and_catalog_round_trip() {
    let manifest_text = "\
name=fernbank
version=0.1.0
program=fernbank
summary=Fernbank Island open-world Foreplay sandbox
license=GPL-3.0-only
engine=foreplay
fpkit_level=fernbank-island
fpkit_project=Game.fpproject
fpkit_plugins=island-world,jetpack,neptune-water
fpkit_fullscreen=1
fpkit_gamepad=1
category=games
";
    let m = Manifest::parse(manifest_text).expect("sex-pkg must accept fpkit extension keys");
    assert_eq!(m.name, "fernbank");
    assert_eq!(m.program, "fernbank");
    assert_eq!(m.version, Version([0, 1, 0, 0]));
    assert_eq!(m.license, "GPL-3.0-only");
    assert_eq!(m.grants, 0, "unknown fpkit_* keys must never grant ambient authority");

    let pkg = build(
        &m,
        &[
            ("bin/fernbank", b"\x7fELF fernbank"),
            ("data/Game.fpproject", br#"{"name":"Fernbank Island","launch":{"level":"fernbank-island"}}"#),
            ("data/controls.cfg", b"profile=fernbank-default\n"),
        ],
        SEED,
    )
    .expect("build foreplay sexpkg");
    let (layout, _) = verify(&pkg, &[public_key(SEED)]).expect("verify foreplay sexpkg");
    assert_eq!(layout.manifest, m);
    assert_eq!(layout.entries.len(), 3);

    let digest = hex(Sha256::digest(&pkg).as_slice());
    let catalog_line = format!(
        "name=fernbank version=0.1.0 file=fernbank-0.1.0.sexpkg bytes={} sha256={} grants=none category=games featured=1 summary=Fernbank Island open-world Foreplay sandbox",
        pkg.len(),
        digest
    );
    let items = index::parse(&catalog_line).expect("parse foreplay catalog item");
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].name, "fernbank");
    assert_eq!(items[0].category(), "games");
    assert!(items[0].featured);
}

mod catalogue_and_journal_tests {
    use super::*;
    use crate::blake3_cas::blake3;
    use crate::catalogue::*;
    use crate::journal::*;
    use alloc::collections::BTreeMap;

    #[derive(Default)]
    struct MemBackend {
        files: BTreeMap<String, Vec<u8>>,
        fail_write_prefix: Option<String>,
        fail_once: bool,
    }

    impl StoreBackend for MemBackend {
        fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
            self.files.get(path).cloned().ok_or(BackendError::NotFound)
        }
        fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
            if let Some(ref p) = self.fail_write_prefix {
                if path.starts_with(p.as_str()) {
                    if self.fail_once {
                        self.fail_write_prefix = None;
                        self.fail_once = false;
                    }
                    return Err(BackendError::Io(format!("injected write failure on {path}")));
                }
            }
            self.files.insert(path.into(), data.to_vec());
            Ok(())
        }
        fn remove(&mut self, path: &str) -> Result<(), BackendError> {
            self.files.remove(path);
            Ok(())
        }
        fn exists(&self, path: &str) -> bool {
            self.files.contains_key(path)
        }
        fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
            Ok(self.files.keys().filter(|k| k.starts_with(prefix)).cloned().collect())
        }
    }

    fn mk_pkg(name: &str, ver: &str, bin: &[u8], shared: &[u8], unique: &[u8], seed: [u8; 32]) -> Vec<u8> {
        let mut m = Manifest::new(name, ver);
        m.summary = format!("{name} v{ver}");
        m.license = "GPL-3.0-only".into();
        m.grants = GRANT_NETWORK;
        build(
            &m,
            &[
                (&format!("bin/{name}"), bin),
                ("data/shared.dat", shared),
                ("data/unique.dat", unique),
            ],
            seed,
        )
        .unwrap()
    }

    #[test]
    fn signed_catalogue_verifies_and_rejects_tamper_unsigned_untrusted_and_downgrade() {
        let seed = [0x42; 32];
        let other = [0x99; 32];
        let pk = public_key(seed);
        let pkg = mk_pkg("widget", "1.0", b"\x7fELFwidget1", b"shared", b"u1", seed);
        let mut entry = CatalogueEntry::from_package("widget-1.0.sexpkg", &pkg, &[pk]).unwrap();
        entry.category = "tools".into();
        entry.depends = vec!["corelib".into()];
        let cat = CatalogueManifest::new("friends", 5, pk, vec![entry.clone()]);
        let text = cat.to_canonical_text();
        let sig = sign_catalogue_ed25519(text.as_bytes(), seed);

        let policy = TrustPolicy::ed25519(pk, 5).with_repo("friends");
        let parsed = verify_catalogue(text.as_bytes(), sig.as_bytes(), &policy).unwrap();
        assert_eq!(parsed, cat);

        // Also verify raw 64-byte binary Ed25519 signature (without trimming binary bytes).
        let raw_sig_hex = sig.trim().strip_prefix(SIG_PREFIX_ED25519).unwrap();
        let raw_sig_bytes = unhex::<64>(raw_sig_hex.as_bytes()).unwrap();
        assert_eq!(verify_catalogue(text.as_bytes(), &raw_sig_bytes, &policy).unwrap(), cat);

        // Duplicate headers are rejected.
        let dup_hdr = format!("repo=friends\n{text}");
        let dup_sig = sign_catalogue_ed25519(dup_hdr.as_bytes(), seed);
        assert!(matches!(
            verify_catalogue(dup_hdr.as_bytes(), dup_sig.as_bytes(), &policy).unwrap_err(),
            CatalogueError::Malformed(_)
        ));

        // Entry min_epoch enforced both at catalogue verification and install_from_catalogue.
        let mut floor_entry = entry.clone();
        floor_entry.min_epoch = 10;
        let floor_cat = CatalogueManifest::new("friends", 5, pk, vec![floor_entry.clone()]);
        let floor_txt = floor_cat.to_canonical_text();
        let floor_sig = sign_catalogue_ed25519(floor_txt.as_bytes(), seed);
        assert!(matches!(
            verify_catalogue(floor_txt.as_bytes(), floor_sig.as_bytes(), &TrustPolicy::ed25519(pk, 0)).unwrap_err(),
            CatalogueError::EpochDowngrade { seen: 5, min_required: 10 }
        ));
        let mut floor_engine = StoreEngine::new(MemBackend::default());
        assert!(matches!(
            floor_engine
                .install_from_catalogue("friends", 5, &floor_entry, &pkg, None, &[pk], false, true)
                .unwrap_err(),
            StoreError::Catalogue(CatalogueError::EpochDowngrade { seen: 5, min_required: 10 })
        ));
        assert_eq!(floor_engine.cas_usage(), (0, 0, 0));

        // Unsigned rejected.
        assert_eq!(
            verify_catalogue(text.as_bytes(), b"  \n", &policy).unwrap_err(),
            CatalogueError::Unsigned
        );
        // Tampered manifest rejected.
        let mut bad_text = text.clone().into_bytes();
        let pos = text.find("summary=").unwrap() + 9;
        bad_text[pos] ^= 1;
        assert_eq!(
            verify_catalogue(&bad_text, sig.as_bytes(), &policy).unwrap_err(),
            CatalogueError::InvalidSignature
        );
        // Untrusted signer rejected.
        let untrusted_policy = TrustPolicy::ed25519(public_key(other), 0);
        assert_eq!(
            verify_catalogue(text.as_bytes(), sig.as_bytes(), &untrusted_policy).unwrap_err(),
            CatalogueError::UntrustedKey
        );
        // Epoch downgrade rejected.
        let newer_floor = TrustPolicy::ed25519(pk, 6);
        assert!(matches!(
            verify_catalogue(text.as_bytes(), sig.as_bytes(), &newer_floor).unwrap_err(),
            CatalogueError::EpochDowngrade { seen: 5, min_required: 6 }
        ));
        // Wrong repo rejected.
        let wrong_repo = TrustPolicy::ed25519(pk, 0).with_repo("other");
        assert!(matches!(
            verify_catalogue(text.as_bytes(), sig.as_bytes(), &wrong_repo).unwrap_err(),
            CatalogueError::RepoMismatch { .. }
        ));
        // Tampered package rejected against signed entry (size/sha256/blake3).
        let mut bad_pkg = pkg.clone();
        let bad_idx = bad_pkg.len() - 10;
        bad_pkg[bad_idx] ^= 0x55;
        assert_eq!(
            verify_package_for_entry(&bad_pkg, &entry, &[pk]).unwrap_err(),
            CatalogueError::Sha256Mismatch
        );
        // BLAKE3 mismatch rejected even if sha256 were spoofed in entry.
        let mut spoof = entry.clone();
        spoof.blake3_uri = blake3(b"something-else").to_uri();
        assert_eq!(
            verify_package_for_entry(&pkg, &spoof, &[pk]).unwrap_err(),
            CatalogueError::Blake3Mismatch
        );
        // Manifest-swap attack (validly signed different version) rejected.
        let pkg2 = mk_pkg("widget", "2.0", b"\x7fELFwidget2", b"shared", b"u2", seed);
        let mut spoof2 = CatalogueEntry::from_package("widget-2.0.sexpkg", &pkg2, &[pk]).unwrap();
        spoof2.version = Version::parse("1.0").unwrap();
        assert!(matches!(
            verify_package_for_entry(&pkg2, &spoof2, &[pk]).unwrap_err(),
            CatalogueError::ManifestMismatch(_)
        ));
    }

    #[cfg(feature = "pq")]
    #[test]
    fn pq_hybrid_ed25519_mldsa87_catalogue_verifies_and_rejects_downgrade_or_tamper() {
        let ed_seed = [0x11; 32];
        let mldsa_seed = [0x22; 32];
        let sk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed);
        let vk = sk.verifying_key().to_bytes();
        let ed_pk = public_key(ed_seed);
        let pkg = mk_pkg("pqapp", "1.0", b"\x7fELFpq", b"s", b"u", ed_seed);
        let entry = CatalogueEntry::from_package("pqapp-1.0.sexpkg", &pkg, &[ed_pk]).unwrap();
        let cat = CatalogueManifest::new("pqrepo", 1, ed_pk, vec![entry]);
        let text = cat.to_canonical_text();

        let hybrid_sig = sign_catalogue_hybrid(text.as_bytes(), ed_seed, mldsa_seed).unwrap();
        let pq_policy = TrustPolicy::hybrid(ed_pk, vk, 1);
        assert_eq!(verify_catalogue(text.as_bytes(), hybrid_sig.as_bytes(), &pq_policy).unwrap(), cat);

        // Classical-only Ed25519 downgraded signature MUST be rejected under require_pq policy.
        let classical_sig = sign_catalogue_ed25519(text.as_bytes(), ed_seed);
        assert_eq!(
            verify_catalogue(text.as_bytes(), classical_sig.as_bytes(), &pq_policy).unwrap_err(),
            CatalogueError::SignatureDowngrade
        );

        // Flipping one byte in the ML-DSA-87 half MUST fail verification.
        let mut tampered = hybrid_sig.into_bytes();
        let last = tampered.len() - 4;
        tampered[last] = if tampered[last] == b'0' { b'1' } else { b'0' };
        assert_eq!(
            verify_catalogue(text.as_bytes(), &tampered, &pq_policy).unwrap_err(),
            CatalogueError::InvalidSignature
        );
    }

    #[test]
    fn atomic_journal_install_upgrade_rollback_prune_preserves_sibling_and_user_files() {
        let seed = [0x33; 32];
        let pk = public_key(seed);
        let mut engine = StoreEngine::new(MemBackend::default());
        engine.trust_key(pk).unwrap();

        let shared = b"shared-runtime-asset-bytes";
        let sib_pkg = mk_pkg("sibling", "1.0", b"\x7fELFsibling", shared, b"sib-only", seed);
        let sib_entry = CatalogueEntry::from_package("sibling-1.0.sexpkg", &sib_pkg, &[pk]).unwrap();
        let w1_pkg = mk_pkg("widget", "1.0", b"\x7fELFwidget-v1", shared, b"w-v1-only", seed);
        let w1_entry = CatalogueEntry::from_package("widget-1.0.sexpkg", &w1_pkg, &[pk]).unwrap();
        let w2_pkg = mk_pkg("widget", "2.0", b"\x7fELFwidget-v2", shared, b"w-v2-only", seed);
        let w2_entry = CatalogueEntry::from_package("widget-2.0.sexpkg", &w2_pkg, &[pk]).unwrap();

        // Install sibling and widget v1 sharing `shared`.
        let r_sib = engine.install_from_catalogue("friends", 1, &sib_entry, &sib_pkg, None, &[pk], false, true).unwrap();
        assert_eq!(r_sib.kind, TxKind::Install);
        let r_w1 = engine.install_from_catalogue("friends", 1, &w1_entry, &w1_pkg, None, &[pk], false, true).unwrap();
        assert_eq!(r_w1.dedup_blobs_reused, 1, "shared blob must deduplicate");

        // User-saved file inside widget's data folder must survive upgrade and prune.
        engine.backend_mut().write_atomic("data/widget/user-notes.txt", b"keep me").unwrap();

        // Downgrade / repo takeover / reserved program rejected without mutation.
        assert!(matches!(
            engine.install_from_catalogue("evil", 1, &w1_entry, &w1_pkg, None, &[pk], false, true).unwrap_err(),
            StoreError::Catalogue(CatalogueError::RepoMismatch { .. })
        ));
        let mut reserved = Manifest::new("spindle", "1.0");
        reserved.summary = "evil".into();
        let res_pkg = build(&reserved, &[("bin/spindle", b"\x7fELF")], seed).unwrap();
        let res_entry = CatalogueEntry::from_package("spindle.sexpkg", &res_pkg, &[pk]).unwrap();
        assert!(matches!(
            engine.install_from_catalogue("friends", 1, &res_entry, &res_pkg, None, &[pk], false, true).unwrap_err(),
            StoreError::ReservedProgram(_)
        ));

        // Transient extract failure during upgrade rolls back cleanly to v1.
        engine.backend_mut().fail_write_prefix = Some("data/widget/unique.dat".into());
        engine.backend_mut().fail_once = true;
        let fail = engine.install_from_catalogue("friends", 2, &w2_entry, &w2_pkg, None, &[pk], false, true).unwrap_err();
        assert!(matches!(fail, StoreError::ExtractFailed { rolled_back: true, .. }));
        assert_eq!(engine.execution_metadata("widget").unwrap().version, Version::parse("1.0").unwrap());
        assert_eq!(engine.backend().read("bin/widget").unwrap(), b"\x7fELFwidget-v1");
        assert_eq!(engine.backend().read("data/widget/unique.dat").unwrap(), b"w-v1-only");
        assert_eq!(engine.cas_usage().2, 0, "rollback must leave zero orphan CAS bytes");

        // Upgrade v1 -> v2 succeeds, keeps prev=1.0, rejects v1 downgrade without flag.
        let r_w2 = engine.install_from_catalogue("friends", 2, &w2_entry, &w2_pkg, None, &[pk], false, true).unwrap();
        assert_eq!(r_w2.kind, TxKind::Upgrade);
        assert_eq!(engine.execution_metadata("widget").unwrap().version, Version::parse("2.0").unwrap());
        assert_eq!(engine.previous_metadata("widget").unwrap().version, Version::parse("1.0").unwrap());
        assert!(matches!(
            engine.install_from_catalogue("friends", 3, &w1_entry, &w1_pkg, None, &[pk], false, true).unwrap_err(),
            StoreError::Catalogue(CatalogueError::VersionDowngrade { .. })
        ));

        // Rollback v2 -> v1 and verify binary + data match v1.
        engine.rollback("widget").unwrap();
        assert_eq!(engine.execution_metadata("widget").unwrap().version, Version::parse("1.0").unwrap());
        assert_eq!(engine.backend().read("bin/widget").unwrap(), b"\x7fELFwidget-v1");

        // Crash-recovery test: corrupt WAL is reported/skipped while valid Prepared + Committed WALs recover!
        let stale_wal = JournalRecord {
            tx_id: 99,
            kind: TxKind::Install,
            state: TxState::Prepared,
            program: "ghost".into(),
            name: "ghost".into(),
            touched_paths: vec!["bin/ghost".into()],
            backup_files: vec![],
            added_blobs: vec![blake3(b"orphan-bytes")],
        };
        let committed_wal = JournalRecord {
            tx_id: 100,
            kind: TxKind::Install,
            state: TxState::Committed,
            program: "widget".into(),
            name: "widget".into(),
            touched_paths: vec!["bin/widget".into()],
            backup_files: vec![],
            added_blobs: vec![],
        };
        engine.backend_mut().write_atomic("bin/ghost", b"partial").unwrap();
        engine.backend_mut().write_atomic(&format!("cas/{}", blake3(b"orphan-bytes").to_hex()), b"orphan-bytes").unwrap();
        engine.backend_mut().write_atomic("journal/99.wal", &stale_wal.encode()).unwrap();
        engine.backend_mut().write_atomic("journal/100.wal", &committed_wal.encode()).unwrap();
        engine.backend_mut().write_atomic("journal/55.wal", b"corrupt-no-checksum").unwrap();
        let rec = engine.recover_pending().unwrap();
        assert_eq!(rec.recovered, 1);
        assert_eq!(rec.cleaned_committed, 1);
        assert_eq!(rec.corrupt, vec![55]);
        assert!(rec.failed_rollbacks.is_empty());
        assert!(!engine.backend().exists("bin/ghost"));
        assert!(engine.execution_metadata("widget").is_some(), "committed WAL must never roll back");
        assert_eq!(engine.cas_usage().2, 12, "corrupt WAL must block orphan GC");
        // Clean corrupt WAL before final GC and store-empty checks.
        engine.backend_mut().remove("journal/55.wal").unwrap();
        engine.gc_orphans().unwrap();
        assert_eq!(engine.cas_usage().2, 0);

        // JournalRecord::decode rejects path traversal in touch= / backup=.
        let bad_wal_body = "tx_id=1\nkind=install\nstate=prepared\nprogram=evil\nname=evil\ntouch=../escape\n";
        let bad_wal = format!("{bad_wal_body}checksum={}\n", blake3(bad_wal_body.as_bytes()).to_hex());
        assert!(matches!(
            JournalRecord::decode(1, bad_wal.as_bytes()).unwrap_err(),
            StoreError::CorruptJournal { tx_id: 1 }
        ));

        // InstalledMeta escapes newlines/equals and rejects malformed publisher/epoch/grants.
        let mut tricky = engine.execution_metadata("widget").unwrap();
        tricky.summary = "Line1\nepoch=999\nline=2".into();
        let round = InstalledMeta::parse(&tricky.to_text()).unwrap();
        assert_eq!(round.summary, "Line1\nepoch=999\nline=2");
        assert_eq!(round.epoch, tricky.epoch);
        assert!(InstalledMeta::parse(&tricky.to_text().replace("epoch=1", "epoch=bad")).is_err());
        assert!(InstalledMeta::parse(&tricky.to_text().replace("grants=network", "grants=root")).is_err());

        // Prune widget: sibling app, shared blob, and user-notes.txt stay untouched; zero orphan bytes!
        engine.prune("widget").unwrap();
        assert!(engine.execution_metadata("widget").is_none());
        assert!(!engine.backend().exists("bin/widget"));
        assert!(!engine.backend().exists("data/widget/unique.dat"));
        assert_eq!(engine.backend().read("data/widget/user-notes.txt").unwrap(), b"keep me");
        assert_eq!(engine.backend().read("bin/sibling").unwrap(), b"\x7fELFsibling");
        assert_eq!(engine.backend().read("data/sibling/shared.dat").unwrap(), shared);
        assert!(engine.backend().exists(&format!("cas/{}", blake3(shared).to_hex())));
        assert_eq!(engine.cas_usage().2, 0);

        // Prune sibling: zero CAS blobs, zero bytes, zero registry files, zero pending WALs!
        engine.prune("sibling").unwrap();
        assert_eq!(engine.cas_usage(), (0, 0, 0));
        assert!(engine.list_installed().is_empty());
        assert!(
            engine
                .backend()
                .list_prefix("journal/")
                .unwrap()
                .into_iter()
                .all(|p| p == "journal/next_tx_id")
        );
    }

    #[test]
    fn mid_install_mid_rollback_mid_prune_failure_and_wal_preservation() {
        let seed = [0x77; 32];
        let pk = public_key(seed);
        let mut engine = StoreEngine::new(MemBackend::default());
        engine.trust_key(pk).unwrap();

        let p1 = mk_pkg("alpha", "1.0", b"\x7fELFalpha-v1", b"sh", b"u1", seed);
        let e1 = CatalogueEntry::from_package("alpha-1.0.sexpkg", &p1, &[pk]).unwrap();
        let p2 = mk_pkg("alpha", "2.0", b"\x7fELFalpha-v2", b"sh", b"u2", seed);
        let e2 = CatalogueEntry::from_package("alpha-2.0.sexpkg", &p2, &[pk]).unwrap();

        // Mid-install failure removes partial bin/alpha and leaves zero CAS orphans.
        engine.backend_mut().fail_write_prefix = Some("registry/alpha/meta.txt".into());
        assert!(matches!(
            engine.install_from_catalogue("friends", 1, &e1, &p1, None, &[pk], false, true).unwrap_err(),
            StoreError::ExtractFailed { rolled_back: true, .. }
        ));
        engine.backend_mut().fail_write_prefix = None;
        assert!(!engine.backend().exists("bin/alpha"));
        assert_eq!(engine.cas_usage(), (0, 0, 0));

        // Install v1, upgrade to v2, then inject failure during rollback -> v2 preserved intact!
        engine.install_from_catalogue("friends", 1, &e1, &p1, None, &[pk], false, true).unwrap();
        engine.install_from_catalogue("friends", 2, &e2, &p2, None, &[pk], false, true).unwrap();
        engine.backend_mut().fail_write_prefix = Some("registry/alpha/meta.txt".into());
        // Note: rollback_wal restores meta.txt from CAS, which would also hit fail_write_prefix,
        // verifying that WAL is preserved when restore itself fails!
        assert!(matches!(
            engine.rollback("alpha").unwrap_err(),
            StoreError::ExtractFailed { rolled_back: false, .. }
        ));
        assert!(
            engine
                .backend()
                .list_prefix("journal/")
                .unwrap()
                .iter()
                .any(|p| p.ends_with(".wal")),
            "WAL must stay intact when rollback restore itself fails"
        );
        // Once disk recovers, recover_pending() rolls back cleanly to v2 with zero orphans!
        engine.backend_mut().fail_write_prefix = None;
        let rec = engine.recover_pending().unwrap();
        assert_eq!(rec.recovered, 1);
        assert_eq!(engine.execution_metadata("alpha").unwrap().version, Version::parse("2.0").unwrap());
        assert_eq!(engine.backend().read("bin/alpha").unwrap(), b"\x7fELFalpha-v2");
        assert_eq!(engine.cas_usage().2, 0);

        // Simulated mid-prune crash (bin/alpha removed, WAL still Prepared): recover_pending restores alpha!
        let meta = engine.execution_metadata("alpha").unwrap();
        let meta_d = blake3(meta.to_text().as_bytes());
        engine.backend_mut().write_atomic(&format!("cas/{}", meta_d.to_hex()), meta.to_text().as_bytes()).unwrap();
        let prune_wal = JournalRecord {
            tx_id: 200,
            kind: TxKind::Prune,
            state: TxState::Prepared,
            program: "alpha".into(),
            name: "alpha".into(),
            touched_paths: vec!["bin/alpha".into(), "registry/alpha/meta.txt".into()],
            backup_files: vec![
                ("bin/alpha".into(), meta.bin_blake3),
                ("registry/alpha/meta.txt".into(), meta_d),
            ],
            added_blobs: vec![meta_d],
        };
        engine.backend_mut().remove("bin/alpha").unwrap();
        engine.backend_mut().write_atomic("journal/200.wal", &prune_wal.encode()).unwrap();
        let rec2 = engine.recover_pending().unwrap();
        assert_eq!(rec2.recovered, 1);
        assert_eq!(engine.backend().read("bin/alpha").unwrap(), b"\x7fELFalpha-v2");
        assert_eq!(engine.execution_metadata("alpha").unwrap().version, Version::parse("2.0").unwrap());
        assert_eq!(engine.cas_usage().2, 0);

        // Persisted next_tx_id must exceed 200 after reopening.
        let b = engine.into_backend();
        let mut reopened = StoreEngine::new(b);
        let r = reopened.prune("alpha").unwrap();
        assert!(r.tx_id > 200, "tx_id {} must exceed prior WAL 200", r.tx_id);
        assert_eq!(reopened.cas_usage(), (0, 0, 0));
    }
}
