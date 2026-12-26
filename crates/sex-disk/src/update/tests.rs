use super::*;
use crate::install::tests::{image, run, scratch, seeds, tool, windows_disk};
use crate::install::{self, Mode};
use crate::MemDev;
use std::process::Command;

fn key() -> ed25519_compact::KeyPair { ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new([7u8; 32])) }
fn index_for(img: &[u8], version: u64) -> Vec<u8> {
    let sha: [u8; 32] = Sha256::digest(img).into();
    let hex: String = sha.iter().map(|b| format!("{b:02x}")).collect();
    format!("# SexOS release\nversion={version}\nimage=https://example.invalid/boot.img\nsha256={hex}\nbytes={}\n", img.len()).into_bytes()
}
fn sign(index: &[u8]) -> Vec<u8> {
    let s = key().sk.sign(index, None);
    s.as_ref().iter().map(|b| format!("{b:02x}")).collect::<String>().into_bytes()
}

#[test]
fn state_line_round_trip_and_steps() {
    let st = State {
        version: 3,
        candidate: 4,
        current: Slot::B,
        trial: Trial::Pending,
        prev: 3,
        once: 0,
        attempts: 2,
        epoch: 3,
        prev_epoch: 3,
        candidate_epoch: 4,
    };
    let mut menu = String::from(MENU_MARK);
    menu.push('\n');
    menu.push_str(&st.line());
    assert_eq!(State::parse(menu.as_bytes()).unwrap(), st);
    // Early boot #1 before Files starts: attempts 2 -> 1, still tries entry 1.
    let e1 = st.on_early_boot(Slot::B).unwrap();
    assert_eq!((e1.trial, e1.attempts, e1.default_entry()), (Trial::Pending, 1, 1));
    // Early boot #2 before Files starts: attempts 1 -> 0, DEFAULT_ENTRY reverts to prev (3)!
    let e2 = e1.on_early_boot(Slot::B).unwrap();
    assert_eq!((e2.trial, e2.attempts, e2.default_entry()), (Trial::Pending, 0, 3));
    assert_eq!(e2.on_early_boot(Slot::B), None);
    // The new slot starts: it may not become the default yet.
    let started = st.on_start(Slot::B).unwrap();
    assert_eq!((started.trial, started.attempts, started.default_entry()), (Trial::Started, 0, 3));
    // It answers: it is the default from now on, and its version and epoch count.
    let ok = started.on_healthy(Slot::B).unwrap();
    assert_eq!((ok.trial, ok.version, ok.effective_epoch(), ok.default_entry()), (Trial::None, 4, 4, 1));
    assert_eq!(ok.on_start(Slot::B), None);
    // It never answered, and the previous system started instead.
    let failed = started.on_start(Slot::A).unwrap();
    assert_eq!((failed.trial, failed.version, failed.default_entry()), (Trial::Failed, 3, 3));
    assert_eq!(failed.on_healthy(Slot::A), None);
}

#[test]
fn trial_that_cannot_read_the_disk_goes_back() {
    let st = State {
        version: 3,
        candidate: 4,
        current: Slot::B,
        trial: Trial::Pending,
        prev: 3,
        once: 0,
        attempts: 2,
        epoch: 3,
        prev_epoch: 3,
        candidate_epoch: 4,
    };
    let started = st.on_start(Slot::B).unwrap();
    // Started, the desktop answers, but the data disk is in a format it cannot read.
    let gone = started.on_unreadable(Slot::B).unwrap();
    assert_eq!((gone.trial, gone.version, gone.default_entry()), (Trial::Failed, 3, 3));
    // Never marked healthy afterwards, and an accepted system is never failed this way.
    assert_eq!(gone.on_healthy(Slot::B), None);
    let ok = started.on_healthy(Slot::B).unwrap();
    assert_eq!(ok.on_unreadable(Slot::B), None);
    // Booted in the other slot: not this trial's business.
    assert_eq!(started.on_unreadable(Slot::A), None);
}

#[test]
fn index_needs_the_release_key() {
    let img = vec![0x42u8; 4096];
    let idx = index_for(&img, 9);
    let sig = sign(&idx);
    let pk: [u8; 32] = *key().pk;
    let got = verify_index(&idx, &sig, &pk).unwrap();
    assert_eq!((got.version, got.bytes), (9, 4096));
    // Any change to the index, or another key, fails.
    let mut bent = idx.clone();
    *bent.iter_mut().find(|b| **b == b'9').unwrap() = b'8';
    assert_eq!(verify_index(&bent, &sig, &pk).unwrap_err(), Error::BadSignature);
    let other = *ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new([8u8; 32])).pk;
    assert_eq!(verify_index(&idx, &sig, &other).unwrap_err(), Error::BadSignature);
}

#[test]
fn update_tries_the_other_slot_once() {
    if !tool("sgdisk") || !tool("mformat") { return; }
    let dir = scratch("update");
    let img = image(&dir);
    let (path, _, _) = windows_disk(&dir);
    let mut d = MemDev(std::fs::read(&path).unwrap());
    let mut p = install::plan(&mut d, Mode::FreeSpace(None), &seeds(1)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(img.clone()), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();
    assert_eq!((sys.a.1, sys.b.1), (p.slot_a_guid, p.slot_b_guid));
    let menu = sys.read_menu(&mut d).unwrap();
    assert_eq!(State::parse(&menu).unwrap(), State::fresh());
    assert!(std::str::from_utf8(&menu).unwrap().contains("DEFAULT_ENTRY=1\n"));

    // A new image: same layout, a new kernel.
    let mut new_img = img.clone();
    let at = new_img.windows(12).position(|w| w == b"kernel bytes").unwrap();
    new_img[at..at + 12].copy_from_slice(b"KERNEL BYTES");
    let idx = index_for(&new_img, 5);
    let index = verify_index(&idx, &sign(&idx), &key().pk).unwrap();
    // An image that is not the one the index names is refused before any write.
    let before = d.0.clone();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &index, &mut MemDev(img.clone()), &mut |_| {}).unwrap_err(), Error::BadSignature);
    assert!(d.0 == before);
    // Running from A, the update goes to B.
    let slot = apply(&mut d, &sys, p.slot_a_guid, &index, &mut MemDev(new_img.clone()), &mut |_| {}).unwrap();
    assert_eq!(slot, Slot::B);
    let b = sys.b.0.first as usize * 512;
    assert!(d.0[b..b + new_img.len()] == new_img[..]);
    let menu = sys.read_menu(&mut d).unwrap();
    let text = std::str::from_utf8(&menu).unwrap();
    let st = State::parse(&menu).unwrap();
    assert_eq!(
        st,
        State {
            version: 0,
            candidate: 5,
            current: Slot::B,
            trial: Trial::Pending,
            prev: 2,
            once: 0,
            attempts: DEFAULT_EARLY_ATTEMPTS,
            epoch: 0,
            prev_epoch: 0,
            candidate_epoch: 5,
        }
    );
    let a_text = std::str::from_utf8(&p.slot_a_guid.text()).unwrap().to_string();
    let b_text = std::str::from_utf8(&p.slot_b_guid.text()).unwrap().to_string();
    assert!(text.contains(&format!(":SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=guid://{b_text}/sexos-kernel")), "{text}");
    assert!(text.contains(&format!("{PREVIOUS_TITLE}\n    PROTOCOL=limine\n    KERNEL_PATH=guid://{a_text}/sexos-kernel")), "{text}");
    assert!(text.contains(":Windows\n    PROTOCOL=efi_chainload"), "{text}");
    assert_eq!(menu.len(), MENU_BYTES);
    // The ESP's FAT still agrees: the menu file reads back as written.
    let file = dir.join("updated.img");
    std::fs::write(&file, &d.0).unwrap();
    let esp = format!("{}@@{}", file.display(), sys.esp.first * 512);
    assert_eq!(run(Command::new("mtype").args(["-i", &esp, "::/EFI/BOOT/LIMINE.CFG"])).as_bytes(), &menu[..]);

    // Before B has had its try, another update is refused: the menu would start a slot
    // being rewritten.
    let idx9 = index_for(&img, 9);
    let index9 = verify_index(&idx9, &sign(&idx9), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &index9, &mut MemDev(new_img.clone()), &mut |_| {}).unwrap_err(), Error::Pending);

    // B starts: the trial begins, and the default falls back to A until B answers.
    let started = st.on_start(Slot::B).unwrap();
    sys.write_menu(&mut d, &restate(&menu, &started).unwrap()).unwrap();
    let m = sys.read_menu(&mut d).unwrap();
    assert!(std::str::from_utf8(&m).unwrap().contains("DEFAULT_ENTRY=2\n"));
    assert_eq!(State::parse(&m).unwrap().trial, Trial::Started);
    let ok = State::parse(&m).unwrap().on_healthy(Slot::B).unwrap();
    sys.write_menu(&mut d, &restate(&m, &ok).unwrap()).unwrap();
    let m = sys.read_menu(&mut d).unwrap();
    assert!(std::str::from_utf8(&m).unwrap().contains("DEFAULT_ENTRY=1\n"));
    assert_eq!(State::parse(&m).unwrap().version, 5);

    // The same release again is refused (no rollback), from either slot.
    assert_eq!(apply(&mut d, &sys, p.slot_b_guid, &index, &mut MemDev(new_img.clone()), &mut |_| {}).unwrap_err(), Error::Older);
    // A newer one from B goes to A, and B is now the previous system.
    let idx6 = index_for(&img, 6);
    let index6 = verify_index(&idx6, &sign(&idx6), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_b_guid, &index6, &mut MemDev(img.clone()), &mut |_| {}).unwrap(), Slot::A);
    let m = sys.read_menu(&mut d).unwrap();
    let text = std::str::from_utf8(&m).unwrap();
    assert!(text.contains(&format!("{PREVIOUS_TITLE}\n    PROTOCOL=limine\n    KERNEL_PATH=guid://{b_text}/sexos-kernel")), "{text}");
    assert_eq!(text.matches(PREVIOUS_TITLE).count(), 1);
    assert_eq!(text.matches(":Windows").count(), 1);
    std::fs::write(&file, &d.0).unwrap();
    assert!(run(Command::new("sgdisk").arg("-v").arg(&file)).contains("No problems found"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn legacy_16k_menu_upgrades_to_64k_on_large_dual_slot_update() {
    use crate::fat::{self, Fat};
    use crate::install::pad_to;

    // Build a realistic ~10 KiB limine.cfg (like SexOS with many MODULE_PATH entries)
    // where Slot B + Slot A fallback (~20 KiB) exceeds the old 16 KiB MENU_BYTES limit.
    let mut big_cfg = String::from("TIMEOUT=3\nSERIAL=yes\n\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n");
    for i in 0..110 {
        big_cfg.push_str(&format!("    MODULE_PATH=boot:///SERVERS/MOD{i:03}    # service module {i:03}\n"));
    }
    assert!(big_cfg.len() > 6_000 && big_cfg.len() < 10_000, "cfg len={}", big_cfg.len());

    // Pure-Rust FAT32 boot image (40 MiB).
    let make_img = |cfg: &str, kernel_tag: &[u8]| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.write_file(&mut img, "/LIMINE.CFG", cfg.as_bytes()).unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", kernel_tag).unwrap();
        img.0
    };
    let img_v1 = make_img(&big_cfg, b"kernel-v1");
    let img_v2 = make_img(&big_cfg, b"kernel-v2");

    // Install on a fresh 2 GiB virtual disk.
    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(42)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(img_v1.clone()), &mut |_| {}).unwrap();

    // Downgrade the ESP's LIMINE.CFG to a legacy 16 KiB file to simulate an already-installed disk.
    {
        let mut esp = Window::new(&mut d, p.esp.first, p.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        let cur = f.read_file(&mut esp, MENU_PATH).unwrap();
        assert_eq!(cur.len(), MENU_BYTES);
        let text = core::str::from_utf8(&cur).unwrap();
        let mut stripped = String::new();
        for line in text.lines() {
            if line.starts_with('#') && line.len() > 64 && line[1..].bytes().all(|b| b == b' ') { continue; }
            stripped.push_str(line);
            stripped.push('\n');
        }
        let legacy = pad_to(stripped.into_bytes(), LEGACY_MENU_BYTES).unwrap();
        assert_eq!(legacy.len(), LEGACY_MENU_BYTES);
        f.write_file(&mut esp, MENU_PATH, &legacy).unwrap();
    }

    // System::find accepts the legacy 16 KiB menu, and restate keeps it 16 KiB in place.
    let sys_legacy = System::find(&mut d).unwrap();
    assert_eq!(sys_legacy.menu.sectors as usize * SECTOR, LEGACY_MENU_BYTES);
    let old_menu = sys_legacy.read_menu(&mut d).unwrap();
    assert_eq!(old_menu.len(), LEGACY_MENU_BYTES);
    let restated_legacy = restate(&old_menu, &State::fresh()).unwrap();
    assert_eq!(restated_legacy.len(), LEGACY_MENU_BYTES);
    sys_legacy.write_menu(&mut d, &restated_legacy).unwrap();

    // OTA update with a ~10 KiB limine.cfg produces a ~20 KiB dual-slot menu (Slot B + Slot A),
    // which previously failed with Error::NoSpace under 16 KiB, and now upgrades cleanly to 64 KiB.
    let idx = index_for(&img_v2, 2);
    let index = verify_index(&idx, &sign(&idx), &key().pk).unwrap();
    let slot = apply(&mut d, &sys_legacy, p.slot_a_guid, &index, &mut MemDev(img_v2), &mut |_| {}).unwrap();
    assert_eq!(slot, Slot::B);

    // Re-finding the system discovers the new 64 KiB menu cleanly.
    let sys_new = System::find(&mut d).unwrap();
    assert_eq!(sys_new.menu.sectors as usize * SECTOR, MENU_BYTES);
    let upgraded = sys_new.read_menu(&mut d).unwrap();
    assert_eq!(upgraded.len(), MENU_BYTES);
    let text = core::str::from_utf8(&upgraded).unwrap();
    assert!(text.contains(PREVIOUS_TITLE), "missing previous slot fallback");
    assert_eq!(State::parse(&upgraded).unwrap().trial, Trial::Pending);

    // Subsequent in-place restate works at 64 KiB.
    let started = State::parse(&upgraded).unwrap().on_start(Slot::B).unwrap();
    let restated_64k = restate(&upgraded, &started).unwrap();
    assert_eq!(restated_64k.len(), MENU_BYTES);
    sys_new.write_menu(&mut d, &restated_64k).unwrap();
    assert_eq!(State::parse(&sys_new.read_menu(&mut d).unwrap()).unwrap().trial, Trial::Started);
}

#[test]
fn boot_once_starts_an_entry_one_time() {
    let menu = b"# SexOS boot menu\n# sexos-state version=6 candidate=6 current=a trial=none prev=9\nDEFAULT_ENTRY=1\n:SexOS\n    PROTOCOL=limine\n::sub\n:SexOS safe start\n:SexOS with NVIDIA GPU\n:SexOS previous system\n";
    assert_eq!(entry_number(menu, "SexOS with NVIDIA GPU"), Some(3));
    assert_eq!(entry_number(menu, "sexos with nvidia gpu"), Some(3));
    assert_eq!(entry_number(menu, "SexOS"), Some(1));
    assert_eq!(entry_number(menu, "sub"), None);
    assert_eq!(entry_number(menu, "nothing"), None);
    let st = State {
        version: 6,
        candidate: 6,
        current: Slot::A,
        trial: Trial::None,
        prev: 9,
        once: 0,
        attempts: 0,
        epoch: 6,
        prev_epoch: 0,
        candidate_epoch: 6,
    };
    let once = st.boot_once(3).unwrap();
    assert_eq!(once.default_entry(), 3);
    assert!(once.line().ends_with(" once=3\n"));
    // An old line has no `once`, and a written one reads back.
    let text = format!("{}\n{}", MENU_MARK, once.line());
    assert_eq!(State::parse(text.as_bytes()).unwrap(), once);
    assert!(!st.line().contains("once"));
    // The start that follows uses it up.
    let after = once.on_start(Slot::A).unwrap();
    assert_eq!(after, st);
    assert_eq!(after.default_entry(), 1);
    assert_eq!(st.on_start(Slot::A), None);
    // Never during a trial, never entry 0.
    assert!(State { trial: Trial::Pending, ..st }.boot_once(3).is_none());
    assert!(State { trial: Trial::Started, ..st }.boot_once(3).is_none());
    assert!(st.boot_once(0).is_none());
}

#[test]
fn esp_files_and_compose_keep_esp_paths() {
    let menu = b"# SexOS boot menu\n:SexOS\n    MODULE_PATH=guid://x/servers/a\n:SexOS with NVIDIA GPU\n    MODULE_PATH=guid://x/servers/sexgpu-nv\n    MODULE_PATH=boot:///EFI/SEXOS/NVGSP.PAK\n:Other\n";
    assert!(esp_files(menu, 1).is_empty());
    assert_eq!(esp_files(menu, 2), vec![String::from("/EFI/SEXOS/NVGSP.PAK")]);
    assert!(esp_files(menu, 3).is_empty());
    let cfg = ":SexOS\n    MODULE_PATH=boot:///servers/a\n:SexOS with NVIDIA GPU\n    MODULE_PATH=boot:///EFI/SEXOS/NVGSP.PAK\n";
    let slot = crate::gpt::Guid([7; 16]);
    let out = install::compose(cfg, slot, &[], &State::fresh()).unwrap();
    let text = core::str::from_utf8(&out).unwrap();
    assert!(text.contains("MODULE_PATH=boot:///EFI/SEXOS/NVGSP.PAK\n"));
    assert!(!text.contains("boot:///servers/a"));
}

#[cfg(feature = "hybrid-ota")]
#[test]
fn root_delegated_hybrid_ota_and_sha384_blake3_enforced() {
    use sex_crypt::hybrid::{blake3_hash, sha384, HybridSignKey, RootSignKey};
    let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    let img = vec![0xA5u8; 4096];
    let mut dev = MemDev(img.clone());
    let d = hash_all(&mut dev, 0, img.len() as u64).unwrap();
    assert_eq!(d.sha384, sha384(&img));
    assert_eq!(d.blake3, Some(blake3_hash(&img)));

    let index_txt = format!(
        "# SexOS release\nversion=42\nimage=sexos-boot.img\nsha256={}\nsha384={}\nblake3={}\nbytes={}\n",
        hex(&d.sha256), hex(&d.sha384), hex(&d.blake3.unwrap()), img.len()
    );
    let root = RootSignKey::from_seeds([1; 32], [2; 32], [3; 32], [4; 32]);
    let rel = HybridSignKey::from_seeds([5; 32], [6; 32]);
    let rel_vk = rel.verifying_key().to_bytes();
    let del_sig = root.sign(ROOT_DELEGATION_DOMAIN, &rel_vk).unwrap();
    let hsig = rel.sign(HYBRID_INDEX_DOMAIN, index_txt.as_bytes()).unwrap();

    // Valid 2-tier root -> delegation -> release -> manifest chain passes (including # comment in hpub).
    let hpub_file = format!("# comment\n{}\n", hex(&rel_vk));
    let parsed = verify_root_delegated_index(
        index_txt.as_bytes(),
        hex(&hsig.to_bytes()).as_bytes(),
        hpub_file.as_bytes(),
        hex(&del_sig.to_bytes()).as_bytes(),
        &root.verifying_key().to_bytes(),
    )
    .unwrap();
    assert_eq!(parsed.version, 42);
    assert!(d.matches(&parsed));

    // Tampered sha384 or blake3 in index MUST fail Digests::matches even when sha256 matches.
    let mut bad_384 = parsed.clone();
    bad_384.sha384.as_mut().unwrap()[0] ^= 0xFF;
    assert!(!d.matches(&bad_384));
    let mut bad_b3 = parsed.clone();
    bad_b3.blake3.as_mut().unwrap()[0] ^= 0xFF;
    assert!(!d.matches(&bad_b3));

    // Malformed sha384 line MUST be rejected (not silently ignored).
    let corrupt = format!("version=42\nimage=sexos-boot.img\nsha256={}\nsha384=deadbeef\nbytes=4096\n", hex(&d.sha256));
    assert!(Index::parse(corrupt.as_bytes()).is_err());

    // Wrong root key or tampered delegation MUST be refused.
    let other_root = RootSignKey::from_seeds([9; 32], [8; 32], [7; 32], [6; 32]);
    assert!(verify_root_delegated_index(
        index_txt.as_bytes(),
        &hsig.to_bytes(),
        &rel_vk,
        &del_sig.to_bytes(),
        &other_root.verifying_key().to_bytes(),
    )
    .is_err());
    let mut bad_del = del_sig.to_bytes();
    bad_del[0] ^= 1;
    assert!(verify_root_delegated_index(
        index_txt.as_bytes(),
        &hsig.to_bytes(),
        &rel_vk,
        &bad_del,
        &root.verifying_key().to_bytes(),
    )
    .is_err());
}

fn pure_image_with_reads(reads_mark: Option<&str>, kernel_tag: &[u8]) -> Vec<u8> {
    let mut img = MemDev(vec![0u8; 40 << 20]);
    fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
    let f = Fat::open(&mut img).unwrap();
    f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
    f.mkdir_p(&mut img, "/SERVERS").unwrap();
    let cfg = b"TIMEOUT=3\nSERIAL=yes\n\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n    MODULE_PATH=boot:///SERVERS/SEXFILES\n";
    let efi: Vec<u8> = (0..16_384u32).map(|i| (i * 11 % 251) as u8).collect();
    f.write_file(&mut img, "/LIMINE.CFG", cfg).unwrap();
    f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &efi).unwrap();
    f.write_file(&mut img, "/KERNEL", kernel_tag).unwrap();
    if let Some(mark) = reads_mark {
        f.write_file(&mut img, "/SERVERS/SEXFILES", mark.as_bytes()).unwrap();
    } else {
        f.write_file(&mut img, "/SERVERS/SEXFILES", b"sexfiles-v1-no-mark").unwrap();
    }
    img.0
}

fn index_with_epoch(img: &[u8], version: u64, epoch: u64) -> Vec<u8> {
    let sha: [u8; 32] = Sha256::digest(img).into();
    let hex: String = sha.iter().map(|b| format!("{b:02x}")).collect();
    format!("# SexOS release\nversion={version}\nepoch={epoch}\nimage=https://example.invalid/boot.img\nsha256={hex}\nbytes={}\n", img.len()).into_bytes()
}

fn write_sexfs_superblock(dev: &mut MemDev<Vec<u8>>, store_first: u64, version: u32) {
    let sb_off = (store_first + 131072) as usize * SECTOR;
    let mut sb = [0u8; 64];
    sb[0..8].copy_from_slice(&0x3142_5346_5845_53u64.to_le_bytes());
    sb[8..16].copy_from_slice(&(version as u64).to_le_bytes());
    sb[16..24].copy_from_slice(&7u64.to_le_bytes());
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ 56u64;
    for c in sb[..56].chunks_exact(8) {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap()))
            .wrapping_mul(0x0000_0100_0000_01B3)
            .rotate_left(29);
    }
    let sum = h ^ (h >> 31);
    sb[56..64].copy_from_slice(&sum.to_le_bytes());
    dev.0[sb_off..sb_off + 64].copy_from_slice(&sb);
}

#[test]
fn update_rollback_reverts_confirmed_update_and_enforces_epoch_slot_and_sexfs_checks() {
    let img_v1 = pure_image_with_reads(Some("binary\nsexos.sexfs.reads=2\n"), b"kernel-v1");
    let img_v2 = pure_image_with_reads(Some("binary\nsexos.sexfs.reads=2\n"), b"kernel-v2");
    let img_v3 = pure_image_with_reads(Some("binary\nsexos.sexfs.reads=2\n"), b"kernel-v3");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(9)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(img_v1.clone()), &mut |_| {}).unwrap();
    write_sexfs_superblock(&mut d, p.store.first, 2);

    let sys = System::find(&mut d).unwrap();
    // 1. Fresh install has prev=0: rollback is rejected without touching menu.
    let before_fresh = sys.read_menu(&mut d).unwrap();
    assert_eq!(rollback(&mut d, &sys, Some(2)).unwrap_err(), Error::NotFound);
    assert_eq!(sys.read_menu(&mut d).unwrap(), before_fresh);

    // Seed Slot A at version=1, epoch=5, then apply same-epoch update v2 (version=2, epoch=5) to Slot B and confirm it (Trial::None).
    let st_a_e5 = State {
        version: 1,
        candidate: 1,
        current: Slot::A,
        trial: Trial::None,
        prev: 0,
        once: 0,
        attempts: 0,
        epoch: 5,
        prev_epoch: 0,
        candidate_epoch: 5,
    };
    sys.write_menu(&mut d, &restate(&before_fresh, &st_a_e5).unwrap()).unwrap();

    let idx2 = index_with_epoch(&img_v2, 2, 5);
    let index2 = verify_index(&idx2, &sign(&idx2), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &index2, &mut MemDev(img_v2), &mut |_| {}).unwrap(), Slot::B);
    let m = sys.read_menu(&mut d).unwrap();
    let started = State::parse(&m).unwrap().on_start(Slot::B).unwrap();
    let confirmed = started.on_healthy(Slot::B).unwrap();
    assert_eq!(confirmed.trial, Trial::None);
    assert_eq!(confirmed.effective_epoch(), 5);
    assert_eq!(confirmed.prev_epoch, 5);
    assert_eq!(confirmed.default_entry(), 1);
    sys.write_menu(&mut d, &restate(&m, &confirmed).unwrap()).unwrap();

    // 2. Valid manual rollback at same security epoch reverts confirmed Trial::None back to Slot A (prev=2).
    assert_eq!(rollback(&mut d, &sys, None).unwrap(), Slot::A);
    let after = sys.read_menu(&mut d).unwrap();
    let after_st = State::parse(&after).unwrap();
    assert_eq!(after_st.current, Slot::B);
    assert_eq!(after_st.trial, Trial::Failed);
    assert_eq!(after_st.prev, 2);
    assert_eq!(after_st.default_entry(), 2);
    assert!(core::str::from_utf8(&after).unwrap().contains("DEFAULT_ENTRY=2\n"));
    // Booting the rolled-back Slot A keeps DEFAULT_ENTRY=2.
    assert_eq!(after_st.on_start(Slot::A), None);
    assert_eq!(after_st.on_healthy(Slot::A), None);

    // 3. Missing/corrupt prev slot is rejected without modifying LIMINE.CFG.
    let saved_slot_a = d.0[sys.a.0.first as usize * SECTOR..sys.a.0.first as usize * SECTOR + 4096].to_vec();
    d.0[sys.a.0.first as usize * SECTOR..sys.a.0.first as usize * SECTOR + 4096].fill(0x7E);
    sys.write_menu(&mut d, &restate(&after, &confirmed).unwrap()).unwrap();
    let before_corrupt = sys.read_menu(&mut d).unwrap();
    assert_eq!(rollback(&mut d, &sys, Some(2)).unwrap_err(), Error::Corrupt);
    assert_eq!(sys.read_menu(&mut d).unwrap(), before_corrupt);
    d.0[sys.a.0.first as usize * SECTOR..sys.a.0.first as usize * SECTOR + 4096].copy_from_slice(&saved_slot_a);

    // 4. Incompatible sexfs mark (prev slot reads format 1, /store is format 2) is rejected.
    let img_v1_old = pure_image_with_reads(None, b"kernel-v1-old");
    {
        let mut slot_a_win = Window::new(&mut d, sys.a.0.first, sys.a.0.sectors).unwrap();
        let mut src = MemDev(img_v1_old);
        let mut buf = vec![0u8; 64 * SECTOR];
        let mut done = 0u64;
        while done < src.sectors() {
            let n = (src.sectors() - done).min(64) as usize;
            src.read(done, &mut buf[..n * SECTOR]).unwrap();
            slot_a_win.write(done, &buf[..n * SECTOR]).unwrap();
            done += n as u64;
        }
    }
    let before_incompat = sys.read_menu(&mut d).unwrap();
    assert_eq!(slot_sexfs_reads(&mut d, sys.a.0).unwrap(), 1);
    assert_eq!(rollback(&mut d, &sys, None).unwrap_err(), Error::Unsupported);
    assert_eq!(sys.read_menu(&mut d).unwrap(), before_incompat);
    // Restore Slot A image with reads=2 for the anti-rollback test below.
    d.0[sys.a.0.first as usize * SECTOR..sys.a.0.first as usize * SECTOR + img_v1.len()].copy_from_slice(&img_v1);

    // 5. Anti-rollback epoch floor: update Slot B -> Slot A with security_epoch=10.
    let idx3 = index_with_epoch(&img_v3, 3, 10);
    let index3 = verify_index(&idx3, &sign(&idx3), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_b_guid, &index3, &mut MemDev(img_v3), &mut |_| {}).unwrap(), Slot::A);
    let pending_m = sys.read_menu(&mut d).unwrap();
    let pending_st = State::parse(&pending_m).unwrap();
    // Before confirmation, floor is still 5 and prev_epoch is 5, so trial rollback is still permitted.
    assert_eq!(pending_st.effective_epoch(), 5);
    assert_eq!(pending_st.candidate_epoch, 10);
    assert_eq!(pending_st.prev_epoch, 5);
    assert!(pending_st.rollback().is_ok());

    // Once Slot A is confirmed healthy, epoch latches to 10 while prev (Slot B) stays at epoch 5.
    let started3 = pending_st.on_start(Slot::A).unwrap();
    let confirmed3 = started3.on_healthy(Slot::A).unwrap();
    assert_eq!(confirmed3.effective_epoch(), 10);
    assert_eq!(confirmed3.prev_epoch, 5);
    sys.write_menu(&mut d, &restate(&pending_m, &confirmed3).unwrap()).unwrap();
    let before_anti = sys.read_menu(&mut d).unwrap();
    assert_eq!(rollback(&mut d, &sys, None).unwrap_err(), Error::Older);
    assert_eq!(sys.read_menu(&mut d).unwrap(), before_anti);
}

#[test]
fn rollback_of_a_version_raised_update_returns_to_prev_and_keeps_anti_rollback() {
    let img_v1 = pure_image_with_reads(Some("binary\nsexos.sexfs.reads=2\n"), b"kernel-v1");
    let img_v2 = pure_image_with_reads(Some("binary\nsexos.sexfs.reads=2\n"), b"kernel-v2");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(9)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(img_v1.clone()), &mut |_| {}).unwrap();
    write_sexfs_superblock(&mut d, p.store.first, 2);
    let sys = System::find(&mut d).unwrap();
    // Seed the healthy v1 metadata as this PR writes it: epoch tracks the version.
    let menu = sys.read_menu(&mut d).unwrap();
    let st_a = State { version: 1, candidate: 1, current: Slot::A, trial: Trial::None, prev: 0, once: 0, attempts: 0, epoch: 1, prev_epoch: 0, candidate_epoch: 1 };
    sys.write_menu(&mut d, &restate(&menu, &st_a).unwrap()).unwrap();

    // A normal release index has no explicit `epoch=`, so its effective epoch is its
    // version: v1 (epoch 1) -> v2 (epoch 2). The old `prev_epoch < effective_epoch()`
    // check refused this rollback even though v1 was the previous healthy slot.
    let idx_bytes = index_for(&img_v2, 2);
    let index = verify_index(&idx_bytes, &sign(&idx_bytes), &key().pk).unwrap();
    assert_eq!((index.version, index.effective_epoch()), (2, 2));
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &index, &mut MemDev(img_v2.clone()), &mut |_| {}).unwrap(), Slot::B);
    let m = sys.read_menu(&mut d).unwrap();
    let started = State::parse(&m).unwrap().on_start(Slot::B).unwrap();
    let confirmed = started.on_healthy(Slot::B).unwrap();
    assert_eq!((confirmed.trial, confirmed.version, confirmed.effective_epoch(), confirmed.prev_epoch), (Trial::None, 2, 2, 1));
    sys.write_menu(&mut d, &restate(&m, &confirmed).unwrap()).unwrap();

    // Rollback to the previous healthy slot is allowed even though version/epoch rose.
    assert_eq!(rollback(&mut d, &sys, None).unwrap(), Slot::A);
    let after = State::parse(&sys.read_menu(&mut d).unwrap()).unwrap();
    assert_eq!((after.trial, after.current, after.prev), (Trial::Failed, Slot::B, 2));
    assert_eq!(after.default_entry(), 2);
    // The high-water version/epoch stay put, so arbitrary older images are still refused.
    assert_eq!(after.effective_epoch(), 2);
    let before = sys.read_menu(&mut d).unwrap();
    let v1_bytes = index_for(&img_v1, 1);
    let v1 = verify_index(&v1_bytes, &sign(&v1_bytes), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &v1, &mut MemDev(img_v1.clone()), &mut |_| {}).unwrap_err(), Error::Older);
    // A newer version with a lower security epoch is refused too.
    let lower_bytes = index_with_epoch(&img_v1, 3, 1);
    let lower = verify_index(&lower_bytes, &sign(&lower_bytes), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &lower, &mut MemDev(img_v1), &mut |_| {}).unwrap_err(), Error::Older);
    assert_eq!(sys.read_menu(&mut d).unwrap(), before);
    // An explicit security-epoch bump (5 -> 10) is not a version-tracked rise: still refused.
    let bumped = State { version: 3, candidate: 3, epoch: 10, prev_epoch: 5, ..after };
    assert_eq!(bumped.rollback().unwrap_err(), Error::Older);
    assert!(!bumped.rollback_epoch_allows());
}

#[test]
fn early_boot_attempt_counter_reverts_default_entry_after_two_failures() {
    use crate::fat::{self, Fat};

    let make_img = |kernel_tag: &[u8]| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.write_file(
            &mut img,
            "/LIMINE.CFG",
            b"TIMEOUT=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n",
        )
        .unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", kernel_tag).unwrap();
        img.0
    };
    let img_v1 = make_img(b"kernel-v1");
    let img_v2 = make_img(b"kernel-v2");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(77)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(img_v1), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();

    let idx = index_for(&img_v2, 2);
    let index = verify_index(&idx, &sign(&idx), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &index, &mut MemDev(img_v2), &mut |_| {}).unwrap(), Slot::B);

    let st = State::parse(&sys.read_menu(&mut d).unwrap()).unwrap();
    assert_eq!((st.trial, st.attempts, st.default_entry()), (Trial::Pending, 2, 1));

    // Live USB / zero GUID never mutates internal disk counter.
    assert_eq!(tick_early_boot(&mut d, Guid([0; 16])).unwrap(), None);

    // Pre-Files boot #1 in Slot B fails before Files starts: attempts 2 -> 1, DEFAULT_ENTRY stays 1.
    let after1 = tick_early_boot(&mut d, p.slot_b_guid).unwrap().unwrap();
    assert_eq!((after1.attempts, after1.default_entry()), (1, 1));

    // Pre-Files boot #2 in Slot B fails before Files starts: attempts 1 -> 0, DEFAULT_ENTRY -> prev (2)!
    let after2 = tick_early_boot(&mut d, p.slot_b_guid).unwrap().unwrap();
    assert_eq!((after2.attempts, after2.default_entry()), (0, 2));
    let raw_menu = sys.read_menu(&mut d).unwrap();
    assert!(core::str::from_utf8(&raw_menu).unwrap().contains("DEFAULT_ENTRY=2\n"));

    // Boot #3 automatically starts Slot A ("SexOS previous system"); Files marks trial Failed.
    let failed = State::parse(&raw_menu).unwrap().on_start(Slot::A).unwrap();
    assert_eq!((failed.trial, failed.default_entry()), (Trial::Failed, 2));
}

#[test]
fn bundle_consistency_rejects_missing_programs_and_corrupt_nvgsp() {
    use crate::fat::{self, Fat};

    let make_img = |cfg: &str, with_record: bool| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.mkdir_p(&mut img, "/programs").unwrap();
        f.write_file(&mut img, "/LIMINE.CFG", cfg.as_bytes()).unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", b"kernel-v1").unwrap();
        if with_record {
            f.write_file(&mut img, "/programs/record", b"recorder-elf").unwrap();
        }
        img.0
    };
    let good_cfg = "TIMEOUT=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n    MODULE_PATH=boot:///programs/record\n";
    let v1 = make_img(good_cfg, true);
    let broken_rec = make_img(good_cfg, false);

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(88)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(v1.clone()), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();

    // Missing /programs/record referenced in limine.cfg is rejected.
    let idx_bad = index_for(&broken_rec, 2);
    let index_bad = verify_index(&idx_bad, &sign(&idx_bad), &key().pk).unwrap();
    assert_eq!(
        apply(&mut d, &sys, p.slot_a_guid, &index_bad, &mut MemDev(broken_rec), &mut |_| {}).unwrap_err(),
        Error::BundleInconsistent
    );

    // Corrupt /EFI/SEXOS/NVGSP.PAK on ESP is rejected during staging.
    {
        let mut esp = Window::new(&mut d, sys.esp.first, sys.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.mkdir_p(&mut esp, "/EFI/SEXOS").unwrap();
        f.write_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK", b"BADMAGI\x00\x01\x00\x00\x00\x00\x00\x00\x00").unwrap();
    }
    let idx_good = index_for(&v1, 2);
    let index_good = verify_index(&idx_good, &sign(&idx_good), &key().pk).unwrap();
    assert_eq!(
        apply(&mut d, &sys, p.slot_a_guid, &index_good, &mut MemDev(v1.clone()), &mut |_| {}).unwrap_err(),
        Error::BundleInconsistent
    );

    // Valid SEXNVFW pack passes.
    {
        let mut esp = Window::new(&mut d, sys.esp.first, sys.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.write_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK", b"SEXNVFW\x00\x01\x00\x00\x00\x00\x00\x00\x00").unwrap();
    }
    assert_eq!(
        apply(&mut d, &sys, p.slot_a_guid, &index_good, &mut MemDev(v1), &mut |_| {}).unwrap(),
        Slot::B
    );
}

#[cfg(feature = "hybrid-ota")]
#[test]
fn delta_plan_staging_base_mismatch_fallback_and_quorum_m_of_n() {
    use crate::fat::{self, Fat};
    use patchwork::hybrid_ota::RootDelegation;
    use patchwork::ota_delta_server::{DeltaChunkPlan, OtaChannel};
    use sex_crypt::hybrid::{blake3_hash, sha384, HybridSignKey, RootSignKey};

    let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    let make_img = |kernel_tag: &[u8]| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.write_file(
            &mut img,
            "/LIMINE.CFG",
            b"TIMEOUT=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n",
        )
        .unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", kernel_tag).unwrap();
        img.0
    };
    let v1 = make_img(b"kernel-v1-delta");
    let v2 = make_img(b"kernel-v2-delta");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(99)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(v1.clone()), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();

    // Build delta plan v1 -> v2 and roundtrip via binary wire format.
    let plan = DeltaChunkPlan::from_images(&v1, &v2, 4096);
    let wire = plan.to_bytes();
    let decoded_plan = DeltaChunkPlan::from_bytes(&wire).unwrap();

    // Build M=2-of-N=3 root-delegated index.
    let root = RootSignKey::from_seeds([11; 32], [12; 32], [13; 32], [14; 32]);
    let rel1 = HybridSignKey::from_seeds([21; 32], [22; 32]);
    let rel2 = HybridSignKey::from_seeds([23; 32], [24; 32]);
    let rel3 = HybridSignKey::from_seeds([25; 32], [26; 32]);

    let del1 = RootDelegation::issue(&root, "rel-a", OtaChannel::Stable, 1, 50, rel1.verifying_key()).unwrap();
    let del2 = RootDelegation::issue(&root, "rel-b", OtaChannel::Stable, 1, 50, rel2.verifying_key()).unwrap();
    let _del3 = RootDelegation::issue(&root, "rel-c", OtaChannel::Stable, 1, 50, rel3.verifying_key()).unwrap();

    let index_txt = format!(
        "version=2\nepoch=10\nchannel=stable\nthreshold=2\nimage=sexos-boot.img\nsha256={}\nsha384={}\nblake3={}\nbytes={}\ndelta_plan_sha256={}\n",
        hex(&Sha256::digest(&v2)),
        hex(&sha384(&v2)),
        hex(&blake3_hash(&v2)),
        v2.len(),
        hex(&decoded_plan.canonical_digest())
    );
    let s1 = rel1.sign(HYBRID_INDEX_DOMAIN, index_txt.as_bytes()).unwrap();
    let s2 = rel2.sign(HYBRID_INDEX_DOMAIN, index_txt.as_bytes()).unwrap();

    // 1-of-2 quorum fails.
    let q1_txt = format!(
        "threshold=2\nchannel=stable\nsigner=rel-a {} 1 50 {} {}\n",
        hex(&s1.to_bytes()),
        hex(&del1.release_vk.to_bytes()),
        hex(&del1.root_signature.to_bytes()),
    );
    let q1 = QuorumManifest::parse(q1_txt.as_bytes()).unwrap();
    assert!(verify_quorum_index(
        index_txt.as_bytes(),
        &q1,
        2,
        Some("stable"),
        Some(&root.verifying_key().to_bytes()),
        &[],
        &[],
    )
    .is_err());

    // 2-of-2 quorum passes.
    let q2_txt = format!(
        "threshold=2\nchannel=stable\nsigner=rel-a {} 1 50 {} {}\nsigner=rel-b {} 1 50 {} {}\n",
        hex(&s1.to_bytes()),
        hex(&del1.release_vk.to_bytes()),
        hex(&del1.root_signature.to_bytes()),
        hex(&s2.to_bytes()),
        hex(&del2.release_vk.to_bytes()),
        hex(&del2.root_signature.to_bytes()),
    );
    let q2 = QuorumManifest::parse(q2_txt.as_bytes()).unwrap();
    let (parsed_idx, signers) = verify_quorum_index(
        index_txt.as_bytes(),
        &q2,
        2,
        Some("stable"),
        Some(&root.verifying_key().to_bytes()),
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(signers, vec!["rel-a", "rel-b"]);

    // Revoking rel-b refuses the quorum manifest.
    assert!(verify_quorum_index(
        index_txt.as_bytes(),
        &q2,
        2,
        Some("stable"),
        Some(&root.verifying_key().to_bytes()),
        &[],
        &["rel-b"],
    )
    .is_err());

    // Delta apply from matching Slot A succeeds and stages into Slot B.
    assert_eq!(
        apply_delta_plan(&mut d, &sys, p.slot_a_guid, &parsed_idx, &decoded_plan, &mut |_| {}).unwrap(),
        Slot::B
    );
    let b_off = sys.b.0.first as usize * SECTOR;
    assert_eq!(&d.0[b_off..b_off + v2.len()], &v2[..]);

    // Corrupting a byte of Slot A causes DeltaBaseMismatch so caller safely falls back to full image.
    let a_off = sys.a.0.first as usize * SECTOR;
    d.0[a_off + 4096] ^= 0xFF;
    // Reset menu to healthy Slot A first so Pending doesn't short-circuit.
    let menu = sys.read_menu(&mut d).unwrap();
    let st_healthy = State { version: 1, candidate: 1, current: Slot::A, trial: Trial::None, prev: 2, once: 0, attempts: 0, epoch: 1, prev_epoch: 0, candidate_epoch: 1 };
    sys.write_menu(&mut d, &restate(&menu, &st_healthy).unwrap()).unwrap();
    assert_eq!(
        apply_delta_plan(&mut d, &sys, p.slot_a_guid, &parsed_idx, &decoded_plan, &mut |_| {}).unwrap_err(),
        Error::DeltaBaseMismatch
    );
}

#[cfg(feature = "hybrid-ota")]
#[test]
fn same_epoch_version_bump_succeeds_in_full_and_delta() {
    use crate::fat::{self, Fat};
    use patchwork::ota_delta_server::DeltaChunkPlan;

    let make_img = |tag: &[u8]| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.write_file(
            &mut img,
            "/LIMINE.CFG",
            b"TIMEOUT=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n",
        )
        .unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", tag).unwrap();
        img.0
    };
    let v1 = make_img(b"kernel-v1");
    let v2 = make_img(b"kernel-v2");
    let v3 = make_img(b"kernel-v3");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(101)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(v1.clone()), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();

    // Bump epoch to 5 on the running v1 state, then offer v2 with epoch=5 (equal to running epoch).
    let menu = sys.read_menu(&mut d).unwrap();
    let st_e5 = State { version: 1, candidate: 1, current: Slot::A, trial: Trial::None, prev: 2, once: 0, attempts: 0, epoch: 5, prev_epoch: 0, candidate_epoch: 5 };
    sys.write_menu(&mut d, &restate(&menu, &st_e5).unwrap()).unwrap();

    let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    let idx_v2_txt = format!(
        "version=2\nepoch=5\nimage=sexos-boot.img\nsha256={}\nbytes={}\n",
        hex(&Sha256::digest(&v2)),
        v2.len()
    );
    let idx_v2 = Index::parse(idx_v2_txt.as_bytes()).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &idx_v2, &mut MemDev(v2.clone()), &mut |_| {}).unwrap(), Slot::B);

    // Promote Slot B healthy (version=2, epoch=5), then offer delta v2->v3 also at epoch=5.
    let menu_b = sys.read_menu(&mut d).unwrap();
    let st_b = State { version: 2, candidate: 2, current: Slot::B, trial: Trial::None, prev: 2, once: 0, attempts: 0, epoch: 5, prev_epoch: 5, candidate_epoch: 5 };
    sys.write_menu(&mut d, &restate(&menu_b, &st_b).unwrap()).unwrap();

    let plan = DeltaChunkPlan::from_images(&v2, &v3, 4096);
    let idx_v3_txt = format!(
        "version=3\nepoch=5\nimage=sexos-boot.img\nsha256={}\nbytes={}\ndelta_plan_sha256={}\n",
        hex(&Sha256::digest(&v3)),
        v3.len(),
        hex(&plan.canonical_digest())
    );
    let idx_v3 = Index::parse(idx_v3_txt.as_bytes()).unwrap();
    assert_eq!(apply_delta_plan(&mut d, &sys, p.slot_b_guid, &idx_v3, &plan, &mut |_| {}).unwrap(), Slot::A);
}

#[cfg(feature = "hybrid-ota")]
#[test]
fn channel_omitted_and_revoked_keys_rejected_across_all_verifiers() {
    use patchwork::hybrid_ota::RootDelegation;
    use patchwork::ota_delta_server::OtaChannel;
    use sex_crypt::hybrid::{blake3_hash, sha384, HybridSignKey, RootSignKey};

    let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    let dummy = vec![0x11u8; 4096];
    let idx_no_ch = format!(
        "version=9\nepoch=9\nimage=sexos-boot.img\nsha256={}\nsha384={}\nblake3={}\nbytes={}\n",
        hex(&Sha256::digest(&dummy)),
        hex(&sha384(&dummy)),
        hex(&blake3_hash(&dummy)),
        dummy.len()
    );
    let idx_with_ch = format!("{idx_no_ch}channel=stable\n");

    // 1. Legacy Ed25519
    let ed = key();
    let ed_pk: [u8; 32] = *ed.pk;
    let ed_fp = {
        let h: [u8; 32] = Sha256::digest(&ed_pk).into();
        hex(&h)
    };
    let ed_sig_no_ch = sign(idx_no_ch.as_bytes());
    let ed_sig_ch = sign(idx_with_ch.as_bytes());
    assert_eq!(
        verify_index_checked(idx_no_ch.as_bytes(), &ed_sig_no_ch, &ed_pk, Some("stable"), &[]).unwrap_err(),
        Error::BadSignature
    );
    assert_eq!(
        verify_index_checked(idx_with_ch.as_bytes(), &ed_sig_ch, &ed_pk, Some("stable"), &[ed_fp.as_str()]).unwrap_err(),
        Error::BadSignature
    );
    assert!(verify_index_checked(idx_with_ch.as_bytes(), &ed_sig_ch, &ed_pk, Some("stable"), &[]).is_ok());

    // 2. Hybrid direct
    let hk = HybridSignKey::from_seeds([31; 32], [32; 32]);
    let hk_vk = hk.verifying_key().to_bytes();
    let hk_fp = format!("sha256:{}", hex(&Sha256::digest(&hk_vk)));
    let hs_no_ch = hk.sign(HYBRID_INDEX_DOMAIN, idx_no_ch.as_bytes()).unwrap().to_bytes();
    let hs_ch = hk.sign(HYBRID_INDEX_DOMAIN, idx_with_ch.as_bytes()).unwrap().to_bytes();
    assert_eq!(
        verify_hybrid_index_checked(idx_no_ch.as_bytes(), &hs_no_ch, &hk_vk, Some("stable"), &[]).unwrap_err(),
        Error::BadSignature
    );
    assert_eq!(
        verify_hybrid_index_checked(idx_with_ch.as_bytes(), &hs_ch, &hk_vk, Some("stable"), &[hk_fp.as_str()]).unwrap_err(),
        Error::BadSignature
    );
    assert!(verify_hybrid_index_checked(idx_with_ch.as_bytes(), &hs_ch, &hk_vk, Some("stable"), &[]).is_ok());

    // 3. Root-delegated
    let root = RootSignKey::from_seeds([41; 32], [42; 32], [43; 32], [44; 32]);
    let root_vk = root.verifying_key().to_bytes();
    let del_sig = root.sign(ROOT_DELEGATION_DOMAIN, &hk_vk).unwrap().to_bytes();
    assert_eq!(
        verify_root_delegated_index_checked(idx_no_ch.as_bytes(), &hs_no_ch, &hk_vk, &del_sig, &root_vk, Some("stable"), &[]).unwrap_err(),
        Error::BadSignature
    );
    assert_eq!(
        verify_root_delegated_index_checked(idx_with_ch.as_bytes(), &hs_ch, &hk_vk, &del_sig, &root_vk, Some("stable"), &[hk_fp.as_str()]).unwrap_err(),
        Error::BadSignature
    );
    assert!(verify_root_delegated_index_checked(idx_with_ch.as_bytes(), &hs_ch, &hk_vk, &del_sig, &root_vk, Some("stable"), &[]).is_ok());

    // 4. Quorum manifest omitting channel fails, and revoked signer id fails.
    let del = RootDelegation::issue(&root, "rel-revoked", OtaChannel::Stable, 1, 50, hk.verifying_key()).unwrap();
    let q_no_ch = QuorumManifest::parse(
        format!("threshold=1\nsigner=rel-revoked {}\n", hex(&hs_no_ch)).as_bytes()
    ).unwrap();
    assert_eq!(
        verify_quorum_index(idx_no_ch.as_bytes(), &q_no_ch, 1, Some("stable"), None, &[("rel-revoked", &hk_vk)], &[]).unwrap_err(),
        Error::BadSignature
    );
    let q_del = QuorumManifest::parse(
        format!(
            "threshold=1\nchannel=stable\nsigner=rel-revoked {} 1 50 {} {}\n",
            hex(&hs_ch),
            hex(&del.release_vk.to_bytes()),
            hex(&del.root_signature.to_bytes())
        ).as_bytes()
    ).unwrap();
    assert_eq!(
        verify_quorum_index(idx_with_ch.as_bytes(), &q_del, 1, Some("stable"), Some(&root_vk), &[], &["rel-revoked"]).unwrap_err(),
        Error::BadSignature
    );
    assert!(verify_quorum_index(idx_with_ch.as_bytes(), &q_del, 1, Some("stable"), Some(&root_vk), &[], &[]).is_ok());
}

#[cfg(feature = "hybrid-ota")]
#[test]
fn failed_update_leaves_existing_esp_nvgsp_untouched_while_success_commits() {
    use crate::fat::{self, Fat};
    use patchwork::ota_delta_server::DeltaChunkPlan;

    let make_img = |tag: &[u8]| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.write_file(
            &mut img,
            "/LIMINE.CFG",
            b"TIMEOUT=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n    MODULE_PATH=boot:///EFI/SEXOS/NVGSP.PAK\n",
        )
        .unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", tag).unwrap();
        img.0
    };
    let v1 = make_img(b"kernel-nv-v1");
    let v2 = make_img(b"kernel-nv-v2");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(102)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(v1.clone()), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();

    let old_nv = b"SEXNVFW\x00OLD_NVGSP_PACK".to_vec();
    let new_nv = b"SEXNVFW\x00NEW_NVGSP_PACK".to_vec();
    {
        let mut esp = Window::new(&mut d, sys.esp.first, sys.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.mkdir_p(&mut esp, "/EFI/SEXOS").unwrap();
        f.write_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK", &old_nv).unwrap();
    }

    let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    let plan = DeltaChunkPlan::from_images(&v1, &v2, 4096);
    let idx_txt = format!(
        "version=2\nepoch=2\nimage=sexos-boot.img\nsha256={}\nbytes={}\ndelta_plan_sha256={}\nnvgsp_sha256={}\nnvgsp_bytes={}\n",
        hex(&Sha256::digest(&v2)),
        v2.len(),
        hex(&plan.canonical_digest()),
        hex(&Sha256::digest(&new_nv)),
        new_nv.len()
    );
    let idx = Index::parse(idx_txt.as_bytes()).unwrap();

    // Inject a failure during post_verify (or DeltaBaseMismatch) — before_menu MUST NOT run, so ESP keeps old_nv.
    let mut fail_post = |_dev: &mut MemDev<Vec<u8>>, _lba: u64, _bytes: u64| -> Result<(), Error> {
        Err(Error::BundleInconsistent)
    };
    let mut write_new_nv = |dev: &mut MemDev<Vec<u8>>, s: &System| -> Result<(), Error> {
        let mut esp = Window::new(dev, s.esp.first, s.esp.sectors)?;
        let f = Fat::open(&mut esp)?;
        f.write_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK", &new_nv).map(|_| ())
    };
    assert_eq!(
        apply_delta_plan_with_hooks(
            &mut d,
            &sys,
            p.slot_a_guid,
            &idx,
            &plan,
            &mut |_| {},
            true,
            &mut fail_post,
            &mut write_new_nv,
        )
        .unwrap_err(),
        Error::BundleInconsistent
    );
    {
        let mut esp = Window::new(&mut d, sys.esp.first, sys.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        assert_eq!(f.read_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK").unwrap(), old_nv);
    }

    // With valid post_verify, before_menu commits new_nv onto ESP right before LIMINE.CFG update.
    assert_eq!(
        apply_delta_plan_with_hooks(
            &mut d,
            &sys,
            p.slot_a_guid,
            &idx,
            &plan,
            &mut |_| {},
            true,
            &mut |_, _, _| Ok(()),
            &mut write_new_nv,
        )
        .unwrap(),
        Slot::B
    );
    {
        let mut esp = Window::new(&mut d, sys.esp.first, sys.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        assert_eq!(f.read_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK").unwrap(), new_nv);
    }
}

#[test]
fn legacy_slot_metadata_without_epoch_or_attempts_stays_healthy_untouched() {
    use crate::fat::{self, Fat};
    use crate::gpt::TYPE_SEXOS_DATA;

    // 1. Unit checks across all legacy Trial states predating `epoch=` and `attempts=`.
    for legacy_trial in ["none", "pending", "started", "failed"] {
        let menu = format!(
            "{MENU_MARK}\n# sexos-state version=7 candidate=8 current=b trial={legacy_trial} prev=3\nDEFAULT_ENTRY=1\n:SexOS\n    PROTOCOL=limine\n"
        );
        let (st, is_legacy) = State::parse_with_legacy(menu.as_bytes()).unwrap();
        assert!(is_legacy, "expected legacy flag for trial={legacy_trial}");
        // The trial is kept exactly as the older updater wrote it (x17 v523: forcing `none`
        // left an update installed by master never tried and never promoted).
        assert_eq!(st.trial.word(), legacy_trial, "legacy trial={legacy_trial} must be kept");
        assert_eq!(st.attempts, 0);
        assert_eq!(st.epoch, 7);
        // No pre-Files attempt is ever counted for a legacy header.
        assert_eq!(st.on_early_boot(Slot::B), None);
    }
    // A legacy pending trial starts and is promoted like any other once Files starts in it.
    let legacy_pending = State::parse(
        format!("{MENU_MARK}\n# sexos-state version=522 candidate=523 current=b trial=pending prev=3\nDEFAULT_ENTRY=1\n").as_bytes(),
    ).unwrap();
    let started = legacy_pending.on_start(Slot::B).unwrap();
    assert_eq!(started.trial, Trial::Started);
    assert_eq!(started.default_entry(), 3);
    let healthy = started.on_healthy(Slot::B).unwrap();
    assert_eq!(healthy.trial, Trial::None);
    assert_eq!(healthy.version, 523);
    assert_eq!(healthy.default_entry(), 1);
    // Its next write carries `attempts=` and `epoch=`, so it is never legacy again.
    let (_, again_legacy) = State::parse_with_legacy(format!("{MENU_MARK}\n{}", started.line()).as_bytes()).unwrap();
    assert!(!again_legacy);

    // State written by THIS state machine with Trial::Started / Trial::Failed includes `attempts=0`
    // so it is NOT misclassified as pre-state-machine legacy metadata.
    let active_started = State {
        version: 7,
        candidate: 8,
        current: Slot::B,
        trial: Trial::Started,
        prev: 3,
        once: 0,
        attempts: 0,
        epoch: 7,
        candidate_epoch: 8,
        prev_epoch: 0,
    };
    let line = format!("{MENU_MARK}\n{}DEFAULT_ENTRY=3\n", active_started.line());
    let (parsed_started, is_legacy) = State::parse_with_legacy(line.as_bytes()).unwrap();
    assert!(!is_legacy);
    assert_eq!(parsed_started, active_started);

    // 2. Realistic GPT disk (ESP + Slot A + Slot B + /store) with legacy `trial=pending` (no epoch, no attempts).
    let make_img = |tag: &[u8]| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.write_file(&mut img, "/LIMINE.CFG", b"TIMEOUT=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n").unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", tag).unwrap();
        img.0
    };
    let v1 = make_img(b"legacy-v1");
    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(111)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(v1), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();
    assert!(Gpt::read(&mut d).unwrap().find_type(TYPE_SEXOS_DATA).next().is_some());

    // Overwrite LIMINE.CFG in place with legacy pre-state-machine metadata (no epoch, no attempts).
    let legacy_menu = install::pad_to(
        format!(
            "{MENU_MARK}\n# sexos-state version=7 candidate=8 current=b trial=pending prev=2\nDEFAULT_ENTRY=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=guid://{}/KERNEL\n:SexOS previous system\n    PROTOCOL=limine\n    KERNEL_PATH=guid://{}/KERNEL\n",
            core::str::from_utf8(&p.slot_b_guid.text()).unwrap(),
            core::str::from_utf8(&p.slot_a_guid.text()).unwrap(),
        ).into_bytes(),
        MENU_BYTES,
    ).unwrap();
    sys.write_menu_in_place(&mut d, &legacy_menu).unwrap();

    let disk_before = d.0.clone();
    let mut facts = [0u8; 96];
    facts[16..32].copy_from_slice(&p.slot_b_guid.0);
    let report = tick_early_boot_on_system(&mut d, &sys, &facts);
    assert_eq!(report.status, EarlyBootStatus::Unchanged);
    assert!(report.legacy_metadata);
    assert!(!report.changed);
    let st = report.state.unwrap();
    assert_eq!(st.trial, Trial::Pending);
    assert_eq!(st.attempts, 0);
    assert_eq!(d.0, disk_before, "legacy upgraded disk must remain byte-for-byte untouched");
}

#[test]
fn tether_missing_never_consumes_attempts_or_leaves_neither_slot_bootable() {
    // 1. Non-trial boot without Tether: 10 boots consume 0 attempts, default stays 1.
    let healthy = State { version: 5, candidate: 5, current: Slot::A, trial: Trial::None, prev: 2, once: 0, attempts: 0, epoch: 5, candidate_epoch: 0, prev_epoch: 0 };
    for _ in 0..10 {
        assert_eq!(healthy.on_early_boot(Slot::A), None);
        assert_eq!(healthy.on_start(Slot::A), None);
        assert_eq!(healthy.default_entry(), 1);
    }

    // 2. Single-slot layout (prev == 0): missing Tether must NEVER burn attempts or fail sole slot.
    let no_prev = State { version: 1, candidate: 2, current: Slot::A, trial: Trial::Pending, prev: 0, once: 0, attempts: 2, epoch: 1, candidate_epoch: 0, prev_epoch: 0 };
    assert_eq!(no_prev.on_early_boot(Slot::A), None);
    assert_eq!(no_prev.on_unreadable(Slot::A), None);
    assert_eq!(no_prev.default_entry(), 1);

    // 3. A/B trial where sexfiles starts (`Trial::Started`) and Tether never starts:
    //    Next reboot boots `prev` (Slot A), marks `Trial::Failed`, and subsequent boots
    //    without Tether NEVER consume attempts and keep Slot A healthy & bootable.
    let staged = State { version: 5, candidate: 6, current: Slot::B, trial: Trial::Pending, prev: 2, once: 0, attempts: DEFAULT_EARLY_ATTEMPTS, epoch: 5, candidate_epoch: 0, prev_epoch: 0 };
    let e1 = staged.on_early_boot(Slot::B).unwrap();
    assert_eq!((e1.attempts, e1.default_entry()), (1, 1));
    let started = e1.on_start(Slot::B).unwrap();
    assert_eq!((started.trial, started.attempts, started.default_entry()), (Trial::Started, 0, 2));

    // Reboot without Tether -> lands on Slot A (prev=2):
    let failed = started.on_start(Slot::A).unwrap();
    assert_eq!((failed.trial, failed.attempts, failed.default_entry()), (Trial::Failed, 0, 2));
    for _ in 0..10 {
        assert_eq!(failed.on_early_boot(Slot::A), None);
        assert_eq!(failed.on_start(Slot::A), None);
        assert_eq!(failed.default_entry(), 2);
    }
    #[cfg(feature = "hybrid-ota")]
    {
        use patchwork::ota_delta_server::{BootSlot, SlotState};
        let health = failed.to_slot_health([0u8; 32]);
        assert_eq!(health.active_slot(), BootSlot::SlotA);
        assert_eq!(health.slot_meta(BootSlot::SlotA).state, SlotState::Healthy);
        assert_eq!(health.slot_meta(BootSlot::SlotB).state, SlotState::Unbootable);
    }

    // 4. Explicit Tether confirm (`confirm_boot_healthy`) promotes an active trial cleanly.
    let confirmed = started.confirm_boot_healthy(Slot::B, 9).unwrap();
    assert_eq!((confirmed.trial, confirmed.version, confirmed.epoch, confirmed.default_entry()), (Trial::None, 6, 9, 1));
    assert_eq!(confirmed.confirm_boot_healthy(Slot::B, 9), None);
}

#[test]
fn early_boot_never_mutates_store_or_esp_payloads_on_x17_layout() {
    use crate::fat::{self, Fat};
    use crate::gpt::TYPE_SEXOS_DATA;

    struct GuardedDev<'a> {
        inner: &'a mut MemDev<Vec<u8>>,
        menu_first: u64,
        menu_sectors: u64,
        store_first: u64,
        store_sectors: u64,
        writes: Vec<(u64, usize)>,
    }
    impl BlockDev for GuardedDev<'_> {
        fn sectors(&self) -> u64 { self.inner.sectors() }
        fn read(&mut self, lba: u64, out: &mut [u8]) -> Result<(), Error> { self.inner.read(lba, out) }
        fn write(&mut self, lba: u64, data: &[u8]) -> Result<(), Error> {
            let secs = (data.len() / SECTOR) as u64;
            assert!(data.len() % SECTOR == 0 && secs > 0);
            assert!(lba >= self.menu_first && lba + secs <= self.menu_first + self.menu_sectors,
                "early-boot write escaped LIMINE.CFG extent: lba={lba} secs={secs} allowed={}..{}",
                self.menu_first, self.menu_first + self.menu_sectors);
            assert!(lba + secs <= self.store_first || lba >= self.store_first + self.store_sectors,
                "early-boot write overlapped /store!");
            self.writes.push((lba, data.len()));
            self.inner.write(lba, data)
        }
    }

    let make_img = |tag: &[u8]| -> Vec<u8> {
        let mut img = MemDev(vec![0u8; 40 << 20]);
        fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
        let f = Fat::open(&mut img).unwrap();
        f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
        f.write_file(&mut img, "/LIMINE.CFG", b"TIMEOUT=1\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n    MODULE_PATH=boot:///EFI/SEXOS/NVGSP.PAK\n").unwrap();
        f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &[0x5Au8; 4096]).unwrap();
        f.write_file(&mut img, "/KERNEL", tag).unwrap();
        img.0
    };
    let v1 = make_img(b"x17-v1");
    let v2 = make_img(b"x17-v2");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(123)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(v1), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();
    let gpt = Gpt::read(&mut d).unwrap();
    let store_part = gpt.find_type(TYPE_SEXOS_DATA).next().unwrap();
    let (store_first, store_sectors) = (store_part.first(), store_part.sectors());

    // Populate /EFI/SEXOS/NVGSP.PAK and /store sentinel bytes.
    let nv_payload = b"SEXNVFW\x00X17_FIRMWARE_PAYLOAD".to_vec();
    {
        let mut esp = Window::new(&mut d, sys.esp.first, sys.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.mkdir_p(&mut esp, "/EFI/SEXOS").unwrap();
        f.write_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK", &nv_payload).unwrap();
    }
    let store_sentinel = vec![0xD5u8; 8192];
    d.write(store_first + 64, &store_sentinel).unwrap();

    // Stage v2 into Slot B.
    let idx = index_for(&v2, 2);
    let index = verify_index(&idx, &sign(&idx), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &index, &mut MemDev(v2), &mut |_| {}).unwrap(), Slot::B);

    let esp_before = d.0[sys.esp.first as usize * SECTOR..(sys.esp.first + sys.esp.sectors) as usize * SECTOR].to_vec();
    let slot_a_before = d.0[sys.a.0.first as usize * SECTOR..(sys.a.0.first + sys.a.0.sectors) as usize * SECTOR].to_vec();
    let slot_b_before = d.0[sys.b.0.first as usize * SECTOR..(sys.b.0.first + sys.b.0.sectors) as usize * SECTOR].to_vec();
    let store_before = d.0[store_first as usize * SECTOR..(store_first + 128) as usize * SECTOR].to_vec();

    let mut facts = [0u8; 96];
    facts[16..32].copy_from_slice(&p.slot_b_guid.0);

    {
        let mut guarded = GuardedDev {
            inner: &mut d,
            menu_first: sys.menu.first_lba,
            menu_sectors: sys.menu.sectors,
            store_first,
            store_sectors,
            writes: Vec::new(),
        };
        let r1 = tick_early_boot_on_system(&mut guarded, &sys, &facts);
        assert_eq!(r1.status, EarlyBootStatus::Updated);
        assert_eq!(r1.state.unwrap().attempts, 1);
        assert_eq!(r1.state.unwrap().default_entry(), 1);
        let r2 = tick_early_boot_on_system(&mut guarded, &sys, &facts);
        assert_eq!(r2.status, EarlyBootStatus::Updated);
        assert_eq!(r2.state.unwrap().attempts, 0);
        assert_eq!(r2.state.unwrap().default_entry(), 2);
        assert_eq!(guarded.writes.len(), 2);
    }

    // Verify ESP payloads, slots A/B, and /store are completely untouched; only LIMINE.CFG extent changed.
    assert_eq!(&d.0[slot_a_before.len() * 0 + sys.a.0.first as usize * SECTOR..(sys.a.0.first + sys.a.0.sectors) as usize * SECTOR], &slot_a_before[..]);
    assert_eq!(&d.0[sys.b.0.first as usize * SECTOR..(sys.b.0.first + sys.b.0.sectors) as usize * SECTOR], &slot_b_before[..]);
    assert_eq!(&d.0[store_first as usize * SECTOR..(store_first + 128) as usize * SECTOR], &store_before[..]);
    let mut esp = Window::new(&mut d, sys.esp.first, sys.esp.sectors).unwrap();
    let f = Fat::open(&mut esp).unwrap();
    assert_eq!(f.read_file(&mut esp, "/EFI/SEXOS/NVGSP.PAK").unwrap(), nv_payload);
    assert_eq!(f.read_file(&mut esp, "/EFI/BOOT/BOOTX64.EFI").unwrap(), vec![0x5Au8; 4096]);
    let _ = esp_before;
}

/// Round 0 of megawave 6 (#1557): twenty updates in a row on one disk, each ending in a
/// different way (healthy, two crashes before Files, data disk unreadable, Tether never
/// confirms). After every cycle the machine must start a slot that holds a whole, known
/// image, the recorded version must be the last healthy one, and nothing outside the
/// standby slot and the boot menu may change.
#[test]
fn twenty_updates_and_rollbacks_never_strand_the_machine() {
    if !tool("sgdisk") || !tool("mformat") { return; }
    let dir = scratch("update-20x");
    let base = image(&dir);
    let (path, _, _) = windows_disk(&dir);
    let mut d = MemDev(std::fs::read(&path).unwrap());
    let mut p = install::plan(&mut d, Mode::FreeSpace(None), &seeds(20)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(base.clone()), &mut |_| {}).unwrap();
    let sys = System::find(&mut d).unwrap();
    let guid = |s: Slot| if s == Slot::A { p.slot_a_guid } else { p.slot_b_guid };
    let ext = |s: Slot| if s == Slot::A { sys.a.0 } else { sys.b.0 };
    let span = |first: u64, sectors: u64| (first as usize * SECTOR)..((first + sectors) as usize * SECTOR);
    let at = base.windows(12).position(|w| w == b"kernel bytes").unwrap();
    let tagged = |n: u64| { let mut i = base.clone(); i[at..at + 12].copy_from_slice(format!("kernel {n:05}").as_bytes()); i };
    // Bytes that must never change: everything but the two slots and the boot menu file.
    // Compared range by range against one snapshot, so a 2 GiB disk is never copied twice.
    let mut holes = vec![span(sys.a.0.first, sys.a.0.sectors), span(sys.b.0.first, sys.b.0.sectors), span(sys.menu.first_lba, sys.menu.sectors)];
    holes.sort_by_key(|r| r.start);
    let same_outside = |now: &[u8], snap: &[u8]| -> bool {
        let mut from = 0usize;
        for h in &holes {
            if now[from..h.start] != snap[from..h.start] { return false; }
            from = h.end;
        }
        now[from..] == snap[from..]
    };
    let state = |d: &mut MemDev<Vec<u8>>| State::parse(&sys.read_menu(d).unwrap()).unwrap();
    let put = |d: &mut MemDev<Vec<u8>>, st: &State| {
        let m = sys.read_menu(d).unwrap();
        sys.write_menu(d, &restate(&m, st).unwrap()).unwrap();
    };
    // Which slot Limine starts: entry 1 is the current system, entry 2 the previous one.
    let boots = |st: &State| if st.default_entry() == 1 { st.current } else { st.current.other() };
    // The early-boot tick, run the way sexdrive runs it, may only rewrite the menu.
    let early = |d: &mut MemDev<Vec<u8>>, snap: &[u8], slot: Slot| {
        let head = |d: &MemDev<Vec<u8>>, s: Slot| d.0[span(ext(s).first, 2048)].to_vec();
        let (sa, sb) = (head(d, Slot::A), head(d, Slot::B));
        let mut facts = [0u8; 96];
        facts[16..32].copy_from_slice(&guid(slot).0);
        let r = tick_early_boot_on_system(d, &sys, &facts);
        assert!(!matches!(r.status, EarlyBootStatus::MenuError | EarlyBootStatus::NotInstalledSlot), "{:?}", r.status);
        assert!(same_outside(&d.0, snap) && head(d, Slot::A) == sa && head(d, Slot::B) == sb, "early boot wrote outside the menu");
    };

    let mut running = Slot::A;
    let mut healthy_version = 0u64;
    let mut holds: [u64; 2] = [0, 0]; // image tag per slot, A then B
    let idx_of = |s: Slot| if s == Slot::A { 0 } else { 1 };
    let fixed = d.0.clone();
    for cycle in 0..20u64 {
        let version = 10 + cycle;
        let img = tagged(version);
        let idx = index_for(&img, version);
        let index = verify_index(&idx, &sign(&idx), &key().pk).unwrap();
        let target = apply(&mut d, &sys, guid(running), &index, &mut MemDev(img.clone()), &mut |_| {}).unwrap();
        assert_eq!(target, running.other(), "cycle {cycle}");
        holds[idx_of(target)] = version;
        assert!(same_outside(&d.0, &fixed), "cycle {cycle}: update wrote outside its slot and the menu");

        let first = boots(&state(&mut d));
        assert_eq!(first, target, "cycle {cycle}: the new system gets its try");
        let ok = match cycle % 4 {
            0 => {
                // Healthy: starts, reads the disk, Tether confirms.
                early(&mut d, &fixed, first);
                let s = state(&mut d).on_start(first).unwrap(); put(&mut d, &s);
                let s = state(&mut d).confirm_boot_healthy(first, version).unwrap(); put(&mut d, &s);
                true
            }
            1 => {
                // Crashes before Files twice: the third start goes back on its own.
                early(&mut d, &fixed, first);
                assert_eq!(boots(&state(&mut d)), target, "cycle {cycle}: one attempt left");
                early(&mut d, &fixed, target);
                false
            }
            2 => {
                // Starts but cannot read the data disk.
                early(&mut d, &fixed, first);
                let s = state(&mut d).on_start(first).unwrap(); put(&mut d, &s);
                let s = state(&mut d).on_unreadable(first).unwrap(); put(&mut d, &s);
                false
            }
            _ => {
                // Starts, Tether never answers, the person (or the watchdog) Reboots.
                early(&mut d, &fixed, first);
                let s = state(&mut d).on_start(first).unwrap(); put(&mut d, &s);
                false
            }
        };
        // The next start, and five more after it with no Tether at all.
        for again in 0..6 {
            let st = state(&mut d);
            let slot = boots(&st);
            let want = if ok { target } else { running };
            assert_eq!(slot, want, "cycle {cycle} start {again}: {st:?}");
            assert_eq!(holds[idx_of(slot)], if ok { version } else { healthy_version.max(holds[idx_of(running)]) }, "cycle {cycle}: the started slot holds a whole image");
            let b = ext(slot).first as usize * SECTOR;
            let tag = if holds[idx_of(slot)] == 0 { *b"kernel bytes" } else { let mut t = [0u8; 12]; t.copy_from_slice(format!("kernel {:05}", holds[idx_of(slot)]).as_bytes()); t };
            assert!(d.0[b + at..b + at + 12] == tag, "cycle {cycle}: slot bytes match");
            early(&mut d, &fixed, slot);
            if let Some(s) = state(&mut d).on_start(slot) { put(&mut d, &s); }
        }
        let st = state(&mut d);
        if ok {
            healthy_version = version;
            running = target;
            assert_eq!((st.version, st.trial), (version, Trial::None), "cycle {cycle}");
        } else {
            assert_eq!(st.trial, Trial::Failed, "cycle {cycle}");
            assert_eq!(st.version, healthy_version, "cycle {cycle}: a failed try never counts as installed");
        }
        assert!(same_outside(&d.0, &fixed), "cycle {cycle}: a start wrote outside the menu");
    }
    assert_eq!(healthy_version, 26);
    std::fs::write(dir.join("after-20.img"), &d.0).unwrap();
    assert!(run(Command::new("sgdisk").arg("-v").arg(dir.join("after-20.img"))).contains("No problems found"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_declined_update_keeps_the_running_system_and_frees_its_slot() {
    // Running A, B staged: decline from A fails the trial, Limine keeps starting A.
    let staged = State { version: 5, candidate: 6, current: Slot::B, trial: Trial::Pending, prev: 2, once: 0, attempts: DEFAULT_EARLY_ATTEMPTS, epoch: 5, candidate_epoch: 0, prev_epoch: 0 };
    let d = staged.decline(Slot::A).unwrap();
    assert_eq!((d.trial, d.attempts, d.version, d.default_entry()), (Trial::Failed, 0, 5, 2));
    // Starting A afterwards changes nothing and burns nothing.
    assert_eq!(d.on_early_boot(Slot::A), None);
    assert_eq!(d.on_start(Slot::A), None);
    assert_eq!(d.on_healthy(Slot::A), None);
    // Refused: from the staged slot itself, once started, without a previous system.
    assert_eq!(staged.decline(Slot::B), None);
    assert_eq!(staged.on_start(Slot::B).unwrap().decline(Slot::A), None);
    assert_eq!(State { prev: 0, ..staged }.decline(Slot::A), None);
    assert_eq!(d.decline(Slot::A), None);
}

#[test]
fn hardened_update_state_index_system_and_hash_boundaries() {
    // 1. State::parse must reject u32/u8 overflows instead of silently truncating prev/once/attempts.
    let bad_prev = format!("{MENU_MARK}\n{STATE_TAG}version=1 candidate=2 current=a trial=none prev=4294967296\n");
    assert_eq!(State::parse(bad_prev.as_bytes()), Err(Error::Corrupt));
    let bad_once = format!("{MENU_MARK}\n{STATE_TAG}version=1 candidate=2 current=a trial=none prev=0 once=4294967297\n");
    assert_eq!(State::parse(bad_once.as_bytes()), Err(Error::Corrupt));
    let bad_att = format!("{MENU_MARK}\n{STATE_TAG}version=1 candidate=2 current=a trial=pending prev=2 attempts=256\n");
    assert_eq!(State::parse(bad_att.as_bytes()), Err(Error::Corrupt));

    // 2. restate inserts DEFAULT_ENTRY= if missing and strips short padding comments cleanly.
    let raw_menu = format!(
        "{MENU_MARK}\n{STATE_TAG}version=1 candidate=2 current=b trial=pending prev=2 attempts=2\n:SexOS\n    PROTOCOL=limine\n#    \n"
    );
    let next = State {
        version: 1,
        candidate: 2,
        current: Slot::B,
        trial: Trial::Failed,
        prev: 2,
        once: 0,
        attempts: 0,
        epoch: 1,
        prev_epoch: 1,
        candidate_epoch: 2,
    };
    let restated = restate(raw_menu.as_bytes(), &next).unwrap();
    let restated_str = core::str::from_utf8(&restated).unwrap();
    assert!(restated_str.contains("DEFAULT_ENTRY=2\n"), "{restated_str}");
    assert_eq!(restated.len(), MENU_BYTES);

    // 3. Index::parse rejects malformed fields immediately and rejects empty image=.
    let hex0 = "00".repeat(32);
    let bad_ver = format!("version=notanumber\nversion=5\nimage=a.img\nsha256={hex0}\nbytes=512\n");
    assert_eq!(Index::parse(bad_ver.as_bytes()), Err(Error::Corrupt));
    let empty_img = format!("version=5\nimage=   \nsha256={hex0}\nbytes=512\n");
    assert_eq!(Index::parse(empty_img.as_bytes()), Err(Error::Corrupt));
    let bad_sha = format!("version=5\nimage=a.img\nsha256=zzzz\nsha256={hex0}\nbytes=512\n");
    assert_eq!(Index::parse(bad_sha.as_bytes()), Err(Error::Corrupt));

    // 4. hash_all rejects non-sector-aligned byte lengths and LBA overflow.
    let mut dev = MemDev(vec![0u8; 4 * SECTOR]);
    assert_eq!(hash_all(&mut dev, 0, 513), Err(Error::Invalid));
    assert_eq!(hash_all(&mut dev, u64::MAX, 512), Err(Error::Invalid));

    // 5. System::find rejects corrupt GPT with inverted/overlapping boot slots without panicking.
    let mut disk = MemDev(vec![0u8; 4096 * SECTOR]);
    let mut g = Gpt::new_empty(disk.sectors(), Guid::random([1; 16])).unwrap();
    g.add(TYPE_SEXOS_BOOT, Guid::random([2; 16]), 2048, 512, "Slot A").unwrap();
    g.add(TYPE_SEXOS_BOOT, Guid::random([3; 16]), 2560, 512, "Slot B").unwrap();
    g.write(&mut disk).unwrap();
    // Corrupt slot A in place to inverted range (first=3000 > last=2000) and fix CRCs.
    let entry_off = 2 * SECTOR;
    disk.0[entry_off + 32..entry_off + 40].copy_from_slice(&3000u64.to_le_bytes());
    disk.0[entry_off + 40..entry_off + 48].copy_from_slice(&2000u64.to_le_bytes());
    let used = g.header.entry_count as usize * g.header.entry_size as usize;
    let mut hdr = g.header;
    hdr.entries_crc = crate::crc32::crc32(&disk.0[entry_off..entry_off + used]);
    disk.0[SECTOR..2 * SECTOR].copy_from_slice(&hdr.encode());
    assert_eq!(System::find(&mut disk), Err(Error::Corrupt));
}

#[cfg(feature = "hybrid-ota")]
#[test]
fn quorum_rejects_duplicate_physical_key_under_distinct_key_ids() {
    let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new([42u8; 32]));
    let pk: [u8; 32] = *kp.pk;
    let img = vec![0x5Au8; 4096];
    let idx_bytes = index_for(&img, 10);
    let sig_hex: String = kp.sk.sign(&idx_bytes, None).as_ref().iter().map(|b| format!("{b:02x}")).collect();
    let manifest_text = format!("threshold=2\nsigner=alice {sig_hex}\nsigner=bob {sig_hex}\n");
    let q = QuorumManifest::parse(manifest_text.as_bytes()).unwrap();
    // Same physical key listed under two key_ids must NOT satisfy a 2-of-2 quorum.
    let trusted: &[(&str, &[u8])] = &[("alice", &pk), ("bob", &pk)];
    assert_eq!(
        verify_quorum_index(&idx_bytes, &q, 2, None, None, trusted, &[]),
        Err(Error::BadSignature)
    );
}
