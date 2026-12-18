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
    let st = State { version: 3, candidate: 4, current: Slot::B, trial: Trial::Pending, prev: 3, once: 0 };
    let mut menu = String::from(MENU_MARK);
    menu.push('\n');
    menu.push_str(&st.line());
    assert_eq!(State::parse(menu.as_bytes()).unwrap(), st);
    // The new slot starts: it may not become the default yet.
    let started = st.on_start(Slot::B).unwrap();
    assert_eq!((started.trial, started.default_entry()), (Trial::Started, 3));
    // It answers: it is the default from now on, and its version counts.
    let ok = started.on_healthy(Slot::B).unwrap();
    assert_eq!((ok.trial, ok.version, ok.default_entry()), (Trial::None, 4, 1));
    assert_eq!(ok.on_start(Slot::B), None);
    // It never answered, and the previous system started instead.
    let failed = started.on_start(Slot::A).unwrap();
    assert_eq!((failed.trial, failed.version, failed.default_entry()), (Trial::Failed, 3, 3));
    assert_eq!(failed.on_healthy(Slot::A), None);
}

#[test]
fn trial_that_cannot_read_the_disk_goes_back() {
    let st = State { version: 3, candidate: 4, current: Slot::B, trial: Trial::Pending, prev: 3, once: 0 };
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
    assert_eq!(st, State { version: 0, candidate: 5, current: Slot::B, trial: Trial::Pending, prev: 2, once: 0 });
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
    let st = State { version: 6, candidate: 6, current: Slot::A, trial: Trial::None, prev: 9, once: 0 };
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
fn update_rollback_reverts_confirmed_update_and_enforces_slot_and_sexfs_checks() {
    let img_v1 = pure_image_with_reads(Some("binary\nsexos.sexfs.reads=2\n"), b"kernel-v1");
    let img_v2 = pure_image_with_reads(Some("binary\nsexos.sexfs.reads=2\n"), b"kernel-v2");

    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = install::plan(&mut d, Mode::WholeDisk, &seeds(9)).unwrap();
    install::apply(&mut d, &mut p, &mut MemDev(img_v1.clone()), &mut |_| {}).unwrap();
    write_sexfs_superblock(&mut d, p.store.first, 2);

    let sys = System::find(&mut d).unwrap();
    // 1. Fresh install has prev=0: rollback is rejected without touching menu.
    let before_fresh = sys.read_menu(&mut d).unwrap();
    assert_eq!(rollback(&mut d, &sys, Some(2)).unwrap_err(), Error::NotFound);
    assert_eq!(sys.read_menu(&mut d).unwrap(), before_fresh);

    // 2. Apply v2 into Slot B and confirm it (Trial::None).
    let idx = index_for(&img_v2, 5);
    let index = verify_index(&idx, &sign(&idx), &key().pk).unwrap();
    assert_eq!(apply(&mut d, &sys, p.slot_a_guid, &index, &mut MemDev(img_v2), &mut |_| {}).unwrap(), Slot::B);
    let m = sys.read_menu(&mut d).unwrap();
    let started = State::parse(&m).unwrap().on_start(Slot::B).unwrap();
    let confirmed = started.on_healthy(Slot::B).unwrap();
    assert_eq!(confirmed.trial, Trial::None);
    assert_eq!(confirmed.default_entry(), 1);
    sys.write_menu(&mut d, &restate(&m, &confirmed).unwrap()).unwrap();

    // 3. Valid manual rollback reverts confirmed Trial::None back to Slot A (prev=2).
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

    // 4. Missing/corrupt prev slot is rejected without modifying LIMINE.CFG.
    let saved_slot_a = d.0[sys.a.0.first as usize * SECTOR..sys.a.0.first as usize * SECTOR + 4096].to_vec();
    d.0[sys.a.0.first as usize * SECTOR..sys.a.0.first as usize * SECTOR + 4096].fill(0x7E);
    // Reset menu back to confirmed Trial::None so we verify menu is untouched on rejection.
    sys.write_menu(&mut d, &restate(&after, &confirmed).unwrap()).unwrap();
    let before_corrupt = sys.read_menu(&mut d).unwrap();
    assert_eq!(rollback(&mut d, &sys, Some(2)).unwrap_err(), Error::Corrupt);
    assert_eq!(sys.read_menu(&mut d).unwrap(), before_corrupt);
    // Restore Slot A.
    d.0[sys.a.0.first as usize * SECTOR..sys.a.0.first as usize * SECTOR + 4096].copy_from_slice(&saved_slot_a);

    // 5. Incompatible sexfs mark (prev slot reads format 1, /store is format 2) is rejected.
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
}

