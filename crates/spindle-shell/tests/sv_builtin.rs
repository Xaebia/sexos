// SPDX-License-Identifier: GPL-3.0-only
mod common;
use common::*;
use spindle_shell::{Engine, Host};

#[test]
fn sv_status_enable_disable_and_boot_plan() {
    let mut e = Engine::new();
    let mut h = host();

    // Bare `sv` defaults to `sv status` using default SexOS service table
    let st = run(&mut e, &mut h, "sv");
    assert!(st.error.is_none(), "{}", st.text);
    assert!(st.text.contains("sexdisplay"));
    assert!(st.text.contains("silk-shell"));
    assert!(st.text.contains("spindle"));

    // Enable tether and disable spindle -> persists to /system/sv.cfg
    let en = run(&mut e, &mut h, "sv enable tether");
    assert!(en.error.is_none(), "{}", en.text);
    let dis = run(&mut e, &mut h, "sv disable spindle");
    assert!(dis.error.is_none(), "{}", dis.text);

    let saved = String::from_utf8(h.read_file("/system/sv.cfg").unwrap()).unwrap();
    assert!(saved.contains("tether kind=app enabled=1"));
    assert!(saved.contains("spindle kind=app enabled=0"));

    // Refuses to disable critical boot service without --force
    let blocked = run(&mut e, &mut h, "sv disable sexdisplay");
    assert!(blocked.error.is_some());
    assert!(blocked.text.contains("critical boot service"));

    // Parallel boot-plan works directly from Spindle
    let plan = run(&mut e, &mut h, "sv boot-plan");
    assert!(plan.error.is_none(), "{}", plan.text);
    assert!(plan.text.contains("Wave 0:"));
    assert!(plan.text.contains("Wave 2: silk-shell"));
    assert!(plan.text.contains("tether"));
}

#[test]
fn sv_doctor_and_sv_fix_recover_corrupt_config() {
    let mut e = Engine::new();
    let mut h = host();

    let _ = h.make_dir("/system");
    let corrupt = "\
!!! CORRUPT LINE !!!\n\
sexdisplay kind=service enabled=0 restart=always after=- max_restarts=8 backoff_ms=250\n\
silk-shell kind=service enabled=1 restart=always after=sexdisplay,sexfiles,sexinput max_restarts=8 backoff_ms=0\n\
sexinput kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250\n\
sexnet kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=500\n\
tether kind=app enabled=1 restart=on-failure after=silk-shell,sexnet max_restarts=3 backoff_ms=1000\n\
quil kind=app enabled=1 restart=never after=silk-shell,sexfiles max_restarts=0 backoff_ms=0\n";
    h.write_file("/system/sv.cfg", corrupt.as_bytes(), false).unwrap();

    // `sv doctor` reports corruption, disabled sexdisplay, missing sexfiles/sexdrive, and quil
    let doc = run(&mut e, &mut h, "sv doctor");
    assert!(doc.error.is_none(), "{}", doc.text);
    assert!(doc.text.contains("corrupt config line"));
    assert!(doc.text.contains("sexdisplay"));
    assert!(doc.text.contains("quil"));

    // `sv fix` repairs /system/sv.cfg in place and preserves valid user choice (tether enabled=1)
    let fix = run(&mut e, &mut h, "sv fix");
    assert!(fix.error.is_none(), "{}", fix.text);
    assert!(fix.text.contains("[FIXED]"));

    let repaired = String::from_utf8(h.read_file("/system/sv.cfg").unwrap()).unwrap();
    assert!(repaired.contains("sexdisplay kind=service enabled=1"));
    assert!(repaired.contains("sexfiles kind=service enabled=1"));
    assert!(repaired.contains("sexdrive kind=service enabled=1"));
    assert!(repaired.contains("tether kind=app enabled=1"));
    assert!(repaired.contains("quil kind=app enabled=0"));

    // Subsequent `sv doctor` reports healthy!
    let doc2 = run(&mut e, &mut h, "sv doctor");
    assert!(doc2.error.is_none(), "{}", doc2.text);
    assert!(doc2.text.contains("OK:"));
}
