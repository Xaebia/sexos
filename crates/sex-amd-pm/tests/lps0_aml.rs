// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! AMD's low-power S0 `_DSM` sequence against AML, run by the same interpreter as
//! `servers/sexacpi` (vendor/acpi-6.1.1). The fixture (tests/fixtures/lps0_ssdt.asl) is a
//! pretend AMD power engine plug-in device written for the test, not copied from firmware.
use acpi::aml::namespace::AmlName;
use acpi::aml::object::{Object, WrappedObject};
use acpi::aml::{AmlError, Interpreter};
use acpi::registers::FixedRegisters;
use acpi::sdt::fadt::Fadt;
use acpi::{Handle, PciAddress, PhysicalMapping};
use sex_amd_pm::lps0::{self, Masks};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

static NOTIFIED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

#[derive(Clone)]
struct Host;
impl acpi::Handler for Host {
    unsafe fn map_physical_region<T>(&self, _: usize, _: usize) -> PhysicalMapping<Self, T> { panic!("no physical memory in this test") }
    fn unmap_physical_region<T>(_: &PhysicalMapping<Self, T>) {}
    fn read_u8(&self, _: usize) -> u8 { 0 }
    fn read_u16(&self, _: usize) -> u16 { 0 }
    fn read_u32(&self, _: usize) -> u32 { 0 }
    fn read_u64(&self, _: usize) -> u64 { 0 }
    fn write_u8(&self, _: usize, _: u8) {}
    fn write_u16(&self, _: usize, _: u16) {}
    fn write_u32(&self, _: usize, _: u32) {}
    fn write_u64(&self, _: usize, _: u64) {}
    fn read_io_u8(&self, _: u16) -> u8 { 0 }
    fn read_io_u16(&self, _: u16) -> u16 { 0 }
    fn read_io_u32(&self, _: u16) -> u32 { 0 }
    fn write_io_u8(&self, _: u16, _: u8) {}
    fn write_io_u16(&self, _: u16, _: u16) {}
    fn write_io_u32(&self, _: u16, _: u32) {}
    fn read_pci_u8(&self, _: PciAddress, _: u16) -> u8 { 0xFF }
    fn read_pci_u16(&self, _: PciAddress, _: u16) -> u16 { 0xFFFF }
    fn read_pci_u32(&self, _: PciAddress, _: u16) -> u32 { !0 }
    fn write_pci_u8(&self, _: PciAddress, _: u16, _: u8) {}
    fn write_pci_u16(&self, _: PciAddress, _: u16, _: u16) {}
    fn write_pci_u32(&self, _: PciAddress, _: u16, _: u32) {}
    fn nanos_since_boot(&self) -> u64 { 0 }
    fn stall(&self, _: u64) {}
    fn sleep(&self, _: u64) {}
    fn create_mutex(&self) -> Handle { Handle(1) }
    fn acquire(&self, _: Handle, _: u16) -> Result<(), AmlError> { Ok(()) }
    fn release(&self, _: Handle) {}
    fn handle_notify(&self, _: &WrappedObject, value: u64) { NOTIFIED.lock().unwrap().push(value) }
}

type Aml = Interpreter<Host>;

fn interpreter() -> Aml {
    let mut raw = vec![0u8; std::mem::size_of::<Fadt>()];
    raw[8] = 1;
    let mut fadt: Fadt = unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const Fadt) };
    fadt.pm1a_event_block = 0x600;
    fadt.pm1_event_length = 4;
    fadt.pm1a_control_block = 0x604;
    fadt.pm1_control_length = 2;
    let aml = Interpreter::new(Host, 2, Arc::new(FixedRegisters::new(&fadt, Host).unwrap()), None);
    let ssdt: &'static [u8] = include_bytes!("fixtures/lps0_ssdt.aml");
    aml.load_table(&ssdt[36..]).unwrap();
    aml
}

fn eval(aml: &Aml, path: &str, args: Vec<WrappedObject>) -> Option<WrappedObject> {
    aml.evaluate_if_present(AmlName::from_str(path).unwrap(), args).unwrap()
}
fn int(v: u64) -> WrappedObject { WrappedObject::new(Object::Integer(v)) }
fn as_int(o: Option<WrappedObject>) -> u64 { match o.as_deref() { Some(Object::Integer(v)) => *v, _ => panic!("not an integer") } }


/// `_DSM(uuid, 0, function, Package {})` on the fixture device.
fn dsm(aml: &Aml, uuid: &[u8; 16], function: u64) -> Option<WrappedObject> {
    let args = vec![WrappedObject::new(Object::Buffer(uuid.to_vec())), int(lps0::REVISION), int(function),
        WrappedObject::new(Object::Package(Vec::new()))];
    eval(aml, "\\_SB.PEP._DSM", args)
}
fn query(aml: &Aml, uuid: &[u8; 16]) -> Option<Vec<u8>> {
    match dsm(aml, uuid, 0).as_deref() { Some(Object::Buffer(b)) => Some(b.clone()), _ => None }
}
fn log(aml: &Aml) -> Vec<u8> {
    let n = as_int(eval(aml, "\\_SB.PEP.LOGN", vec![])) as usize;
    match eval(aml, "\\_SB.PEP.LOGB", vec![]).as_deref() { Some(Object::Buffer(b)) => b[..n].to_vec(), _ => panic!("LOGB") }
}

#[test]
fn amd_lps0_order_against_aml() {
    let aml = interpreter();
    let hid = match eval(&aml, "\\_SB.PEP._HID", vec![]).as_deref() { Some(Object::String(s)) => s.clone(), _ => panic!("_HID") };
    let (amd, ms) = (query(&aml, &lps0::UUID_AMD), query(&aml, &lps0::UUID_MICROSOFT));
    let masks = Masks::new(amd.as_deref(), ms.as_deref(), Some(&hid));
    assert_eq!(masks, Masks { amd: Some(0x3F), microsoft: Some(0x3F9) });

    // Going down: AMD screen off, Microsoft screen off, AMD entry, modern standby entry,
    // Microsoft entry, then the PMC hint. Coming back: idle mask, hint cleared, then the
    // exits and screen on in Linux's order.
    let order = std::cell::RefCell::new(Vec::new());
    let down = lps0::run(true, &masks, |u, f| { order.borrow_mut().push(format!("{}:{f}", u.name())); dsm(&aml, u.bytes(), f as u64).is_some() },
        |s| { order.borrow_mut().push(format!("{s:?}")); true });
    assert!(down.iter().all(|(_, ok)| ok));
    let up = lps0::run(false, &masks, |u, f| { order.borrow_mut().push(format!("{}:{f}", u.name())); dsm(&aml, u.bytes(), f as u64).is_some() },
        |s| { order.borrow_mut().push(format!("{s:?}")); true });
    assert_eq!(up.n, 8);
    assert_eq!(order.into_inner(), ["amd:4", "microsoft:3", "amd:2", "microsoft:7", "microsoft:5", "Prepare",
        "Check", "Restore", "amd:3", "microsoft:6", "microsoft:9", "microsoft:8", "microsoft:4", "amd:5"]);
    // What the firmware saw: the same calls, all with revision 0, never Intel's UUID.
    assert_eq!(log(&aml), [0x14, 0x23, 0x12, 0x27, 0x25, 0x13, 0x26, 0x29, 0x28, 0x24, 0x15]);
}

#[test]
fn picasso_hid_shifts_the_fixture_mask() {
    let aml = interpreter();
    // The same 0x3F answer read as a Picasso device: shifted, bit 0 set.
    let amd = query(&aml, &lps0::UUID_AMD);
    assert_eq!(Masks::new(amd.as_deref(), None, Some("AMDI0005")).amd, Some(0x7F));
    // An unknown UUID answers a one-byte zero mask: attached, nothing called.
    let other = query(&aml, &[0; 16]);
    let m = Masks::new(other.as_deref(), None, None);
    assert!(m.attach());
    assert_eq!(lps0::plan(true, &m).1, 1);
    assert!(log(&aml).is_empty());
}

#[test]
fn a14_s2idle_os_hint_and_prw_wake_gpe_roundtrip() {
    use sex_amd_pm::{pmc, sim, wake};

    let soc = pmc::identify(0x1507, 0x70).expect("Strix Halo / Point A14 PMC");
    let mut pmc = pmc::Pmc::new(soc);
    let mut smu = sim::Smu::new(soc.mailbox);
    smu.answers.push((pmc::MSG_GET_VERSION, 0x045d_0100));
    smu.answers.push((pmc::MSG_GET_CONSTRAINTS, 0x0000_000f));
    let mut root = sim::RootComplex::new(0x03b1_0000, 0);
    let mut mem = sim::Memory::default();

    let mut plan = wake::WakePlan::empty();
    plan.add(wake::parse_prw(Some(0x08), 3).unwrap());
    plan.add(wake::parse_prw(Some(0x12), 4).unwrap());

    let gpe_sts = std::cell::RefCell::new([0u8; 8]);
    let gpe_en = std::cell::RefCell::new([0u8; 8]);
    let prep = pmc.prepare(&mut smu, &mut root, &mut mem);
    assert!(prep.hint.is_ok(), "prepare OS_HINT=1 failed: {:?}", prep.hint);
    assert!(smu.messages.contains(&(pmc.info.os_hint, 1)));

    let saved = wake::arm_wake_gpes(
        8,
        &plan,
        |i| gpe_en.borrow()[i],
        |i, v| gpe_en.borrow_mut()[i] = v,
        |i, w1c| gpe_sts.borrow_mut()[i] &= !w1c,
    );
    assert_eq!(gpe_en.borrow()[1], 0x01); // GPE 0x08
    assert_eq!(gpe_en.borrow()[2], 0x04); // GPE 0x12

    // Wake via GPE 0x12
    gpe_sts.borrow_mut()[2] = 0x04;
    let check = pmc.check(&mut smu, &mut root);
    assert!(check.idle_mask.is_ok());

    let fired = wake::take_fired_wake_gpes(
        8,
        &plan,
        |i| gpe_sts.borrow()[i],
        |i, w1c| gpe_sts.borrow_mut()[i] &= !w1c,
    );
    assert!(fired.contains(0x12));
    assert!(!fired.contains(0x08));
    wake::restore_gpe_enable(&saved, |i, v| gpe_en.borrow_mut()[i] = v);
    assert_eq!(*gpe_en.borrow(), [0u8; 8]);

    let rest = pmc.restore(&mut smu, &mut root, &mut mem);
    assert!(rest.hint.is_ok(), "restore OS_HINT=0 failed: {:?}", rest.hint);
    assert!(smu.messages.contains(&(pmc.info.os_hint, 0)));
}

#[test]
fn intel_x17_root_and_empty_wake_plan_untouched() {
    use sex_amd_pm::{pmc, wake};

    // Rule 1: Intel x17 / Tiger Lake root complexes (0x8086 / 0x9a14 / 0x9a36) never identify as AMD PMC.
    assert_eq!(pmc::identify(0x8086, 0x8d), Err(pmc::Unsupported::UnknownRootComplex));
    assert_eq!(pmc::identify(0x9a36, 0x8d), Err(pmc::Unsupported::UnknownRootComplex));

    // Empty wake plan (non-AMD or no _PRW) performs zero GPE0 reads/writes/W1C clears.
    let plan = wake::WakePlan::empty();
    let reads = std::cell::Cell::new(0usize);
    let writes = std::cell::Cell::new(0usize);
    let clears = std::cell::Cell::new(0usize);
    let saved = wake::arm_wake_gpes(
        8,
        &plan,
        |_| { reads.set(reads.get() + 1); 0 },
        |_, _| { writes.set(writes.get() + 1); },
        |_, _| { clears.set(clears.get() + 1); },
    );
    assert_eq!(saved.half_bytes, 0);
    wake::restore_gpe_enable(&saved, |_, _| { writes.set(writes.get() + 1); });
    assert_eq!((reads.get(), writes.get(), clears.get()), (0, 0, 0));
}
