// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The census on the AMD test machine: ASUS TUF A14 (2026, FA401EA), Ryzen AI Max+ 392
//! with the Radeon 8060S (Strix Halo).
use sex_hwdb::*;

fn id(vendor: u16, device: u16, class: u8, subclass: u8, prog_if: u8) -> Id { Id { vendor, device, class, subclass, prog_if, revision: 0 } }

#[test]
fn asus_tuf_a14_parts_are_named_and_owned() {
    let gpu = id(0x1002, 0x1586, 0x03, 0x80, 0);
    assert_eq!(describe(gpu).model, "Radeon 8060S / 8050S (Strix Halo, RDNA 3.5)");
    assert_eq!((describe(gpu).service, describe(gpu).support), (Service::Display, Support::Firmware));
    assert!(advice(gpu).unwrap().contains("firmware framebuffer"));
    let (m, e) = manifest::claim(gpu).expect("the Radeon's display registers are leased to sexdisplay");
    assert_eq!((m.service, e.lease, e.slot), (Service::Display, manifest::Lease::AmdDisplay, 29));

    let wifi = id(0x10ec, 0xc852, 0x02, 0x80, 0);
    assert_eq!((describe(wifi).service, describe(wifi).support), (Service::Net, Support::InProgress));
    assert!(advice(wifi).unwrap().contains("RTL8852CE"));
    let (m, e) = manifest::claim(wifi).expect("the RTL8852CE is leased to sexnet");
    assert_eq!((m.service, e.lease, e.slot), (Service::Net, manifest::Lease::Wifi, 22));
    // Only that Realtek part: another Realtek Wi-Fi chip stays unleased.
    assert!(manifest::claim(id(0x10ec, 0xc822, 0x02, 0x80, 0)).is_none());

    let acp = describe(id(0x1022, 0x15e2, 0x04, 0x80, 0));
    assert_eq!((acp.service, acp.support), (Service::Bell, Support::InProgress));
    // ACP 7.0 (revision 0x70) goes to Bell at its own slot; other ACP generations with
    // the same product id (6.3 Phoenix, 0x63) stay unleased.
    let acp70 = Id { revision: 0x70, ..id(0x1022, 0x15e2, 0x04, 0x80, 0) };
    let (m, e) = manifest::claim(acp70).expect("the A14's ACP is leased to Bell");
    assert_eq!((m.service, e.lease, e.slot, manifest::ACP_SLOT), (Service::Bell, manifest::Lease::Acp, 1021, 1021));
    assert!(manifest::claim(Id { revision: 0x63, ..acp70 }).is_none());
    assert!(manifest::claim(Id { revision: 0x71, ..acp70 }).is_none());
    // Any revision of the Radeon's HDMI audio still takes the sound slot.
    let hdmi = Id { revision: 0xc3, ..id(0x1002, 0x1640, 0x04, 0x03, 0) };
    assert_eq!(manifest::claim(hdmi).map(|(m, e)| (m.service, e.lease, e.slot)), Some((Service::Bell, manifest::Lease::Hda, 20)));
    assert_eq!(describe(id(0x1022, 0x1587, 0x0c, 0x03, 0x30)).support, Support::Driven);
    assert_eq!(describe(id(0x144d, 0xa80d, 0x01, 0x08, 0x02)).support, Support::Driven);
    assert_eq!(describe(id(0x1022, 0x17f0, 0x11, 0x80, 0)).model, "AMD XDNA 2 NPU");
    assert_eq!(describe(id(0x1022, 0x1507, 0x06, 0x00, 0)).support, Support::Platform);
    assert_eq!(describe(id(0x8086, 0x64a0, 0x03, 0x00, 0)).service, Service::Display);
    assert_eq!(describe(id(0x8086, 0x7d51, 0x03, 0x00, 0)).service, Service::Display);
    assert_eq!(describe(id(0x8086, 0xa828, 0x04, 0x01, 0)).support, Support::Driven);
    assert_eq!(describe(id(0x8086, 0x7728, 0x04, 0x01, 0)).support, Support::Driven);
}
