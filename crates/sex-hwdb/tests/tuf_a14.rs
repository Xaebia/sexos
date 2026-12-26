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
    assert_eq!((describe(wifi).service, describe(wifi).support), (Service::Net, Support::Planned));
    assert!(advice(wifi).unwrap().contains("RTL8852CE"));

    let acp = describe(id(0x1022, 0x15e2, 0x04, 0x80, 0));
    assert_eq!((acp.service, acp.support), (Service::Bell, Support::Planned));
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
}

#[test]
fn mediatek_mt7925_wifi7_is_identified_without_fake_lease() {
    assert_eq!(vendor_name(0x14c3), "MediaTek");
    for (dev, expected_model) in [
        (0x7925, "MediaTek MT7925 Wi-Fi 7"),
        (0x0717, "MediaTek MT7925 Wi-Fi 7"),
        (0x7927, "MediaTek MT7927 Wi-Fi 7"),
    ] {
        let mt = id(0x14c3, dev, 0x02, 0x80, 0);
        let d = describe(mt);
        assert_eq!(d.model, expected_model);
        assert_eq!((d.service, d.support), (Service::Net, Support::Planned));
        assert!(!d.support.works());
        assert!(advice(mt).unwrap().contains("MT7925"));
        assert!(manifest::claim(mt).is_none(), "no MT7925/MT7927 driver lease exists yet");
    }

    let mut census = Census::default();
    census.add(id(0x14c3, 0x7925, 0x02, 0x80, 0));
    assert_eq!((census.devices, census.planned, census.warnings), (1, 1, 1));

    // Non-regression: Intel AX210 and Realtek RTL8852CE stay unchanged.
    let ax210 = id(0x8086, 0x2725, 0x02, 0x80, 0);
    assert_eq!((describe(ax210).service, describe(ax210).support), (Service::Net, Support::InProgress));
    let rtl = id(0x10ec, 0xc852, 0x02, 0x80, 0);
    assert_eq!((describe(rtl).service, describe(rtl).support), (Service::Net, Support::Planned));
    assert!(advice(rtl).unwrap().contains("RTL8852CE"));
}
