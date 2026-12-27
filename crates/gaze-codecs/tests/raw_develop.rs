//! Full RAW development through rawler. The DNG fixture is written at test
//! time: a 32x24 RGGB Bayer mosaic, 12-bit samples above a black level of
//! 64, camera RGB equal to linear sRGB (ColorMatrix1 = XYZ to sRGB, D65),
//! an as-shot white balance that halves red, and a 2-pixel default crop.
//! Left half: linear (0.5, 0.02, 0.02), a red. Right half: 18% grey.
#![cfg(feature = "raw")]

mod common;

use common::*;
use gaze_codecs::{decode, decode_raw, decode_with, extract_preview, raw_orientation, sniff, Error, Exif, Format, Limits, Options, RawSize};

const W: usize = 32;
const H: usize = 24;
const BLACK: u32 = 64;
const WHITE: u32 = 4095;

/// XYZ (D65) to linear sRGB, as DNG SRATIONALs over 10^7.
const XYZ_TO_SRGB: [f64; 9] = [3.2404542, -1.5371385, -0.4985314, -0.9692660, 1.8760108, 0.0415560, 0.0556434, -0.2040259, 1.0572252];

fn scene(x: usize) -> [f64; 3] {
    if x < W / 2 {
        [0.5, 0.02, 0.02]
    } else {
        [0.18, 0.18, 0.18]
    }
}

fn dng(orientation: u16, with_preview: bool) -> Vec<u8> {
    let mut data = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let c = match (y % 2, x % 2) {
                (0, 0) => 0,
                (1, 1) => 2,
                _ => 1,
            };
            // The camera sees red at half strength; AsShotNeutral 0.5 undoes it.
            let v = scene(x)[c] * if c == 0 { 0.5 } else { 1.0 };
            let s = BLACK + (v * (WHITE - BLACK) as f64).round() as u32;
            data.extend_from_slice(&(s as u16).to_le_bytes());
        }
    }
    let matrix = XYZ_TO_SRGB.iter().map(|&m| ((m * 1e7).round() as i32, 10_000_000)).collect();
    let mut ifd0 = Ifd::new()
        .with(0x00fe, Val::Long(vec![0]))
        .with(0x0100, Val::Long(vec![W as u32]))
        .with(0x0101, Val::Long(vec![H as u32]))
        .with(0x0102, Val::Short(vec![16]))
        .with(0x0103, Val::Short(vec![1]))
        .with(0x0106, Val::Short(vec![32803]))
        .with(0x010f, Val::Ascii("SexOS"))
        .with(0x0110, Val::Ascii("Test Bayer"))
        .with(0x0111, Val::Blob(data, 0x0117))
        .with(0x0112, Val::Short(vec![orientation]))
        .with(0x0115, Val::Short(vec![1]))
        .with(0x0116, Val::Long(vec![H as u32]))
        .with(0x011c, Val::Short(vec![1]))
        .with(0x828d, Val::Short(vec![2, 2]))
        .with(0x828e, Val::Byte(vec![0, 1, 1, 2]))
        .with(0xc612, Val::Byte(vec![1, 4, 0, 0]))
        .with(0xc614, Val::Ascii("SexOS Test Bayer"))
        .with(0xc61a, Val::Long(vec![BLACK]))
        .with(0xc61d, Val::Long(vec![WHITE]))
        .with(0xc61f, Val::Long(vec![2, 2]))
        .with(0xc620, Val::Long(vec![W as u32 - 4, H as u32 - 4]))
        .with(0xc621, Val::SRational(matrix))
        .with(0xc628, Val::Rational(vec![(1, 2), (1, 1), (1, 1)]))
        .with(0xc65a, Val::Short(vec![21]));
    if with_preview {
        // A reduced-size preview in a SubIFD, as real DNGs carry.
        let pv = Ifd::new().with(0x00fe, Val::Long(vec![1])).with(0x0103, Val::Short(vec![7])).with(0x0111, Val::Blob(SMALL_JPEG.to_vec(), 0x0117));
        ifd0 = ifd0.with(0x014a, Val::Subs(vec![pv]));
    }
    tiff(&ifd0, false)
}

/// Linear to sRGB-gamma 8-bit.
fn srgb8(v: f64) -> i32 {
    let g = if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (g * 255.0).round() as i32
}

fn assert_near(got: u32, want: [f64; 3], what: &str) {
    let [r, g, b, a] = rgba(got);
    let w = want.map(srgb8);
    let ok = a == 255 && (r as i32 - w[0]).abs() <= 3 && (g as i32 - w[1]).abs() <= 3 && (b as i32 - w[2]).abs() <= 3;
    assert!(ok, "{what}: got {:?}, want {:?}", [r, g, b, a], w);
}

#[test]
fn half_size_superpixel() {
    let file = dng(1, false);
    assert_eq!(sniff(&file), Some(Format::Dng));
    let img = decode_raw(&file, &Limits::PHOTO, RawSize::Half).unwrap();
    // Default crop 28x20, halved.
    assert_eq!((img.width, img.height), (14, 10));
    assert_near(img.pixel(2, 5).unwrap(), [0.5, 0.02, 0.02], "red");
    assert_near(img.pixel(11, 5).unwrap(), [0.18; 3], "grey");
}

#[test]
fn full_size_ppg() {
    let file = dng(1, false);
    let img = decode_raw(&file, &Limits::PHOTO, RawSize::Full).unwrap();
    assert_eq!((img.width, img.height), (28, 20));
    // Away from the colour edge (x 14 in the cropped picture) and the borders.
    assert_near(img.pixel(5, 10).unwrap(), [0.5, 0.02, 0.02], "red");
    assert_near(img.pixel(22, 10).unwrap(), [0.18; 3], "grey");
}

#[test]
fn decode_picks_preview_unless_asked() {
    // With a preview: decode() shows it (64x48 JPEG), oriented by the DNG's EXIF.
    let file = dng(6, true);
    assert_eq!(extract_preview(&file).map(|p| p.width), Some(64));
    assert_eq!(Exif::read(&file).unwrap().model.as_deref(), Some("Test Bayer"));
    let img = decode(&file, &Limits::PHOTO).unwrap();
    assert_eq!((img.width, img.height), (48, 64));
    // Asking for development turns the sensor data upright too.
    let opt = Options { raw_develop: Some(RawSize::Half), ..Options::default() };
    let img = decode_with(&file, &opt).unwrap();
    assert_eq!((img.width, img.height), (10, 14));
    // Orientation 6: the stored left (red) column is now the top row.
    assert_near(img.pixel(5, 2).unwrap(), [0.5, 0.02, 0.02], "red on top");
    assert_near(img.pixel(5, 11).unwrap(), [0.18; 3], "grey below");
    // Without a preview, decode() develops at half size.
    let img = decode(&dng(1, false), &Limits::PHOTO).unwrap();
    assert_eq!((img.width, img.height), (14, 10));
}

#[test]
fn limits_and_garbage() {
    let tiny = Limits { max_width: 16, max_height: 16, max_pixels: 256, max_input_bytes: 1 << 20 };
    assert_eq!(decode_raw(&dng(1, false), &tiny, RawSize::Half), Err(Error::TooLarge));
    let tiny_bytes = Limits { max_input_bytes: 10, ..Limits::PHOTO };
    assert_eq!(decode_raw(&dng(1, false), &tiny_bytes, RawSize::Half), Err(Error::InputTooLarge));
    assert_eq!(decode_raw(b"not a raw file", &Limits::PHOTO, RawSize::Half), Err(Error::Raw));
    let mut cut = dng(1, false);
    cut.truncate(300);
    assert!(decode_raw(&cut, &Limits::PHOTO, RawSize::Full).is_err());
}

#[test]
fn pre_decode_oom_bombs_rejected_before_allocation() {
    // 1. Hostile DNG IFD0 claiming 100_000 x 100_000 (would be ~20 GB if allocated by rawler).
    let bomb_ifd0 = tiff(
        &Ifd::new()
            .with(0x0100, Val::Long(vec![100_000]))
            .with(0x0101, Val::Long(vec![100_000]))
            .with(0x0103, Val::Short(vec![1]))
            .with(0x0115, Val::Short(vec![1]))
            .with(0xc612, Val::Byte(vec![1, 4, 0, 0])),
        false,
    );
    assert_eq!(decode_raw(&bomb_ifd0, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));
    assert_eq!(decode_raw(&bomb_ifd0, &Limits::PHOTO, RawSize::Full), Err(Error::TooLarge));

    // 2. Hostile DNG with small IFD0 thumbnail (NewSubFileType=1) and 100_000 x 100_000 SubIFD.
    let sub = Ifd::new()
        .with(0x00fe, Val::Long(vec![0]))
        .with(0x0100, Val::Long(vec![100_000]))
        .with(0x0101, Val::Long(vec![100_000]))
        .with(0x0103, Val::Short(vec![1]))
        .with(0x0115, Val::Short(vec![1]));
    let bomb_sub = tiff(
        &Ifd::new()
            .with(0x00fe, Val::Long(vec![1]))
            .with(0x0100, Val::Long(vec![16]))
            .with(0x0101, Val::Long(vec![16]))
            .with(0x014a, Val::Subs(vec![sub]))
            .with(0xc612, Val::Byte(vec![1, 4, 0, 0])),
        false,
    );
    assert_eq!(decode_raw(&bomb_sub, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));

    // 3. Hostile CR3 (ISOBMFF CRAW + CMP1 claiming 100_000 x 100_000).
    let mut cmp1_body = vec![0u8; 20];
    cmp1_body[8..12].copy_from_slice(&100_000u32.to_be_bytes());
    cmp1_body[12..16].copy_from_slice(&100_000u32.to_be_bytes());
    let cmp1 = isobmff_box(b"CMP1", &cmp1_body);
    let mut craw_body = vec![0u8; 78];
    craw_body[24..26].copy_from_slice(&65_000u16.to_be_bytes());
    craw_body[26..28].copy_from_slice(&65_000u16.to_be_bytes());
    craw_body.extend_from_slice(&cmp1);
    let craw = isobmff_box(b"CRAW", &craw_body);
    let mut stsd_body = vec![0u8; 8];
    stsd_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&craw);
    let stsd = isobmff_box(b"stsd", &stsd_body);
    let stbl = isobmff_box(b"stbl", &stsd);
    let minf = isobmff_box(b"minf", &stbl);
    let mdia = isobmff_box(b"mdia", &minf);
    let trak = isobmff_box(b"trak", &mdia);
    let moov = isobmff_box(b"moov", &trak);
    let mut cr3 = isobmff_box(b"ftyp", b"crx \0\0\0\0crx ");
    cr3.extend_from_slice(&moov);
    assert_eq!(decode_raw(&cr3, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));

    // 4. Hostile RAF tag table claiming 65_000 x 65_000.
    let mut raf = b"FUJIFILMCCD-RAW 0201FF383501X-T5".to_vec();
    raf.resize(128, 0);
    let raf_off = raf.len() as u32;
    raf[92..96].copy_from_slice(&raf_off.to_be_bytes());
    raf.extend_from_slice(&1u32.to_be_bytes()); // 1 tag
    raf.extend_from_slice(&0x0100u16.to_be_bytes()); // RawImageFullSize
    raf.extend_from_slice(&4u16.to_be_bytes());
    raf.extend_from_slice(&65_000u16.to_be_bytes());
    raf.extend_from_slice(&65_000u16.to_be_bytes());
    assert_eq!(decode_raw(&raf, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));

    // 5. Hostile X3F & MRW headers claiming huge dimensions.
    let mut x3f = vec![0u8; 40];
    x3f[..4].copy_from_slice(b"FOVb");
    x3f[28..32].copy_from_slice(&100_000u32.to_le_bytes());
    x3f[32..36].copy_from_slice(&100_000u32.to_le_bytes());
    assert_eq!(decode_raw(&x3f, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));

    let mut mrw = Vec::new();
    mrw.extend_from_slice(b"\x00MRM");
    mrw.extend_from_slice(&20u32.to_be_bytes());
    mrw.extend_from_slice(b"\x00PRD");
    mrw.extend_from_slice(&12u32.to_be_bytes());
    let mut prd = vec![0u8; 12];
    prd[8..10].copy_from_slice(&65_000u16.to_be_bytes());
    prd[10..12].copy_from_slice(&65_000u16.to_be_bytes());
    mrw.extend_from_slice(&prd);
    assert_eq!(decode_raw(&mrw, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));

    // 6. P1 #1: RAF FujiIFD (0xf000) SubIFD with 0xf001/0xf002 claiming 65_000 x 65_000.
    let fuji_sub = Ifd::new().with(0xf001, Val::Long(vec![65_000])).with(0xf002, Val::Long(vec![65_000]));
    let fuji_root = tiff(&Ifd::new().with(0xf000, Val::Sub(fuji_sub)), false);
    let mut raf_fuji_ifd = b"FUJIFILMCCD-RAW 0201FF383501X-T5".to_vec();
    raf_fuji_ifd.resize(128, 0);
    let ifd_off = raf_fuji_ifd.len() as u32;
    raf_fuji_ifd[100..104].copy_from_slice(&ifd_off.to_be_bytes());
    raf_fuji_ifd.extend_from_slice(&fuji_root);
    assert_eq!(decode_raw(&raf_fuji_ifd, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));

    // 7. P1 #2a: Panasonic RW2 (magic 0x0055) with PanaWidth/PanaLength (0x0002/0x0003) = 65_000 x 65_000.
    let rw2_bomb = tiff_with(
        &Ifd::new().with(0x0002, Val::Long(vec![65_000])).with(0x0003, Val::Long(vec![65_000])),
        false,
        [b'U', 0],
        &[],
    );
    assert_eq!(decode_raw(&rw2_bomb, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));

    // 8. P1 #2b: Canon CR2 with LJPEG SOF3 (0xff 0xc3) at StripOffsets claiming 65_000 x 65_000
    //    and no ImageWidth/ImageLength tags on the IFD.
    let mut sof3 = vec![0xff, 0xd8, 0xff, 0xc3, 0, 11, 14];
    sof3.extend_from_slice(&65_000u16.to_be_bytes());
    sof3.extend_from_slice(&65_000u16.to_be_bytes());
    sof3.extend_from_slice(&[1, 1, 0x11, 0, 0xff, 0xd9]);
    let cr2_bomb = tiff_with(
        &Ifd::new().with(0x0103, Val::Short(vec![6])).with(0x0111, Val::Blob(sof3, 0x0117)),
        false,
        [42, 0],
        b"CR\x02\0\0\0\0\0",
    );
    assert_eq!(decode_raw(&cr2_bomb, &Limits::PHOTO, RawSize::Half), Err(Error::TooLarge));
}

#[test]
fn raw_orientation_enforces_input_limit_and_reads_metadata() {
    assert_eq!(raw_orientation(&dng(6, false)), Some(6));
    assert_eq!(raw_orientation(&dng(8, false)), Some(8));
    assert_eq!(raw_orientation(b"not a raw"), None);
    let oversized = vec![0u8; Limits::PHOTO.max_input_bytes + 1];
    assert_eq!(raw_orientation(&oversized), None);
}
