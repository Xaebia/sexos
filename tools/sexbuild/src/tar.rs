// SPDX-License-Identifier: GPL-3.0-only
//! Reads a tar archive (ustar, with GNU `L` and pax `path` long names) into a folder.
//!
//! This is how a source tree, a vendored registry or a compiler sysroot reaches a
//! SexOS disk as one file: `sexbuild unpack ARCHIVE [DIR]`. Only plain files and
//! folders are written; links and devices are refused, and so is any name that
//! would leave DIR.

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

const BLOCK: usize = 512;

/// What one `unpack` wrote.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Unpacked {
    pub files: u64,
    pub folders: u64,
    pub bytes: u64,
}

fn bad(text: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, text)
}

/// A number field: octal text, or GNU base-256 when the top bit of the first byte is set.
fn number(field: &[u8]) -> io::Result<u64> {
    if field[0] & 0x80 != 0 {
        return Ok(field[1..].iter().fold(u64::from(field[0] & 0x7f), |n, b| (n << 8) | u64::from(*b)));
    }
    let text: Vec<u8> = field.iter().copied().take_while(|b| *b != 0).filter(|b| *b != b' ').collect();
    text.iter().try_fold(0u64, |n, b| match b {
        b'0'..=b'7' => Ok((n << 3) | u64::from(b - b'0')),
        _ => Err(bad(format!("tar number field is not octal: {:?}", String::from_utf8_lossy(field)))),
    })
}

fn text(field: &[u8]) -> String {
    String::from_utf8_lossy(&field[..field.iter().position(|b| *b == 0).unwrap_or(field.len())]).into_owned()
}

/// `name` under `root`, refusing absolute parts and `..`.
fn inside(root: &Path, name: &str) -> io::Result<PathBuf> {
    let mut out = root.to_path_buf();
    for part in Path::new(name).components() {
        match part {
            Component::Normal(part) => out.push(part),
            Component::CurDir | Component::RootDir => {}
            _ => return Err(bad(format!("tar entry leaves the folder: {name}"))),
        }
    }
    Ok(out)
}

fn read_body(input: &mut impl Read, size: u64) -> io::Result<Vec<u8>> {
    let mut body = vec![0u8; size as usize];
    input.read_exact(&mut body)?;
    skip_padding(input, size)?;
    Ok(body)
}

fn skip_padding(input: &mut impl Read, size: u64) -> io::Result<()> {
    let pad = (BLOCK - (size as usize % BLOCK)) % BLOCK;
    input.read_exact(&mut [0u8; BLOCK][..pad])
}

/// The `path` record of a pax extended header, if it has one.
fn pax_path(body: &[u8]) -> Option<String> {
    let mut rest = body;
    while !rest.is_empty() {
        let space = rest.iter().position(|b| *b == b' ')?;
        let length: usize = std::str::from_utf8(&rest[..space]).ok()?.parse().ok()?;
        if length <= space || length > rest.len() {
            return None;
        }
        let record = &rest[space + 1..length - 1];
        if let Some(value) = record.strip_prefix(b"path=") {
            return Some(String::from_utf8_lossy(value).into_owned());
        }
        rest = &rest[length..];
    }
    None
}

/// Unpack the archive read from `input` into `root` (created if missing).
pub fn unpack(mut input: impl Read, root: &Path) -> io::Result<Unpacked> {
    fs::create_dir_all(root)?;
    let mut done = Unpacked::default();
    let mut long_name: Option<String> = None;
    let mut header = [0u8; BLOCK];
    let mut chunk = vec![0u8; 1 << 20];
    loop {
        match input.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error),
        }
        if header.iter().all(|b| *b == 0) {
            break;
        }
        let stored = number(&header[148..156])?;
        let sum: u64 = header.iter().enumerate().map(|(i, b)| if (148..156).contains(&i) { 32 } else { u64::from(*b) }).sum();
        if stored != sum {
            return Err(bad(format!("tar header checksum is {sum}, the header says {stored}")));
        }
        let size = number(&header[124..136])?;
        let kind = header[156];
        match kind {
            b'L' => {
                let body = read_body(&mut input, size)?;
                long_name = Some(text(&body));
                continue;
            }
            b'x' => {
                let body = read_body(&mut input, size)?;
                if let Some(path) = pax_path(&body) {
                    long_name = Some(path);
                }
                continue;
            }
            b'g' => {
                read_body(&mut input, size)?;
                continue;
            }
            _ => {}
        }
        let name = long_name.take().unwrap_or_else(|| {
            let (name, prefix) = (text(&header[0..100]), text(&header[345..500]));
            if &header[257..262] == b"ustar" && !prefix.is_empty() { format!("{prefix}/{name}") } else { name }
        });
        let path = inside(root, &name)?;
        match kind {
            b'5' => {
                fs::create_dir_all(&path)?;
                done.folders += 1;
            }
            0 | b'0' | b'7' => {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut file = fs::File::create(&path)?;
                let mut left = size;
                while left > 0 {
                    let take = left.min(chunk.len() as u64) as usize;
                    input.read_exact(&mut chunk[..take])?;
                    file.write_all(&chunk[..take])?;
                    left -= take as u64;
                }
                skip_padding(&mut input, size)?;
                done.files += 1;
                done.bytes += size;
            }
            other => return Err(bad(format!("tar entry {name} has kind {:?}; only files and folders unpack", other as char))),
        }
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, kind: u8, body: &[u8]) -> Vec<u8> {
        let mut header = [0u8; BLOCK];
        header[..name.len()].copy_from_slice(name.as_bytes());
        header[100..108].copy_from_slice(b"0000644\0");
        header[124..136].copy_from_slice(format!("{:011o}\0", body.len()).as_bytes());
        header[156] = kind;
        header[257..263].copy_from_slice(b"ustar\0");
        let sum: u32 = header.iter().enumerate().map(|(i, b)| if (148..156).contains(&i) { 32 } else { u32::from(*b) }).sum();
        header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        let mut out = header.to_vec();
        out.extend_from_slice(body);
        out.resize(out.len() + (BLOCK - body.len() % BLOCK) % BLOCK, 0);
        out
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sexbuild-tar-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn unpacks_files_folders_and_long_names() {
        let long = format!("deep/{}/file.rs", "n".repeat(140));
        let mut archive = entry("src/", b'5', b"");
        archive.extend(entry("src/main.rs", b'0', b"fn main() {}\n"));
        archive.extend(entry("././@LongLink", b'L', format!("{long}\0").as_bytes()));
        archive.extend(entry("short", b'0', &[7u8; 600]));
        let record = "21 path=pax/name.txt\n";
        archive.extend(entry("PaxHeader", b'x', record.as_bytes()));
        archive.extend(entry("ignored", b'0', b"pax"));
        archive.extend([0u8; 2 * BLOCK]);
        let dir = scratch("ok");
        let done = unpack(&archive[..], &dir).unwrap();
        assert_eq!(done, Unpacked { files: 3, folders: 1, bytes: 13 + 600 + 3 });
        assert_eq!(fs::read(dir.join("src/main.rs")).unwrap(), b"fn main() {}\n");
        assert_eq!(fs::read(dir.join(&long)).unwrap(), vec![7u8; 600]);
        assert_eq!(fs::read(dir.join("pax/name.txt")).unwrap(), b"pax");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn refuses_escapes_links_and_bad_sums() {
        let dir = scratch("bad");
        assert!(unpack(&entry("../out", b'0', b"x")[..], &dir).is_err());
        assert!(unpack(&entry("link", b'2', b"")[..], &dir).is_err());
        let mut broken = entry("a", b'0', b"x");
        broken[0] = b'b';
        assert!(unpack(&broken[..], &dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
