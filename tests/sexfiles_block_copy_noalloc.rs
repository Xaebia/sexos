//! Standalone regression test for SexFiles block-buffer bulk-copy helpers and zero-heap `direct::read`.
//!
//! Run with:
//!   rustc --edition=2021 --test -D warnings -D dangerous_implicit_autorefs tests/sexfiles_block_copy_noalloc.rs -o /tmp/t && /tmp/t

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    let here = Path::new(file!());
    let abs = if here.is_absolute() {
        here.to_path_buf()
    } else {
        std::env::current_dir().expect("cwd").join(here)
    };
    abs.parent()
        .and_then(Path::parent)
        .expect("tests/ parent")
        .to_path_buf()
}

fn extract_fn(source: &str, signature_prefix: &str) -> String {
    let start = source
        .find(signature_prefix)
        .unwrap_or_else(|| panic!("missing `{signature_prefix}`"));
    let open = start
        + source[start..]
            .find('{')
            .unwrap_or_else(|| panic!("missing opening brace for `{signature_prefix}`"));
    let mut depth = 0usize;
    let mut end = open;
    for (offset, ch) in source[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = open + offset + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    assert_eq!(depth, 0, "unbalanced braces for `{signature_prefix}`");
    source[start..end].to_string()
}

fn extract_stmt(source: &str, prefix: &str) -> String {
    let start = source
        .find(prefix)
        .unwrap_or_else(|| panic!("missing `{prefix}`"));
    let mut depth = 0usize;
    let mut end = None;
    for (offset, ch) in source[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            ';' if depth == 0 => {
                end = Some(start + offset + 1);
                break;
            }
            _ => {}
        }
    }
    let end = end.unwrap_or_else(|| panic!("unterminated statement for `{prefix}`"));
    source[start..end].to_string()
}

#[test]
fn zero_volatile_byte_loops_and_bulk_helpers_wired() {
    let root = repo_root();
    let diskfs = fs::read_to_string(root.join("servers/sexfiles/src/backends/diskfs.rs")).unwrap();
    let history = fs::read_to_string(root.join("servers/sexfiles/src/history_disk.rs")).unwrap();
    let boot_mem = fs::read_to_string(root.join("kernel/src/boot_memory.rs")).unwrap();

    for (name, src) in [
        ("servers/sexfiles/src/backends/diskfs.rs", &diskfs),
        ("servers/sexfiles/src/history_disk.rs", &history),
    ] {
        assert!(
            !src.contains("read_volatile"),
            "{name} still contains scalar read_volatile"
        );
        assert!(
            !src.contains("write_volatile"),
            "{name} still contains scalar write_volatile"
        );
    }

    assert!(history.contains("diskfs::copy_from_block_buf(out,va)"));
    assert!(history.contains("diskfs::copy_to_block_buf(va,data)"));

    // Verify SLOT_BLOCK_BUFFER is paired cached WB DRAM (mmio=false), never MMIO.
    assert!(
        boot_mem.contains("(files, drive, sex_pdx::SLOT_BLOCK_BUFFER, sex_pdx::SLOT_BLOCK_BUFFER, 4, sex_pdx::BLOCK_MAX_RUN, true)"),
        "SLOT_BLOCK_BUFFER pairing contract changed"
    );
    let paired_at = extract_fn(&boot_mem, "fn paired_at(");
    assert!(
        paired_at.contains("alias(first, physical, length, true, false)")
            && paired_at.contains("alias(second, physical, length, second_writable, false)"),
        "SLOT_BLOCK_BUFFER must stay mapped as cached WB DRAM (mmio=false)"
    );
}

#[test]
fn direct_read_is_zero_heap_and_preserves_own_guard() {
    let root = repo_root();
    let fs_service = fs::read_to_string(root.join("servers/sexfiles/src/fs_service.rs")).unwrap();

    assert!(
        fs_service.contains("static mut OWN: [u8; w::DATA_MAX]"),
        "OWN TOCTOU guard buffer must remain intact"
    );
    assert!(
        fs_service.contains("const MAX_DIRECT_BLOCKS: usize = (w::DIRECT_MAX / BLOCK as u64) as usize;"),
        "MAX_DIRECT_BLOCKS constant missing"
    );
    assert!(
        fs_service.contains("static mut DIRECT_MAP: [(u64, u64); MAX_DIRECT_BLOCKS]"),
        "static DIRECT_MAP missing"
    );
    assert!(
        fs_service.contains("static mut DIRECT_RUNS: [(u64, u64); MAX_DIRECT_BLOCKS]"),
        "static DIRECT_RUNS missing"
    );

    let direct_read = extract_fn(&fs_service, "pub fn read<D: Device>(");
    for forbidden in [
        "Vec::new",
        "try_reserve_exact",
        ".resize(",
        "runs_of(",
        "(*core::ptr::addr_of_mut!(DIRECT_",
    ] {
        assert!(
            !direct_read.contains(forbidden),
            "direct::read must not contain `{forbidden}`"
        );
    }
    assert!(direct_read.contains("DIRECT_MAP"));
    assert!(direct_read.contains("DIRECT_RUNS"));
    assert!(direct_read.contains("assert!(want <= MAX_DIRECT_BLOCKS);"));
    assert!(direct_read.contains("core::slice::from_raw_parts_mut"));
    assert!(direct_read.contains("runs_into("));
    assert!(direct_read.contains("n > map.len()"));
    assert!(direct_read.contains("super::OWN"));
}

#[test]
fn compiled_production_helpers_behave_correctly() {
    let root = repo_root();
    let diskfs = fs::read_to_string(root.join("servers/sexfiles/src/backends/diskfs.rs")).unwrap();
    let fs_service = fs::read_to_string(root.join("servers/sexfiles/src/fs_service.rs")).unwrap();

    let copy_from = extract_fn(&diskfs, "pub(crate) unsafe fn copy_from_block_buf(");
    let copy_to = extract_fn(&diskfs, "pub(crate) unsafe fn copy_to_block_buf(");
    let fill = extract_fn(&diskfs, "pub(crate) unsafe fn fill_block_buf(");
    let runs_into = extract_fn(&fs_service, "pub fn runs_into<'a>(");
    let direct_read = extract_fn(&fs_service, "pub fn read<D: Device>(");
    let map_slice_stmt = extract_stmt(&direct_read, "let map = ");
    let runs_slice_stmt = extract_stmt(&direct_read, "let runs_buf = ");

    let harness = format!(
        r#"
use core::sync::atomic::Ordering;
const BLOCK: usize = 4096;
const DIRECT_MAX: u64 = 32 << 20;
const MAX_DIRECT_BLOCKS: usize = (DIRECT_MAX / BLOCK as u64) as usize;
static mut DIRECT_MAP: [(u64, u64); MAX_DIRECT_BLOCKS] = [(0, 0); MAX_DIRECT_BLOCKS];
static mut DIRECT_RUNS: [(u64, u64); MAX_DIRECT_BLOCKS] = [(0, 0); MAX_DIRECT_BLOCKS];
static mut RUNS: u64 = 0;

{copy_from}
{copy_to}
{fill}
{runs_into}

#[test]
fn direct_static_slices_compile_without_autoref_and_work() {{
    unsafe {{ RUNS = 0; }}
    for want in [1usize, 6, MAX_DIRECT_BLOCKS] {{
        assert!(want <= MAX_DIRECT_BLOCKS);
        {map_slice_stmt}
        assert_eq!(map.len(), want);
        for (i, slot) in map.iter_mut().enumerate() {{
            *slot = ((i as u64) * 2, i as u64);
        }}
        {runs_slice_stmt}
        assert_eq!(runs_buf.len(), MAX_DIRECT_BLOCKS);
        let got = runs_into(map, runs_buf, |b| Some(b * BLOCK as u64)).unwrap();
        assert_eq!(got.len(), want);
        assert_eq!(got[0], (0, BLOCK as u64));
        assert_eq!(got[want - 1], (((want - 1) as u64 * 2) * BLOCK as u64, BLOCK as u64));
    }}
}}

#[test]
fn bulk_copy_and_fill_roundtrip_with_canaries() {{
    assert_eq!(MAX_DIRECT_BLOCKS, 8192);
    for len in [0usize, 1, 7, 128, 512, 4096] {{
        let mut backing = vec![0xCCu8; len + 64];
        let mut dst = vec![0xDDu8; len + 64];
        let src: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37).wrapping_add(13)) as u8).collect();
        let buf_va = backing[32..32 + len].as_mut_ptr() as u64;

        unsafe {{
            fill_block_buf(buf_va, 0xA5, len);
            assert!(backing[..32].iter().all(|&b| b == 0xCC));
            assert!(backing[32..32 + len].iter().all(|&b| b == 0xA5));
            assert!(backing[32 + len..].iter().all(|&b| b == 0xCC));

            copy_to_block_buf(buf_va, &src);
            assert!(backing[..32].iter().all(|&b| b == 0xCC));
            assert_eq!(&backing[32..32 + len], &src[..]);
            assert!(backing[32 + len..].iter().all(|&b| b == 0xCC));

            copy_from_block_buf(&mut dst[32..32 + len], buf_va);
            assert!(dst[..32].iter().all(|&b| b == 0xDD));
            assert_eq!(&dst[32..32 + len], &src[..]);
            assert!(dst[32 + len..].iter().all(|&b| b == 0xDD));
        }}
    }}

    // 128-byte entry + 384-byte zero tail matches object-table sector writes.
    let mut sector = [0xEEu8; 512];
    let entry: Vec<u8> = (0..128u8).collect();
    let va = sector.as_mut_ptr() as u64;
    unsafe {{
        copy_to_block_buf(va, &entry);
        fill_block_buf(va + 128, 0, 512 - 128);
    }}
    assert_eq!(&sector[..128], &entry[..]);
    assert!(sector[128..].iter().all(|&b| b == 0));
}}

#[test]
fn runs_into_coalesces_splits_and_bounds_checks() {{
    unsafe {{ RUNS = 0; }}
    let mut out = [(0u64, 0u64); 8];

    // Empty map yields empty runs.
    let empty = runs_into(&[], &mut out, |b| Some(b * 4096));
    assert_eq!(empty, Some(&[][..]));

    // Contiguous and split runs.
    let map = [(10, 1), (11, 2), (12, 3), (20, 4), (21, 5), (25, 6)];
    let got = runs_into(&map, &mut out, |b| Some(1000 + b * 4096)).unwrap();
    assert_eq!(
        got,
        &[
            (1000 + 10 * 4096, 3 * 4096),
            (1000 + 20 * 4096, 2 * 4096),
            (1000 + 25 * 4096, 4096),
        ]
    );
    assert_eq!(unsafe {{ RUNS }}, 3);

    // Overflowing fixed buffer returns None cleanly without panicking.
    let mut tiny = [(0u64, 0u64); 2];
    assert_eq!(runs_into(&map, &mut tiny, |b| Some(b * 4096)), None);

    // Unmapped block at a run start returns None (contiguous tail blocks coalesce without querying device).
    assert_eq!(runs_into(&map, &mut out, |b| (b != 20).then_some(b * 4096)), None);

    // Max-capacity 32 MiB alternating read fits inside MAX_DIRECT_BLOCKS.
    let mut big_map = Vec::with_capacity(MAX_DIRECT_BLOCKS);
    for i in 0..MAX_DIRECT_BLOCKS {{
        big_map.push(((i as u64) * 2, i as u64));
    }}
    let mut big_out = vec![(0u64, 0u64); MAX_DIRECT_BLOCKS];
    let got_big = runs_into(&big_map, &mut big_out, |b| Some(b * 4096)).unwrap();
    assert_eq!(got_big.len(), MAX_DIRECT_BLOCKS);
    assert_eq!(got_big[0], (0, 4096));
    assert_eq!(got_big[MAX_DIRECT_BLOCKS - 1], (((MAX_DIRECT_BLOCKS - 1) as u64 * 2) * 4096, 4096));
}}
"#
    );

    let tmp_dir = std::env::temp_dir().join(format!("sexfiles-bulk-copy-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let src_path = tmp_dir.join("extracted.rs");
    let bin_path = tmp_dir.join("extracted");
    fs::write(&src_path, harness).unwrap();

    let status = Command::new("rustc")
        .args([
            "--edition=2021",
            "--test",
            "-D",
            "warnings",
            "-D",
            "dangerous_implicit_autorefs",
            "-D",
            "static_mut_refs",
        ])
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .status()
        .expect("run rustc");
    if !status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        panic!("extracted helpers failed to compile");
    }

    let run = Command::new(&bin_path)
        .arg("--test-threads=1")
        .status()
        .expect("run extracted tests");
    let _ = fs::remove_dir_all(&tmp_dir);
    assert!(run.success(), "extracted helper tests failed");
}
