//! The SD card slot (`BLOCK_SD_*`) is served beside the internal disk in SexDrive. Its
//! operations must never be the internal disk's numbers, so a request meant for a
//! removable card can't read, write or flush the daily store (mw5 N6 review).

use sex_pdx::*;

#[test]
fn sd_card_ops_never_alias_internal_disk_ops() {
    let internal = [
        BLOCK_READ, BLOCK_WRITE, BLOCK_SYNC, BLOCK_CAPACITY, BLOCK_RAW_READ, BLOCK_RAW_WRITE,
        BLOCK_LAYOUT, BLOCK_SHUTDOWN, BLOCK_READ_DEVICE, BLOCK_CMD_RUN,
    ];
    let sd = [BLOCK_SD_STATUS, BLOCK_SD_READ, BLOCK_SD_WRITE, BLOCK_SD_SYNC, BLOCK_SD_EJECT];
    for op in sd {
        assert!(!internal.contains(&op), "SD op {op} is also an internal-disk op");
    }
    let mut all = sd.to_vec();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), sd.len(), "SD ops must be distinct");
}
