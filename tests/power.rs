// Power ABI encodings, EISA ids and the table-only \_S5 reader, on the host.
const SLOT_SHELL: u64 = 0;
fn pdx_call(_: u64, _: u64, _: u64, _: u64, _: u64) -> (u64, u64) { (0, 0) }
mod shell_ready { pub const SHELL_PD_ID: u32 = 3; }
#[path = "../crates/sex-pdx/src/app_catalog.rs"]
mod app_catalog;
#[path = "../crates/sex-pdx/src/power.rs"]
mod power;
#[path = "../crates/sex-pdx/src/system_stats.rs"]
mod system_stats;
