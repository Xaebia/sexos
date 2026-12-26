"""Host tests of the standalone sexnet helper modules and live web service.

Each module is plain `no_std`-compatible Rust with its own `#[cfg(test)]` suite;
this compiles the exact file with `rustc --test` and runs it. It also compiles
`servers/sexnet/src/web.rs` directly against `sex-net`, `sex-tls`,
`leeloo-keychain`, `sex-ntp`, and a host `sex_pdx` region/tick stub.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / 'servers' / 'sexnet' / 'src'
CRATES = ROOT / 'crates'
MODULES = ('dns_cache', 'doh_doq', 'loopback', 'portal', 'qos_shaper', 'tcp_autotune', 'vpn_policy',)


class SexnetHelperModules(unittest.TestCase):
    def test_module_suites_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in MODULES:
                with self.subTest(module=name):
                    binary = Path(tmp) / name
                    subprocess.run(
                        ['rustc', '--edition=2021', '--test', '-C', 'overflow-checks=on',
                         str(SERVER / f'{name}.rs'), '-o', str(binary)],
                        check=True, capture_output=True, text=True)
                    run = subprocess.run([str(binary), '-q'], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_web_service_suite_passes(self):
        target_dir = Path(os.environ.get('CARGO_TARGET_DIR', '/tmp/sexos-mw3-sys'))
        env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
        subprocess.run(
            ['cargo', 'build', '-p', 'sex-net', '-p', 'sex-print', '-p', 'sex-tls', '--features', 'sex-tls/open-web',
             '-p', 'leeloo-keychain', '-p', 'sex-ntp', '-p', 'sex-config', '-p', 'sex-net-config'],
            cwd=ROOT, env=env, check=True, capture_output=True, text=True)

        debug_dir = target_dir / 'debug'
        deps_dir = debug_dir / 'deps'
        sex_config_rlib = debug_dir / 'libsex_config.rlib'
        sex_net_config_rlib = debug_dir / 'libsex_net_config.rlib'

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_rs = tmp_path / 'sex_pdx_stub.rs'
            stub_rs.write_text(f"""
pub extern crate sex_config;
pub extern crate sex_net_config;
pub mod config {{
    pub use sex_config as schema;
}}
pub use sex_net_config as network_config;

#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/app_catalog.rs"]
pub mod app_catalog;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/browser_sources.rs"]
pub mod browser_sources;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/memory_region.rs"]
pub mod memory_region;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/program_pool.rs"]
pub mod program_pool;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/web.rs"]
pub mod web;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/network_job.rs"]
pub mod network_job;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/network_time.rs"]
pub mod network_time;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/clock_source.rs"]
pub mod clock_source;
#[allow(dead_code)]
#[path = "{CRATES}/sex-pdx/src/entropy_source.rs"]
pub mod entropy_source;

use core::cell::Cell;
use std::cell::RefCell;

std::thread_local! {{
    static TICKS: Cell<u64> = const {{ Cell::new(1) }};
    static REGIONS: RefCell<Vec<[u8; web::REGION_BYTES]>> = RefCell::new(vec![[0; web::REGION_BYTES]; 64]);
}}

pub fn get_ticks() -> u64 {{ TICKS.with(|t| t.get()) }}
pub fn set_ticks(t: u64) {{ TICKS.with(|c| c.set(t)); }}

pub fn memory_region_view(slot: u64, _offset: u64, _length: u64, _rights: u8) -> Result<memory_region::RegionView, u64> {{
    let idx = if slot >= web::PROVIDER_SLOT_BASE && slot < web::PROVIDER_SLOT_BASE + web::PROGRAM_INDEX_BASE as u64 {{
        (slot - web::PROVIDER_SLOT_BASE) as usize
    }} else if let Some((row, program_pool::Grant::Provider)) = program_pool::of_slot(program_pool::Holder::Net, slot as usize) {{
        web::PROGRAM_INDEX_BASE + row
    }} else {{
        return Err(1);
    }};
    if idx >= 64 {{ return Err(1); }}
    let ptr = REGIONS.with(|r| {{
        let mut guard = r.borrow_mut();
        guard[idx].as_mut_ptr() as u64
    }});
    Ok(memory_region::RegionView {{
        virtual_address: ptr,
        length: web::REGION_BYTES as u64,
        dma_address: None,
        region_id: web::REGION_ID_BASE + idx as u32,
    }})
}}

pub fn entropy_word(_slot: u64) -> Result<entropy_source::Word, u64> {{
    Ok(entropy_source::Word {{ value: 0x1234_5678_9abc_def0, attempts: 1 }})
}}

pub fn clock_snapshot(_slot: u64) -> Result<clock_source::Snapshot, u64> {{
    Ok(clock_source::Snapshot {{ seconds: 1_750_000_000, attempts: 1 }})
}}

pub fn civil_time_ms() -> Result<u64, u64> {{ Ok(1_750_000_000_000) }}
pub fn set_civil_time_ms(_ms: u64) -> Result<(), u64> {{ Ok(()) }}

#[macro_export]
macro_rules! serial_record {{ ($($t:tt)*) => {{ let _ = core::format_args!($($t)*); }}; }}
""", encoding='utf-8')

            pdx_rlib = tmp_path / 'libsex_pdx.rlib'
            build_pdx = subprocess.run(
                ['rustc', '--edition=2021', '--crate-type', 'rlib', '--crate-name', 'sex_pdx',
                 '--extern', f'sex_config={sex_config_rlib}',
                 '--extern', f'sex_net_config={sex_net_config_rlib}',
                 '-L', f'dependency={deps_dir}',
                 str(stub_rs), '-o', str(pdx_rlib)],
                capture_output=True, text=True)
            self.assertEqual(build_pdx.returncode, 0, build_pdx.stderr)

            web_bin = tmp_path / 'web_tests'
            build_web = subprocess.run(
                ['rustc', '--edition=2021', '--test', '-C', 'overflow-checks=on',
                 '--extern', f'sex_pdx={pdx_rlib}',
                 '--extern', f'sex_net={debug_dir / "libsex_net.rlib"}',
                 '--extern', f'sex_print={debug_dir / "libsex_print.rlib"}',
                 '--extern', f'sex_tls={debug_dir / "libsex_tls.rlib"}',
                 '--extern', f'leeloo_keychain={debug_dir / "libleeloo_keychain.rlib"}',
                 '--extern', f'sex_ntp={debug_dir / "libsex_ntp.rlib"}',
                 '-L', f'dependency={deps_dir}',
                 str(SERVER / 'web.rs'), '-o', str(web_bin)],
                capture_output=True, text=True)
            self.assertEqual(build_web.returncode, 0, build_web.stderr)

            run = subprocess.run([str(web_bin)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('; 0 failed;', run.stdout)
            for test_name in (
                'tests::sixteen_slot_plain_resolves_and_same_name_dedup',
                'tests::sixteen_slot_secure_resolves_and_same_name_dedup',
                'tests::quarantine_and_retire_cleanup_slots_sockets_and_resolves',
                'tests::dns_cache_ttl_and_negative_cache_hits',
                'tests::upstream_selection_failover_circuit_breaker_and_doh_doq_wire',
                'tests::mdns_discovery_cache_ttl_and_local_resolve',
            ):
                self.assertIn(f'{test_name} ... ok', run.stdout)


if __name__ == '__main__':
    unittest.main()
