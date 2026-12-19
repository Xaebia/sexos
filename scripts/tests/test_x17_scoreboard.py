#!/usr/bin/env python3
"""x17 SexOS-vs-Linux scoreboard (tools/bench/x17/scores.py): parsing both sides' logs,
the table spliced into SCOREBOARD.md, and regression alerts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'bench' / 'x17'))
import scores  # noqa: E402

SEXOS = """remote> score boot
score boot firmware_ms=4100 kernel_to_desktop_ms=1900 desktop_ms=6000 tsc_mhz=2304
remote> sweep sched
sweep sched (N=64, tsc~2304 MHz):
  null_sys   p50=   410 (  177ns) p95=   500 p99=   600 (  260ns) max=   900
  get_ticks  p50=   300 (  130ns) p95=   300 p99=   300 (  130ns) max=   400
  sys_yield  p50=   900 (  390ns) p95=  1000 p99=  1100 (  477ns) max=  2000
remote> sweep ipc
  pdx102     p50=  4600 ( 1996ns) p95=  5000 p99=  6000 ( 2604ns) max= 9000
remote> sweep disk /data/zebra/model.gguf
sweep disk: /data/zebra/model.gguf (2048 MiB, whole file, read-only):
  whole    2097152 KiB in 8400ms ->  249661 KiB/s (243.8 MiB/s) p50=125000us p99=140000us
remote> run zebra info @/data/zebra/model2.gguf
[std.err] [zebra] read @/data/zebra/model2.gguf: 1925 MiB in 3.7 s
remote> sweep copy /data/bench-copy.bin
  copy     65536 KiB in    128ms ->  512000 KiB/s (500.0 MiB/s)
remote> score compile
[sexbuild.compile] compile_ms=420 merkle_ms=12 merkle_files=14 dag_seq_ms=1200 dag_parallel_ms=320 cached_restore_ms=1 speedup_x100=375 parallel_jobs=10
remote> sweep save /data
sweep save: 16 rounds in /data (microseconds, median / slowest):
  refused        20 /       40
  save          900 /     2000
remote> fetch http://192.168.1.20:8177/bench-256m.bin /data/bench-download.bin
Saved 268435456 bytes in 20000 ms (13107 KiB/s)
remote> score launch jot [jot.ready]
score launch name=jot us=180000 ms=180
score launch name=jot us=120000 ms=120
score launch name=jot us=125000 ms=125
remote> hw display.frame.meter
[display.frame.meter] frames=640 last_ms=3 p50=3 p95=5 p99=8 max_ms=20 slow=1
remote> score idle
score idle pct_x10=987 cores=16 over_ms=2000
remote> score mem
score mem free_mib=30000 kernel_heap_kib=9000 programs_mib=600 programs_peak_mib=700
remote> score power
score power mw=9000 samples=6 remaining_mwh=60000 on_battery=1
[score.power] idle_mw=9000 rapl_mw=3200 samples=6 bright=50 dgpu=off epp=balanced
[score.power.wifi] wifi_ps=powersave wakeups_per_s=85 deep_c_pct=91
remote> score power video 30
score power.video mw=14500 samples=15 remaining_mwh=59800 on_battery=1
[score.power.video] video_mw=14500 rapl_mw=7800 samples=15 bright=50 dgpu=off epp=balanced
[score.power.wifi] wifi_ps=powersave wakeups_per_s=140 deep_c_pct=78
"""

LINUX = """[facts] kernel=6.17.0-5-generic distro=Ubuntu_25.10
[facts] mem_total_kib=32505856
[boot.raw] Startup finished in 4.200s (firmware) + 1.000s (loader) + 1.500s (kernel) + 2.000s (initrd) + 8.300s (userspace) = 17.000s
[boot] firmware_ms=4200
[boot] loader_ms=1000
[boot] kernel_ms=1500
[boot] initrd_ms=2000
[boot] userspace_ms=8300
[boot] total_ms=17000
[micro] name=tsc khz=2304000
[micro] name=null_syscall p50_cyc=190 p50_ns=82 p99_cyc=260 p99_ns=113
[micro] name=yield p50_cyc=492 p50_ns=213 p99_cyc=528 p99_ns=229
[micro] name=ipc_pipe p50_cyc=9000 p50_ns=3900 p99_cyc=18000 p99_ns=7800
[micro] name=ipc_futex p50_cyc=5000 p50_ns=2170 p99_cyc=9000 p99_ns=3900
[micro] name=disk_read bytes=2147483648 ms=1100 mib_s_x10=18618
[micro] name=file_copy bytes=67108864 ms=160 mib_s_x10=4000
[compile] ms=950
[micro] name=small_save p50_us=600 max_us=1400
[wifi] bytes=268435456 ms=8000
[launch] name=editor median_ms_x10=4100 runs=5
[mem] used_mib=2100
[idle] pct_x10=991
[idle] wakeups_per_s=420
[power] mw=11000 samples=12 brightness=200 rapl_mw=4500
[video_power] mw=18000 samples=12 brightness=200 rapl_mw=10500 player=mpv
"""


class X17Scoreboard(unittest.TestCase):
    def test_sexos_log(self):
        r = scores.parse_sexos(SEXOS)
        m = r['metrics']
        self.assertEqual(r['extra']['power_wifi_ps'], 'powersave')
        self.assertEqual(r['extra']['deep_c_pct'], 78)
        self.assertEqual(m['wakeups_per_s'], 85)
        self.assertEqual(m['boot_ms'], 6000)
        self.assertEqual(m['boot_os_ms'], 1900)
        self.assertEqual(m['launch_editor_ms'], 125.0)
        self.assertEqual(m['null_syscall_ns'], 177)
        self.assertEqual(m['yield_ns'], 390)
        self.assertEqual(m['ipc_roundtrip_ns'], 1996)
        self.assertEqual(m['disk_read_shared_mib_s'], 243.8)
        self.assertEqual(m['disk_read_mib_s'], 520.3)
        self.assertEqual(m['file_copy_mib_s'], 500.0)
        self.assertEqual(m['compile_ms'], 420)
        self.assertEqual(m['small_save_us'], 900)
        self.assertEqual(m['wifi_mib_s'], 12.8)
        self.assertEqual(m['frame_p50_ms'], 3)
        self.assertEqual(m['idle_pct'], 98.7)
        self.assertEqual(m['idle_power_mw'], 9000)
        self.assertEqual(m['video_power_mw'], 14500)
        self.assertEqual(m['rapl_idle_w'], 3.2)
        self.assertEqual(m['rapl_video_w'], 7.8)

    def test_power_on_ac_is_not_a_reading(self):
        m = scores.parse_sexos('score power mw=40000 samples=6 remaining_mwh=1 on_battery=0\n')['metrics']
        self.assertNotIn('idle_power_mw', m)

    def test_linux_log(self):
        r = scores.parse_linux(LINUX)
        m = r['metrics']
        self.assertEqual(m['boot_ms'], 17000)
        self.assertEqual(m['boot_os_ms'], 11800)
        self.assertEqual(m['launch_editor_ms'], 410)
        self.assertEqual(m['ipc_roundtrip_ns'], 3900)
        self.assertEqual(m['disk_read_mib_s'], 1861.8)
        self.assertEqual(m['file_copy_mib_s'], 400.0)
        self.assertEqual(m['compile_ms'], 950)
        self.assertEqual(m['wifi_mib_s'], 32.0)
        self.assertEqual(m['mem_used_mib'], 2100)
        self.assertEqual(m['idle_power_mw'], 11000)
        self.assertEqual(m['video_power_mw'], 18000)
        self.assertEqual(m['rapl_idle_w'], 4.5)
        self.assertEqual(m['rapl_video_w'], 10.5)
        self.assertEqual(m['wakeups_per_s'], 420)
        self.assertEqual(r['extra']['mem_total_mib'], 31744)
        self.assertEqual(r['facts']['distro'], 'Ubuntu_25.10')

    def test_board_splices_and_alerts(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            s = scores.parse_sexos(SEXOS); s.update(when='2026-12-06', image='test/x17-400')
            l = scores.parse_linux(LINUX); l['when'] = '2026-12-06'
            (d / 's.json').write_text(json.dumps(s)); (d / 'l.json').write_text(json.dumps(l))
            board = d / 'SCOREBOARD.md'
            board.write_text('# SexOS vs Linux Scoreboard\n\nKVM table stays.\n')
            old = dict(s['metrics'], boot_ms=4000)  # this run boots 50% slower than before
            (d / 'h.jsonl').write_text(''.join(json.dumps({'metrics': old}) + '\n' for _ in range(3)))
            args = ['board', '--sexos', str(d / 's.json'), '--linux', str(d / 'l.json'), '--history', str(d / 'h.jsonl'),
                    '--scoreboard', str(board), '--alerts', str(d / 'a.md'), '--record']
            scores.main(args)
            text = board.read_text()
            self.assertIn('KVM table stays.', text)
            self.assertIn('| Power-on to desktop (ms) | 6,000 | 17,000 | **2.83× ahead** |', text)
            self.assertIn('| Editor launch to first frame (ms) | 125 | 410 |', text)
            self.assertIn('| Memory in use at the desktop (MiB) | 1,744 | 2,100 |', text)
            self.assertIn('Big file read by a program, cold (MiB/s) | 520.3 | 1,861.8 | 3.58× behind', text)
            self.assertIn('Files shared-region path (64 KiB pieces) (MiB/s) | 243.8 | — | — |', text)
            self.assertIn('| File copy throughput (Loom / sexfs batch) (MiB/s) | 500 | 400 | **1.25× ahead** |', text)
            self.assertIn('| Workspace compile time (sexbuild) (ms) | 420 | 950 | **2.26× ahead** |', text)
            self.assertIn('| Video playback power on battery (mW) | 14,500 | 18,000 | **1.24× ahead** |', text)
            self.assertIn('| RAPL pkg watts (idle) (W) | 3.20 | 4.50 | **1.41× ahead** |', text)
            self.assertIn('| RAPL pkg watts (video) (W) | 7.80 | 10.5 | **1.35× ahead** |', text)
            self.assertIn('| Idle wakeups (/s) | 85 | 420 | **4.94× ahead** |', text)
            alerts = (d / 'a.md').read_text()
            self.assertIn('Power-on to desktop', alerts)
            self.assertIn('Owner: Quiet boot / kernel', alerts)
            self.assertNotIn('Null syscall', alerts)
            self.assertEqual(len((d / 'h.jsonl').read_text().splitlines()), 4)
            scores.main(args[:-3])  # a second board run replaces the section, never doubles it
            self.assertEqual(board.read_text().count(scores.BEGIN), 1)

    def test_upgraded_machine_preserves_existing_scoreboard_history_and_defaults(self):
        # Rule 1: pre-MW5 logs, partial history entries, and existing KVM rows survive cleanly.
        legacy_log = (
            'remote> score power\n'
            'score power mw=11200 samples=4 remaining_mwh=55000 on_battery=1\n'
            '[score.power] idle_mw=11200 rapl_mw=4100 samples=4 bright=60 dgpu=off epp=balanced\n'
            '[score.power.wifi] wifi_ps=unknown(link-only)\n'
        )
        parsed = scores.parse_sexos(legacy_log)
        self.assertEqual(parsed['metrics']['idle_power_mw'], 11200)
        self.assertEqual(parsed['extra']['power_wifi_ps'], 'unknown(link-only)')
        self.assertNotIn('wakeups_per_s', parsed['metrics'])
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            parsed.update(when='2026-12-18', image='test/upgrade')
            (d / 's.json').write_text(json.dumps(parsed))
            board = d / 'SCOREBOARD.md'
            board.write_text('# Header\n| Boot | 4.0 |\n')
            prior = json.dumps({'when': '2026-12-10', 'metrics': {'boot_ms': 6000, 'idle_power_mw': 11000}})
            (d / 'h.jsonl').write_text(prior + '\n')
            scores.main(['board', '--sexos', str(d / 's.json'), '--history', str(d / 'h.jsonl'),
                         '--scoreboard', str(board), '--record'])
            rows = (d / 'h.jsonl').read_text().splitlines()
            self.assertEqual(len(rows), 2)
            self.assertEqual(json.loads(rows[0])['when'], '2026-12-10')
            self.assertIn('| Boot | 4.0 |', board.read_text())


if __name__ == '__main__':
    unittest.main()
