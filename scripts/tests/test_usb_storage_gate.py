# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for `scripts/usb_storage_gate.py` serial-log patterns and disk tracking."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import usb_storage_gate as gate  # noqa: E402


class FakeGuest:
    """Minimal simulated QEMU + serial stream for exercising `usb_storage_gate.main()`."""

    def __init__(
        self,
        *,
        stick1_disk: int = 0,
        stick2_disk: int = 1,
        stick2_gone_line: str | None = None,
        reader_disk: int = 2,
        reader_disk2: int = 0,
    ) -> None:
        self.stick1_disk = stick1_disk
        self.stick2_disk = stick2_disk
        self.stick2_gone_line = stick2_gone_line
        self.reader_disk = reader_disk
        self.reader_disk2 = reader_disk2
        self.log = "[app.private.retired] target=41 \n"
        self.typed: list[str] = []
        self.stopped = False

    def _emit(self, line: str) -> None:
        self.log += line + "\n"

    def _flush_command(self) -> None:
        cmd = "".join(self.typed)
        self.typed.clear()
        if cmd == "ls /media/FLOPPY":
            self._emit("[spindle.fs.line] HELLO.TXT  17")
            self._emit("[spindle.fs.result] kind=2 status=0")
        elif cmd == "cat /media/FLOPPY/hello.txt":
            self._emit("[spindle.fs.cat] hello from fat12")
        elif cmd == "write /media/FLOPPY/from-usb.txt written over usb":
            self._emit("[spindle.fs.result] kind=8 status=0")
        elif cmd == "cat /media/FLOPPY/from-usb.txt":
            self._emit("[spindle.fs.cat] written over usb")
        elif cmd == "unmount FLOPPY":
            self._emit("[spindle.fs.line] Safe to remove.")

    def key(self, code: str) -> None:
        if code == "ret":
            self._flush_command()
            return
        rev = {"spc": " ", "slash": "/", "dot": ".", "minus": "-"}
        self.typed.append(rev.get(code, code))

    def cmd(self, name: str, args: dict | None = None) -> object:
        args = args or {}
        if name == "send-key":
            keys = [k["data"] for k in args["keys"]]
            code = keys[-1]
            shifted = "shift" in keys
            if shifted and code == "semicolon":
                self.typed.append(":")
            elif shifted and code == "minus":
                self.typed.append("_")
            elif shifted:
                self.typed.append(code.upper())
            return {}
        if name == "device_add":
            dev_id = args.get("id")
            if dev_id == "stick":
                d = self.stick1_disk
                self._emit(
                    f'[sexusb.storage] slot=1 disk={d} name="QEMU QEMU HARDDISK" '
                    f"block=512 sectors=2880 mib=1 read_only=0 iface=1 removable=0"
                )
                self._emit(
                    f"[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 "
                    f"start=0 read_only=0 locked=0 source=usb disk={d}"
                )
            elif dev_id == "stick2":
                d = self.stick2_disk
                self._emit(
                    f'[sexusb.storage] slot=2 disk={d} name="QEMU QEMU HARDDISK" '
                    f"block=512 sectors=2880 mib=1 read_only=0 iface=1 removable=0"
                )
                self._emit(
                    f"[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 "
                    f"start=0 read_only=0 locked=0 source=usb disk={d}"
                )
            elif dev_id == "reader":
                d = self.reader_disk
                self._emit(
                    f'[sexusb.storage] slot=3 disk={d} name="QEMU QEMU HARDDISK" '
                    f"block=512 sectors=2880 mib=1 read_only=0 iface=1 removable=1"
                )
                self._emit(
                    f"[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 "
                    f"start=0 read_only=0 locked=0 source=usb disk={d}"
                )
            return {}
        if name == "device_del":
            dev_id = args.get("id")
            if dev_id == "stick":
                self._emit(f"[sexusb.storage.gone] disk={self.stick1_disk} generation=1 why=unplugged")
            elif dev_id == "stick2":
                line = (
                    self.stick2_gone_line
                    if self.stick2_gone_line is not None
                    else f"[files.media.usb.gone] name=FLOPPY disk={self.stick2_disk}"
                )
                if line:
                    self._emit(line)
                self._emit(f"[sexusb.storage.gone] disk={self.stick2_disk} generation=2 why=unplugged")
            elif dev_id == "reader":
                self._emit(f"[sexusb.storage.gone] disk={self.reader_disk2} generation=5 why=unplugged")
            return {}
        if name == "query-block":
            return [{"inserted": {"node-name": "stickdrive"}, "qdev": "card0"}]
        if name == "blockdev-remove-medium":
            d = self.reader_disk
            self._emit(f"[sexusb.storage.gone] disk={d} generation=3 why=card_out")
            self._emit(f"[files.media.usb.gone] name=FLOPPY disk={d}")
            return {}
        if name == "blockdev-close-tray":
            d = self.reader_disk2
            self._emit("[sexusb.storage.media] slot=3 medium=Ready mounted=1 inserted=2 removed=1 polls=4")
            self._emit(
                f"[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 "
                f"start=0 read_only=0 locked=0 source=usb disk={d}"
            )
            return {}
        return {}

    def wait(self, pattern: str, start: int = 0, timeout: int = 60) -> re.Match[str]:
        match = re.search(pattern, self.log[start:])
        if match is None:
            raise TimeoutError(f"usbstick: {pattern}")
        return match

    def boot_dict(self) -> dict[str, object]:
        def stop() -> None:
            self.stopped = True

        return {
            "text": lambda: self.log,
            "q": self,
            "wait": self.wait,
            "focus": lambda _sid: None,
            "stop": stop,
        }


def run_simulated_gate(guest: FakeGuest) -> None:
    """Invoke `usb_storage_gate.main()` against `guest` without touching QEMU."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        iso = root / "test.iso"
        iso.write_bytes(b"")
        src = root / "source.img"
        src.write_bytes(b"")
        out = root / "out"
        argv = [
            "usb_storage_gate.py",
            "--iso",
            str(iso),
            "--source-disk",
            str(src),
            "--out",
            str(out),
        ]
        stdout = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch("quil_autosave_gate.boot", return_value=guest.boot_dict()),
            mock.patch("usb_storage_gate.time.sleep", return_value=None),
            mock.patch("usb_storage_gate.shutil.which", return_value=None),
            contextlib.redirect_stdout(stdout),
        ):
            gate.main()
        assert guest.stopped


class UsbStorageGatePatternTests(unittest.TestCase):
    """Validate serial regexes across disk indices and invalid/malformed lines."""

    def test_merge_group_replug_usb_gone_disk_1_matches(self) -> None:
        merge_group_serial = (
            '[sexusb.storage] slot=1 disk=0 name="QEMU QEMU HARDDISK" block=512 sectors=2880 mib=1 read_only=0 iface=1 removable=0\n'
            "[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 start=0 read_only=0 locked=0 source=usb disk=0\n"
            "[sexusb.storage.gone] disk=0 generation=1 why=unplugged\n"
            '[sexusb.storage] slot=2 disk=1 name="QEMU QEMU HARDDISK" block=512 sectors=2880 mib=1 read_only=0 iface=1 removable=0\n'
            "[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 start=0 read_only=0 locked=0 source=usb disk=1\n"
            "[files.media.usb.gone] name=FLOPPY disk=1\n"
        )
        self.assertEqual(gate.parse_disk_event("files_usb_gone", merge_group_serial), 1)
        self.assertEqual(gate.parse_disk_event("files_usb_gone", merge_group_serial, disk=1), 1)

    def test_files_usb_gone_valid_disk_indices(self) -> None:
        for disk in (0, 1, 12):
            line = f"[files.media.usb.gone] name=FLOPPY disk={disk}\n"
            with self.subTest(disk=disk):
                self.assertEqual(gate.parse_disk_event("files_usb_gone", line), disk)
                self.assertEqual(gate.parse_disk_event("files_usb_gone", line, disk=disk), disk)

    def test_files_usb_gone_rejects_missing_non_numeric_and_wrong_name(self) -> None:
        bad_lines = [
            ("missing_disk", "[files.media.usb.gone] name=FLOPPY\n"),
            ("empty_disk", "[files.media.usb.gone] name=FLOPPY disk=\n"),
            ("non_numeric", "[files.media.usb.gone] name=FLOPPY disk=abc\n"),
            ("trailing_alpha", "[files.media.usb.gone] name=FLOPPY disk=12abc\n"),
            ("negative", "[files.media.usb.gone] name=FLOPPY disk=-1\n"),
            ("wrong_name", "[files.media.usb.gone] name=OTHER disk=1\n"),
            ("wrong_name_prefix", "[files.media.usb.gone] name=FLOPPY2 disk=1\n"),
        ]
        for label, line in bad_lines:
            with self.subTest(label=label):
                self.assertIsNone(gate.parse_disk_event("files_usb_gone", line))

    def test_twin_disk_patterns_accept_multi_indices_and_reject_garbage(self) -> None:
        valid_cases = [
            ("sexusb_storage", '[sexusb.storage] slot=4 disk={d} name="QEMU QEMU HARDDISK" block=512 sectors=2880 mib=1'),
            ("sexusb_reader", '[sexusb.storage] slot=5 disk={d} name="QEMU QEMU HARDDISK" block=512 sectors=2880 removable=1'),
            ("sexusb_gone", "[sexusb.storage.gone] disk={d} generation=7 why=unplugged"),
            ("sexusb_card_out", "[sexusb.storage.gone] disk={d} generation=8 why=card_out"),
            ("sexusb_unplugged", "[sexusb.storage.gone] disk={d} generation=9 why=unplugged"),
            ("files_mounted", "[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 start=0 read_only=0 locked=0 source=usb disk={d}"),
        ]
        for kind, template in valid_cases:
            for disk in (0, 1, 12):
                line = template.format(d=disk) + "\n"
                with self.subTest(kind=kind, disk=disk):
                    self.assertEqual(gate.parse_disk_event(kind, line), disk)
                    self.assertEqual(gate.parse_disk_event(kind, line, disk=disk), disk)
            for bad in ("", "abc", "-1", "12abc"):
                line = template.format(d=bad) + "\n"
                with self.subTest(kind=kind, bad=bad):
                    self.assertIsNone(gate.parse_disk_event(kind, line))

        self.assertIsNone(
            gate.parse_disk_event(
                "files_mounted",
                "[files.media.mounted] name=FLOPPY format=FAT12 sectors=2880 source=usb\n",
            )
        )
        self.assertIsNone(
            gate.parse_disk_event(
                "files_mounted",
                "[files.media.mounted] name=OTHER format=FAT12 sectors=2880 source=usb disk=1\n",
            )
        )

    def test_exact_disk_matching_avoids_prefix_collision_and_validates_arg(self) -> None:
        self.assertIsNone(gate.parse_disk_event("files_usb_gone", "[files.media.usb.gone] name=FLOPPY disk=12\n", disk=1))
        self.assertIsNone(gate.parse_disk_event("files_usb_gone", "[files.media.usb.gone] name=FLOPPY disk=0\n", disk=1))
        for bad_disk in (-1, "1", True, 1.5):
            with self.subTest(bad_disk=bad_disk):
                with self.assertRaises(ValueError):
                    gate.disk_pattern("files_usb_gone", disk=bad_disk)  # type: ignore[arg-type]


class UsbStorageGateFlowTests(unittest.TestCase):
    """End-to-end simulated `main()` runs reproducing the merge_group failure and fixes."""

    def test_replug_with_disk_1_passes_gate(self) -> None:
        run_simulated_gate(FakeGuest(stick1_disk=0, stick2_disk=1, reader_disk=2, reader_disk2=0))

    def test_non_zero_disk_indices_throughout_pass_gate(self) -> None:
        run_simulated_gate(FakeGuest(stick1_disk=1, stick2_disk=12, reader_disk=3, reader_disk2=4))

    def test_bad_or_mismatched_usb_gone_fails_gate(self) -> None:
        bad_lines = [
            "[files.media.usb.gone] name=FLOPPY disk=0",  # mismatched against stick2 disk=1
            "[files.media.usb.gone] name=FLOPPY",
            "[files.media.usb.gone] name=FLOPPY disk=abc",
            "[files.media.usb.gone] name=OTHER disk=1",
        ]
        for line in bad_lines:
            with self.subTest(line=line):
                with self.assertRaises(TimeoutError):
                    run_simulated_gate(FakeGuest(stick1_disk=0, stick2_disk=1, stick2_gone_line=line))


if __name__ == "__main__":
    unittest.main()
