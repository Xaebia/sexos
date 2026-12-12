#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""SexOS builds and runs a std program: native cargo, rustc and wild, no other machine.

`stage_program_tree.py` packs the program (apps/selfhello), its vendored crates.io
packages and a std sysroot into one tar file. On SexOS:

  run sexbuild unpack /stage.tar /
  run sexbuild run cargo build --offline --release --target x86_64-sex-std ...
  run sexbuild run /sexos/target/x86_64-sex-std/release/selfhello one two

Two of the crates are procedural macros (const_fn, rustversion): rustc builds each as
a shared object, wild links it, and rustc loads it with sex_std::dl. Build scripts
(generic-array's, typenum's, const_fn's, which itself runs rustc) are linked and run as
child programs; like the program, they name no SexOS crate and get the runtime from the
sysroot (libsexrt.a). A second program, selfstd, names sex-std itself, so the build
compiles sex-std and all it reaches on SexOS and links that copy. Those crates use
inline assembly: the native compiler's Cranelift backend hands it to the native clang
(/bin/clang, patches/rustc-sexos/0019). A third program, selfasm, has no dependencies
and its own inline and global assembly, so the assembler is proven in seconds even
where the whole workspace is too slow to build (emulated runners, see WHOLE). sexbuild is the parent of it all, so every tool shares one folder,
/data/sexbuild, which each of them sees as `/`.

A second build must find everything fresh. The program is then read back from the
disk and checked here: static, no refused bytes.
"""

import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
# Before the imports: lua_gate sets a 20 minute bound for whoever has none.
os.environ.setdefault("SEXOS_GATE_BOUND", "9000")
from install_program import fits, install  # noqa: E402
from key_bytes import scan  # noqa: E402
from lua_gate import qcodes  # noqa: E402
from quil_autosave_gate import boot  # noqa: E402

HOME = "/data/sexbuild"
PROGRAM = "/sexos/target/x86_64-sex-std/release/selfhello"
# With hardware virtualization the whole workspace is built (about 80 crates). Emulated,
# that does not fit a CI job (two hours were not enough on 4 emulated cores), so there
# the build is the two programs without sex-std: selfhello (build scripts, procedural
# macros) and selfasm (the assembler). The result says which it was.
WHOLE = os.environ.get("SEXOS_GATE_ACCEL", "tcg") == "kvm"
BUILD = ("run sexbuild run cargo build --offline --release --target x86_64-sex-std --manifest-path /sexos/Cargo.toml"
         + ("" if WHOLE else " -p selfhello -p selfasm"))
ASM_PROGRAM = "/sexos/target/x86_64-sex-std/release/selfasm"
ASM_EXPECTED = "selfasm: inline=42 global=7 args=3"
NAMED_PROGRAM = "/sexos/target/x86_64-sex-std/release/selfstd"
NAMED_EXPECTED = "selfstd: runtime=named identity=true args=3 "
EXPECTED = "selfhello: built=1 by=1 on=1 sexos=2 args=3 macros=macro42 array=4 find=Some(6) roundtrip=true"


def evidence(section: str) -> str:
    """What a failed step left on the serial line. The job log is the only copy a
    cloud session can read, so it carries the tools' output and the system's notes
    around the failure (window repaint lines left out)."""
    lines = section.splitlines()
    tools = [entry for entry in lines if entry.startswith("[std.")]
    noise = ("[spindle.view", "[shell.app.viewport]", "[spindle.fs", "[shell.spindle")
    system = [entry[:300] for entry in lines if not entry.startswith(noise)]
    # What an idle system keeps printing; a step that hangs ends in pages of it.
    idle = ("[sched.", "[scheduler.self_wait", "[silkbar.", "[clock.", "[ipc.xcore]", "[display.", "[sexinput.",
            "[input.keyboard", "[lifecycle.focusref", "[browser.", "[spindle.")
    events = [entry for entry in system if not entry.startswith(idle)]
    # A run that started and never ended: every line that names it.
    started = re.findall(r"\[std\.process\.spawn\] cookie=\S+ task=(\d+)", section)
    ended = set(re.findall(r"\[std\.exit\] target=\d+ task=(\d+)", section))
    stuck = [task for task in started if task not in ended]
    about = [entry[:300] for entry in lines if any(f"task={task} " in entry + " " for task in stuck[-3:])]
    return "\n".join(["-- tool output (last 80) --", *tools[-80:], "-- serial (first 150 of this step) --",
                      *system[:150], f"-- runs without an exit: {stuck[-3:]} (last 120 lines that name them) --",
                      *about[-120:], "-- serial (last 250, idle lines left out) --", *events[-250:]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iso", required=True, type=Path)
    parser.add_argument("--rustc", required=True, type=Path)
    parser.add_argument("--cargo", required=True, type=Path)
    parser.add_argument("--wild", required=True, type=Path)
    parser.add_argument("--sexbuild", required=True, type=Path)
    parser.add_argument("--clang", required=True, type=Path, help="native clang: the compiler's assembler")
    parser.add_argument("--stage", required=True, type=Path, help="tar file from stage_program_tree.py")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    tools = {name: getattr(args, name).read_bytes() for name in ("rustc", "cargo", "wild", "sexbuild", "clang")}
    for name, body in tools.items():
        if body[:4] != b"\x7fELF":
            raise SystemExit(f"native {name} is not an ELF")
    if not fits([("rustc", tools["rustc"])]):
        raise SystemExit("native rustc does not fit the program store")
    with tarfile.open(args.stage) as archive:
        members = archive.getmembers()
    staged_files = sum(member.isfile() for member in members)
    staged_folders = sum(member.isdir() for member in members)
    files = {
        "/bin/cargo": args.cargo,
        "/bin/wild": args.wild,
        "/bin/sexbuild": args.sexbuild,
        "/bin/clang": args.clang,
        f"{HOME}/stage.tar": args.stage,
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = files.get(self.path)
            if path is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with path.open("rb") as stream:
                while chunk := stream.read(1 << 20):
                    self.wfile.write(chunk)

        def log_message(self, *_args):
            pass

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    args.out.mkdir(parents=True, exist_ok=False)
    disk = args.out / "nvme.img"
    with disk.open("wb") as stream:
        stream.truncate(4 * 1024**3)
    install(disk, [("rustc", tools["rustc"])])
    os.environ["SEXOS_GATE_NIC"] = "-netdev user,id=n0 -device e1000e,netdev=n0"
    os.environ.setdefault("SEXOS_GATE_MEMORY", "6G")
    guest = boot(args.iso, disk, args.out, "cargo-program", "1280x800")
    try:
        text, qmp = guest["text"], guest["q"]
        guest["wait"](r"\[app.private.retired\] target=41 ", 0, 120)

        def line(command: str, pattern: str, timeout: int = 120):
            if len(command) >= 256:
                raise AssertionError(f"Spindle command too long: {len(command)}")
            guest["focus"](153)
            time.sleep(0.5)
            start = len(text())
            for char in command:
                qmp.cmd("send-key", {"keys": [{"type": "qcode", "data": key} for key in qcodes(char)], "hold-time": 40})
                time.sleep(0.03)
            qmp.key("ret")
            return guest["wait"](pattern, start, timeout), start

        def sexbuild(command: str, what: str, timeout: int) -> tuple[list[str], list[str], float]:
            """Run a `run sexbuild ...` line to its exit; its output and its children's."""
            began = time.monotonic()
            loaded, start = line(
                command, rf"\[app.program.loaded\] target=(\d+) task=(\d+) bytes={len(tools['sexbuild'])} ", 180
            )
            try:
                exited = guest["wait"](
                    rf"\[std.exit\] target={loaded[1]} task={loaded[2]} status=(\d+)\n", start, timeout
                )
            except Exception as error:
                raise AssertionError(f"{what} did not finish: {error}\n" + evidence(text()[start:])) from error
            seconds = time.monotonic() - began
            section = text()[start:]
            out = re.findall(r"\[std.out\] ([^\n]*)", section)
            err = re.findall(r"\[std.err\] ([^\n]*)", section)
            if exited[1] != "0":
                raise AssertionError(f"{what} exited {exited[1]}:\n" + evidence(section))
            return out, err, seconds

        for directory in ("/bin", "/data", HOME):
            line(f"mkdir {directory}", r"\[spindle.fs.result\] kind=3 status=[03] ")
        for name, path in files.items():
            size = path.stat().st_size
            match, _ = line(
                f"fetch http://10.0.2.2:{server.server_address[1]}{name} {name}",
                r"\[spindle.fetch.line\] (Saved \d+ bytes|fetch: [^\n]*)",
                3600,
            )
            if not match[1].startswith(f"Saved {size} bytes"):
                raise AssertionError(f"{name}: {match[1]}")

        out, _, unpack_seconds = sexbuild("run sexbuild unpack /stage.tar /", "unpack", 3600)
        wanted = f"unpacked {staged_files} files and {staged_folders} folders"
        if not any(entry.startswith(wanted) for entry in out):
            raise AssertionError(f"unpack printed {out[-3:]!r}, not {wanted!r}")

        _, first, build_seconds = sexbuild(BUILD, "the first build", 7200)
        compiled = [entry.split()[1] for entry in first if entry.strip().startswith("Compiling ")]
        needed = ["const_fn", "rustversion", "generic-array", "typenum", "miniz_oxide", "selfhello", "selfasm"]
        if WHOLE:
            needed += ["x86_64", "sex-pdx", "sex-std", "selfstd"]
        for crate in needed:
            if crate not in compiled:
                raise AssertionError(f"the first build did not compile {crate}: {compiled!r}")
        if not any("Finished" in entry for entry in first):
            raise AssertionError(f"the first build did not finish: {first[-30:]!r}")
        loads = len(re.findall(r"\[std.dl.loaded\] ", text()))

        out, _, _ = sexbuild(f"run sexbuild run {PROGRAM} one two", "the built program", 300)
        if EXPECTED not in out:
            raise AssertionError(f"the built program printed {out[-5:]!r}, not {EXPECTED!r}")

        out, _, _ = sexbuild(f"run sexbuild run {ASM_PROGRAM} one two", "the program with assembly", 300)
        if ASM_EXPECTED not in out:
            raise AssertionError(f"the program with assembly printed {out[-5:]!r}, not {ASM_EXPECTED!r}")
        if WHOLE:
            out, _, _ = sexbuild(f"run sexbuild run {NAMED_PROGRAM} one two", "the program that names sex-std", 300)
            if not any(entry.startswith(NAMED_EXPECTED) for entry in out):
                raise AssertionError(f"the program that names sex-std printed {out[-5:]!r}, not {NAMED_EXPECTED!r}")

        _, second, fresh_seconds = sexbuild(BUILD, "the second build", 1800)
        if any("Compiling" in entry for entry in second) or not any("Finished" in entry for entry in second):
            raise AssertionError(f"the second build was not fresh: {second[-30:]!r}")
        receipt, _ = line(f"sum {HOME}{PROGRAM}", r"\[spindle.fs.line\] (\d+) bytes, fnv ([0-9a-f]{16})", 120)
        result = {
            "ok": True,
            "tools_sha256": {name: hashlib.sha256(body).hexdigest() for name, body in tools.items()},
            "command": BUILD,
            "whole_workspace": WHOLE,
            "crates_compiled": len(compiled),
            "macro_loads": loads,
            "unpack_seconds": round(unpack_seconds, 1),
            "build_seconds": round(build_seconds, 1),
            "fresh_build_seconds": round(fresh_seconds, 1),
            "accel": os.environ.get("SEXOS_GATE_ACCEL", "tcg"),
            "cores": os.environ.get("SEXOS_GATE_CORES", "1"),
            "program_output": EXPECTED,
            "program_bytes": int(receipt[1]),
            "program_fnv": receipt[2],
            "first_build_tail": first[-12:],
        }
    finally:
        guest["stop"]()
        server.shutdown()
    extractor = args.out / "sexfs-extract"
    subprocess.run(
        ["rustc", "--edition=2021", "-O", "-A", "dead_code", "-A", "unused_attributes",
         "-A", "private_interfaces", str(ROOT / "scripts/sexfs_extract.rs"), "-o", str(extractor)],
        check=True,
    )
    program = args.out / "selfhello"
    subprocess.run([str(extractor), str(disk), f"{HOME}{PROGRAM}", str(program)], check=True)
    body = program.read_bytes()
    headers = subprocess.run(["llvm-readelf", "-lW", str(program)], capture_output=True, text=True, check=True).stdout
    needed = subprocess.run(["llvm-readelf", "-dW", str(program)], capture_output=True, text=True, check=True).stdout
    if len(body) != result["program_bytes"] or body[:4] != b"\x7fELF":
        raise AssertionError("the program read back from the disk is not the one the guest summed")
    if "INTERP" in headers or "(NEEDED)" in needed or scan(str(program)):
        raise AssertionError("the natively built program needs a loader or library, or holds refused bytes")
    result["program_sha256"] = hashlib.sha256(body).hexdigest()
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
