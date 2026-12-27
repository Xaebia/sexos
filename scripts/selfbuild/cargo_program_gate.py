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
where the whole workspace is not built (see WHOLE). sexbuild is the parent of it all,
so every tool shares one folder,
/data/sexbuild, which each of them sees as `/`.

A second build must find everything fresh. Then one service (servers/sexinput) is
built for the bare target `x86_64-sex` with the core and alloc of the staged sysroot.
The program and the service are read back from the disk and checked here: static, no
refused bytes; the service position-independent and without one SSE instruction.

With `--tree DIR` (the tar files of `stage_whole_tree.py`) the whole source tree
follows: fetched and unpacked part by part, then `run sexbuild stages --root /tree`
builds the stages named by `--tree-stages` (`all`: every Rust stage of the image)
and the result holds one time per stage.
"""

import argparse
import bisect
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import struct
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
# The whole workspace (about 80 crates) is built only when asked for with
# SEXOS_GATE_WHOLE=1, and only with hardware virtualization: emulated, it does not fit
# a CI job (two hours were not enough on 4 emulated cores). It is not the default yet
# because one run in two with KVM stopped in it: two of six assembler runs one compiler
# started at once never ended (ledger 2026-12-11-clang-assembles-for-the-native-compiler).
# Otherwise the build is the two programs without sex-std: selfhello (build scripts,
# procedural macros) and selfasm (the assembler). The result says which it was.
WHOLE = os.environ.get("SEXOS_GATE_ACCEL", "tcg") == "kvm" and os.environ.get("SEXOS_GATE_WHOLE") == "1"
# A build is stuck when no tool starts, ends or writes for this long (emulated cores
# take minutes for one large crate).
QUIET = 900 if os.environ.get("SEXOS_GATE_ACCEL", "tcg") == "kvm" else 3600
BUILD = ("run sexbuild run cargo build --offline --release --target x86_64-sex-std --manifest-path /sexos/Cargo.toml"
         # The members by name even for the whole workspace: path crates under it are
         # members too, and building sex-app on its own turns on its `heap` feature,
         # which sex-std refuses.
         + (" -p selfhello -p selfstd -p selfasm -p sexinput" if WHOLE else " -p selfhello -p selfasm"))
# One service, for the bare target the system's own parts are built for (no std; core and
# alloc come prebuilt in the staged sysroot). It is built and read back, not started: a
# service runs in a domain the image prepares at boot.
# Whole-tree stages built by default with --tree: two services, a no-std app and a
# std program. `--tree-stages all` is the full timing (hours; KVM only).
TREE_STAGES = "build_sexinput build_sexdisplay build_spindle build_stdhello"
SERVICE_BUILD = ("run sexbuild run cargo build --offline --release --target x86_64-sex"
                 " --manifest-path /sexos/Cargo.toml -p sexinput")
SERVICE = "/sexos/target/x86_64-sex/release/sexinput"
ASM_PROGRAM = "/sexos/target/x86_64-sex-std/release/selfasm"
ASM_EXPECTED = "selfasm: inline=42 global=7 parts=21 args=3"
NAMED_PROGRAM = "/sexos/target/x86_64-sex-std/release/selfstd"
NAMED_EXPECTED = "selfstd: runtime=named identity=true args=3 "
EXPECTED = "selfhello: built=1 by=1 on=1 sexos=2 args=3 macros=macro42 array=4 find=Some(6) roundtrip=true"


def evidence(section: str) -> str:
    """What a failed step left on the serial line. The job log is the only copy a
    cloud session can read, so it carries the tools' output and the system's notes
    around the failure (window repaint lines left out)."""
    lines = section.splitlines()
    tools = [entry for entry in lines if entry.startswith("[std.") and not entry.startswith("[std.watch")]
    waits = [entry[:300] for entry in lines if entry.startswith("[std.watch")]
    noise = ("[spindle.view", "[shell.app.viewport]", "[spindle.fs", "[shell.spindle")
    system = [entry[:300] for entry in lines if not entry.startswith(noise)]
    # What an idle system keeps printing; a step that hangs ends in pages of it.
    idle = ("[sched.", "[scheduler.self_wait", "[silkbar.", "[clock.", "[ipc.xcore]", "[display.", "[sexinput.",
            "[input.keyboard", "[lifecycle.focusref", "[browser.", "[spindle.", "[sexdisplay.clock", "[std.watch",
            "[sexfiles.defer.", "[scheduler.ownership]", "[views.switch]", "[shell.tile.", "[linen.", "[shell.desktop.state.")
    events = [entry for entry in system if not entry.startswith(idle)]
    # A run that started and never ended: every line that names it.
    stuck = stuck_runs(section)
    about = [entry[:300] for entry in lines if any(f"task={task} " in entry + " " for task in stuck[-3:])]
    marks = ("[files.spin]", "[files.fs.reply.lost]", "[sexfiles.defer.drop]", "[files.fs.group.lost]",
             "[files.fs.commit.failed]", "[sexfiles.block.resend]", "[perf.noise.summary] name=scheduler.yield")
    files = [entry[:300] for entry in lines if entry.startswith(marks)]
    count = lambda mark: sum(entry.startswith(mark) for entry in lines)
    files.append(f"requests Files set aside: {count('[sexfiles.defer.stash]')}, taken up again: {count('[sexfiles.defer.replay]')}")
    return "\n".join(["-- what Files says of itself (last 40) --", *files[-40:], "-- tool output (last 80) --", *tools[-80:], "-- serial (first 150 of this step) --",
                      *system[:150], f"-- runs without an exit: {stuck[-3:]} (last 120 lines that name them) --",
                      *about[-120:], "-- what the tools' threads wait for (last 200) --", *waits[-200:],
                      "-- serial (last 250, idle lines left out) --", *events[-250:]])


def stuck_runs(section: str) -> list[str]:
    """Runs a std program started in this section that never said they ended."""
    started = re.findall(r"\[std\.process\.spawn\] cookie=\S+ task=(\d+)", section)
    ended = set(re.findall(r"\[std\.exit\] target=\d+ task=(\d+)", section))
    return [task for task in started if task not in ended]


def symbols(path: Path) -> tuple[int, list[int], list[str]]:
    """The ELF's entry address and its function names by address (none when stripped)."""
    entry = struct.unpack_from("<Q", path.read_bytes()[:64], 24)[0]
    try:
        listing = subprocess.run(
            ["nm", "-n", "--defined-only", str(path)], capture_output=True, text=True, timeout=120
        ).stdout
    except (OSError, subprocess.SubprocessError):
        listing = ""
    found = [(int(a, 16), name) for a, kind, name in re.findall(r"^([0-9a-f]+) (\w) (\S+)$", listing, re.M) if kind in "tTwW"]
    return entry, [a for a, _ in found], [name for _, name in found]


def probe(qmp, whole: str, section: str, programs: dict[str, Path]) -> str:
    """Where the runs that never ended are, read from the stopped machine: for each
    core whose instruction pointer is inside such a program, the place (as an address
    of the program file, and a name when the file has names), the next instructions
    and the return addresses on its stack. A run no core ever executes is waiting in
    the kernel."""
    stuck = stuck_runs(section)[-4:]
    loaded = {
        task: (int(target), int(size), int(entry, 16))
        for target, task, size, entry in re.findall(
            r"\[app\.program\.loaded\] target=(\d+) task=(\d+) bytes=(\d+) pages=\d+ entry=(0x[0-9a-f]+)", whole
        )
    }
    by_size = {path.stat().st_size: (name, path) for name, path in programs.items()}
    watch = {}
    for task in stuck:
        if task in loaded and loaded[task][1] in by_size:
            target, size, entry = loaded[task]
            name, path = by_size[size]
            watch[task] = (target, name, entry, symbols(path))
    if not watch:
        return "-- probe: no run without an exit is a known program --"
    span = 1 << 28

    def place(task: str, address: int) -> str | None:
        _, name, entry, (file_entry, starts, names) = watch[task]
        if abs(address - entry) >= span:
            return None
        at = address - entry + file_entry
        i = bisect.bisect_right(starts, at) - 1
        label = f" {names[i]}+{at - starts[i]:#x}" if i >= 0 else ""
        return f"{name}@{at:#x}{label}"

    def monitor(line: str, cpu: int | None = None) -> str:
        arguments = {"command-line": line} if cpu is None else {"command-line": line, "cpu-index": cpu}
        return qmp.cmd("human-monitor-command", arguments) or ""

    seen: dict[tuple[str, str], int] = {}
    blocks: dict[tuple[int, bool], int] = {}
    detail: list[str] = []
    samples = 150
    try:
        for _ in range(samples):
            qmp.cmd("stop")
            try:
                registers = monitor("info registers -a").replace("\r", "")
                for cpu, body in re.findall(r"CPU#(\d+)\n(.*?)(?=\nCPU#|\Z)", registers, re.S):
                    rip, rsp = re.search(r"RIP=([0-9a-f]+)", body), re.search(r"RSP=([0-9a-f]+)", body)
                    if not rip or not rsp:
                        continue
                    # Every core counts once per look, by 16 MiB block: which images ran.
                    block = (int(rip[1], 16) >> 24, "HLT=1" in body)
                    blocks[block] = blocks.get(block, 0) + 1
                    for task in watch:
                        where = place(task, int(rip[1], 16))
                        if where is None:
                            continue
                        key = (task, where)
                        seen[key] = seen.get(key, 0) + 1
                        if seen[key] == 1 and len(detail) < 60:
                            code = monitor(f"x /10i 0x{rip[1]}", int(cpu)).replace("\r", "").strip().splitlines()
                            words = monitor(f"x /96gx 0x{rsp[1]}", int(cpu))
                            stack = [w for row in words.splitlines() for w in re.findall(r"0x([0-9a-f]{16})", row.split(":", 1)[-1])]
                            calls = [w for w in (place(task, int(word, 16)) for word in stack) if w][:16]
                            detail += [
                                f"task={task} core={cpu} at {where}",
                                *("    " + c for c in code[:10]),
                                "    stack: " + " < ".join(calls),
                            ]
            finally:
                qmp.cmd("cont")
            time.sleep(0.2)
    except Exception as error:  # extra evidence only: the step's own failure is what is raised
        detail.append(f"probe stopped: {error!r}")
    lines = [
        f"-- probe: {samples} looks at every core; runs watched: "
        + ", ".join(f"task={task} target={watch[task][0]} {watch[task][1]}" for task in watch)
        + " --"
    ]
    for task in watch:
        hits = sorted(((n, where) for (t, where), n in seen.items() if t == task), reverse=True)
        lines.append(f"task={task}: on a core in {sum(n for n, _ in hits)} looks" + ("" if hits else " (it waits in the kernel)"))
        lines += [f"    {n:4d}  {where}" for n, where in hits[:12]]
    # Where the cores were instead: a service that spins shows here, an idle machine too.
    owners: dict[int, str] = {}
    for task, (target, size, entry) in loaded.items():
        owners.setdefault(entry >> 24, f"program target={target} task={task}" + (f" {by_size[size][0]}" if size in by_size else ""))
    lines.append("cores by 16 MiB block of the instruction pointer (looks x cores):")
    for (block, halted), n in sorted(blocks.items(), key=lambda item: -item[1])[:16]:
        lines.append(f"    {n:4d}  {block << 24:#x}" + (" halted" if halted else "") + (f"  {owners[block]}" if block in owners else ""))
    return "\n".join(lines + detail)


def stage_lines(out: list[str]) -> tuple[list[dict], str]:
    """What `sexbuild stages` printed: one entry per stage, and its last line."""
    stages = [
        {"id": found[1], "built": found[2] == "built", "seconds": float(found[3])}
        for entry in out
        if (found := re.fullmatch(r"\[stages\] (\S+) (built|FAILED) ([0-9.]+) s", entry.strip()))
    ]
    total = next((entry.strip() for entry in reversed(out) if entry.startswith("[stages] built ")), "")
    return stages, total


def whole_tree(parts: list[Path], wanted: str, line, sexbuild, port: int, files: dict) -> dict:
    """Fetches the whole tree (stage_whole_tree.py), unpacks it and builds stages of it.

    Runs last: the tree brings its own cargo home settings, which replace the small
    stage's. Each tar file is removed once unpacked, so the disk holds the tree once.
    """
    began = time.monotonic()
    count = folders = 0
    for part in parts:
        name = f"{HOME}/{part.name}"
        files[name] = part
        match, _ = line(f"fetch http://10.0.2.2:{port}{name} {name}",
                        r"\[spindle.fetch.line\] (Saved \d+ bytes|fetch: [^\n]*)", 3600)
        if not match[1].startswith(f"Saved {part.stat().st_size} bytes"):
            raise AssertionError(f"{name}: {match[1]}")
        with tarfile.open(part) as archive:
            members = archive.getmembers()
        # The tools see their shared folder (HOME) as `/`.
        out, _, _ = sexbuild(f"run sexbuild unpack /{part.name} /", f"unpack of {part.name}", 7200)
        expected = f"unpacked {sum(m.isfile() for m in members)} files and {sum(m.isdir() for m in members)} folders"
        if not any(entry.startswith(expected) for entry in out):
            raise AssertionError(f"unpack of {part.name} printed {out[-3:]!r}, not {expected!r}")
        count += sum(m.isfile() for m in members)
        folders += sum(m.isdir() for m in members)
        removed, _ = line(f"rm {name}", r"\[spindle.fs.result\] kind=\d+ status=(\d+) ")
        if removed[1] != "0":
            raise AssertionError(f"rm {name}: status {removed[1]}")
    unpacked = time.monotonic() - began
    ids = "" if wanted == "all" else " " + " ".join(wanted.split())
    command = "run sexbuild stages --root /tree" + ids
    out, err, seconds = sexbuild(command, "the whole-tree stages", 5 * 3600, allow=(0, 1))
    stages, total = stage_lines(out)
    report = {
        "ok": bool(stages) and all(stage["built"] for stage in stages),
        "command": command,
        "files": count,
        "folders": folders,
        "fetch_and_unpack_seconds": round(unpacked, 1),
        "stages_seconds": round(seconds, 1),
        "total": total,
        "stages": stages,
    }
    if not report["ok"]:
        raise AssertionError(f"{command}: {total or 'no stage line'}\n" + "\n".join((out + err)[-60:]))
    return report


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
    parser.add_argument("--tree", type=Path, help="folder of tree-NN.tar files from stage_whole_tree.py: also build stages of the whole tree")
    parser.add_argument("--tree-stages", default=TREE_STAGES, help="stage ids to build in the whole tree; 'all' for every one")
    args = parser.parse_args()
    parts = sorted(args.tree.glob("tree-*.tar")) if args.tree else []
    if args.tree and not parts:
        raise SystemExit(f"no tree-NN.tar in {args.tree}")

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
        stream.truncate((16 if parts else 4) * 1024**3)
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

        def sexbuild(command: str, what: str, timeout: int, allow=(0,)) -> tuple[list[str], list[str], float]:
            """Run a `run sexbuild ...` line to its exit; its output and its children's."""
            began = time.monotonic()
            loaded, start = line(
                command, rf"\[app.program.loaded\] target=(\d+) task=(\d+) bytes={len(tools['sexbuild'])} ", 180
            )
            # Waited for here, not with the shared wait: a build whose tools all went
            # quiet is stopped after QUIET seconds instead of at the step's whole bound,
            # and the machine is asked where the runs that never ended are.
            done = re.compile(rf"\[std.exit\] target={loaded[1]} task={loaded[2]} status=(\d+)\n")
            said, since, why = -1, time.monotonic(), ""
            while True:
                section = text()[start:]
                exited = done.search(section)
                now = time.monotonic()
                # The tools' own notes on long waits (sex-std `watch`) are not progress.
                spoken = section.count("[std.") - section.count("[std.watch")
                if said != spoken:
                    said, since = spoken, now
                if now - began > timeout:
                    why = f"not done after {timeout} s"
                elif now - since > QUIET:
                    why = f"no tool started, ended or wrote anything for {QUIET} s"
                if exited or why:
                    break
                time.sleep(2)
            if not exited:
                where = probe(qmp, text(), section, {name: getattr(args, name) for name in tools})
                raise AssertionError(f"{what} did not finish: {why}\n" + evidence(section) + "\n" + where)
            seconds = time.monotonic() - began
            out = re.findall(r"\[std.out\] ([^\n]*)", section)
            err = re.findall(r"\[std.err\] ([^\n]*)", section)
            if int(exited[1]) not in allow:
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
        _, third, service_seconds = sexbuild(SERVICE_BUILD, "the service build", 3600)
        service_crates = [entry.split()[1] for entry in third if entry.strip().startswith("Compiling ")]
        if "sexinput" not in service_crates or not any("Finished" in entry for entry in third):
            raise AssertionError(f"the service build did not compile sexinput: {third[-30:]!r}")
        service_receipt, _ = line(f"sum {HOME}{SERVICE}", r"\[spindle.fs.line\] (\d+) bytes, fnv ([0-9a-f]{16})", 120)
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
            "service_command": SERVICE_BUILD,
            "service_crates_compiled": len(service_crates),
            "service_build_seconds": round(service_seconds, 1),
            "service_bytes": int(service_receipt[1]),
        }
        tree_error = None
        if parts:
            # A measurement on top of the proof above: what it finds is kept either
            # way, and a failure here still fails the step, after the result is written.
            try:
                result["tree"] = whole_tree(parts, args.tree_stages, line, sexbuild, server.server_address[1], files)
            except AssertionError as error:
                tree_error = str(error)
                result["tree"] = {"ok": False, "error": tree_error[-4000:]}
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
    service = args.out / "sexinput"
    subprocess.run([str(extractor), str(disk), f"{HOME}{SERVICE}", str(service)], check=True)
    body = service.read_bytes()
    headers = subprocess.run(["llvm-readelf", "-hlW", str(service)], capture_output=True, text=True, check=True).stdout
    needed = subprocess.run(["llvm-readelf", "-dW", str(service)], capture_output=True, text=True, check=True).stdout
    if len(body) != result["service_bytes"] or body[:4] != b"\x7fELF":
        raise AssertionError("the service read back from the disk is not the one the guest summed")
    if "DYN (" not in headers or "INTERP" in headers or "(NEEDED)" in needed:
        raise AssertionError("the natively built service is not a self-contained position-independent program")
    # Servers keep no SSE state: the compiler on SexOS must not have used any.
    code = subprocess.run(["llvm-objdump", "-d", "--no-show-raw-insn", str(service)], capture_output=True,
                          text=True, check=True).stdout
    sse = [entry.strip() for entry in code.splitlines() if re.search(r"%[xyz]mm\d", entry)]
    if sse:
        raise AssertionError(f"the natively built service uses {len(sse)} SSE instructions, first: {sse[:5]!r}")
    result["service_sha256"] = hashlib.sha256(body).hexdigest()
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if tree_error:
        raise SystemExit("the whole-tree build did not pass:\n" + tree_error)


if __name__ == "__main__":
    main()
