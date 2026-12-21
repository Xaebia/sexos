#!/usr/bin/env python3
"""Compile the REAL crates/sex-pdx/src/spindle_history.rs wire codec on the host
and compare its answers with the Python port in history_fusion_model.py.

This is the only place the model is checked against the shipped source rather
than against my reading of it.  Requires rustc; exits 77 (skipped) if absent.

    python3 tools/moonshot-pd-fusion/crosscheck_wire.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import history_fusion_model as m  # noqa: E402

RUST_MAIN = r"""
#[path = "@@WIRE@@"]
mod wire;
fn main() {
    let b = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    println!("validate={}", wire::validate(&b, 12).unwrap());
    println!("hash={:#x}", wire::hash(&b));
    println!("reply_ok={}", wire::reply(7, Ok(5)));
    println!("reply_err={}", wire::reply(7, Err(wire::CORRUPT)));
    let r = wire::Request { seq: 7, kind: wire::READ, a: wire::io(1, 4, 2), b: 0 };
    println!("header={}", r.header());
    println!("a={}", r.a);
    println!("b={}", r.b);
    println!("decode_ok={}", wire::Request::decode(r.header(), r.a, r.b).is_some());
    println!("decode_zero={}", wire::Request::decode(0, 0, 0).is_some());
    println!("split={:?}", wire::split_io(wire::io(9, 12, 4)));
    println!("max={}", wire::MAX);
    println!("hdr={}", wire::HEADER);
    println!("seqmax={}", wire::SEQ_MAX);
}
"""


def main():
    if not shutil.which("rustc"):
        print("SKIP: no rustc on PATH")
        return 77
    wire = str(ROOT / "crates/sex-pdx/src/spindle_history.rs")
    src = RUST_MAIN.replace("@@WIRE@@", wire)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "check.rs").write_text(src)
        blob = m.make_history_blob()
        (td / "blob.bin").write_bytes(blob)
        cc = subprocess.run(["rustc", "--edition", "2021", "-A", "warnings", "-O",
                             str(td / "check.rs"), "-o", str(td / "check")],
                            capture_output=True, text=True)
        if cc.returncode != 0:
            print(cc.stderr[-2000:])
            print("FAIL: rustc could not compile the codec")
            return 1
        out = subprocess.run([str(td / "check"), str(td / "blob.bin")],
                             capture_output=True, text=True, check=True).stdout
    kv = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    expect = {
        "validate": str(m.validate(blob, m.OWNER)),
        "hash": hex(m.fnv1a(blob)),
        "reply_ok": str(m.reply(7, (True, 5))),
        "reply_err": str(m.reply(7, (False, m.CORRUPT))),
        "header": str(m.Request(7, m.READ, 0, 0).header()),
        "a": str(m.io_word(1, 4, 2)),
        "b": "0",
        "decode_ok": "true",
        "decode_zero": "false",
        "split": str(m.split_io(m.io_word(9, 12, 4))),
        "max": str(m.MAX), "hdr": str(m.HEADER), "seqmax": str(m.SEQ_MAX),
    }
    bad = []
    for k, v in expect.items():
        if kv.get(k) != v:
            bad.append("%s rust=%r python=%r" % (k, kv.get(k), v))
    if bad:
        print("MISMATCH:\n  " + "\n  ".join(bad))
        return 1
    print("PASS: real Rust wire codec agrees with the Python port on %d probes" % len(expect))
    print(json.dumps(kv, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
