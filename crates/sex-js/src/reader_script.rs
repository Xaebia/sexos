// SPDX-License-Identifier: GPL-3.0-only
//! Bounded `document.write` / `document.writeln` runner for Kaleidoscope's plain-text
//! reading view, backed by `sex-js` (`Script::new_bare`, skipping the full DOM prelude).
use crate::{Error as JsError, Limits, Page, Script};
use alloc::string::String;
use alloc::vec::Vec;

pub const MAX_SOURCE: usize = 16384;
pub const MAX_OUTPUT: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReaderError {
    Unsupported,
    Syntax,
    Limit,
    Thrown,
}

const OP_WRITE: u32 = 1;
const OP_ERROR: u32 = 2;

const SHIM: &str = r#"(function () {
  'use strict';
  const H = globalThis.__host;
  const S = globalThis.String;
  delete globalThis.__host;
  {
    const origToFixed = Number.prototype.toFixed;
    const f64Buf = new Float64Array(1);
    const f64Bytes = new Uint8Array(f64Buf.buffer);
    Number.prototype.toFixed = function toFixed(fractionDigits) {
      const x = Number.prototype.valueOf.call(this);
      let f = fractionDigits === undefined ? 0 : Math.trunc(Number(fractionDigits));
      if (Number.isNaN(f)) f = 0;
      if (f < 0 || f > 100) throw new RangeError('toFixed() digits argument must be between 0 and 100');
      if (!Number.isFinite(x) || Math.abs(x) >= 1e21) return origToFixed.call(x, f);
      f64Buf[0] = x;
      return H(102, f64Bytes.buffer, '' + f);
    };
    Number.prototype.toLocaleString = function toLocaleString() {
      const x = Number.prototype.valueOf.call(this);
      if (!Number.isFinite(x) || Math.abs(x) >= 1e21) return S(x);
      let s = x.toFixed(3);
      if (s.indexOf('.') >= 0) s = s.replace(/\.?0+$/, '');
      if (s === '-0') s = '0';
      const neg = s.startsWith('-');
      const body = neg ? s.slice(1) : s;
      const dot = body.indexOf('.');
      const intPart = dot >= 0 ? body.slice(0, dot) : body;
      const fracPart = dot >= 0 ? body.slice(dot) : '';
      let grouped = '';
      for (let i = 0; i < intPart.length; i++) {
        if (i > 0 && (intPart.length - i) % 3 === 0) grouped += ',';
        grouped += intPart[i];
      }
      return (neg ? '-' : '') + grouped + fracPart;
    };
    String.prototype.localeCompare = function localeCompare(other) {
      const a = S(this), b = S(other);
      const al = a.toLowerCase(), bl = b.toLowerCase();
      if (al < bl) return -1;
      if (al > bl) return 1;
      for (let i = 0; i < a.length && i < b.length; i++) {
        if (a[i] !== b[i]) {
          const aLower = a[i] === al[i], bLower = b[i] === bl[i];
          if (aLower !== bLower) return aLower ? -1 : 1;
          return a.charCodeAt(i) < b.charCodeAt(i) ? -1 : 1;
        }
      }
      return a.length < b.length ? -1 : a.length > b.length ? 1 : 0;
    };
  }
  const write = (...a) => {
    let s = '';
    for (let i = 0; i < a.length; i++) s += S(a[i]);
    if (H(1, s) === 'LIMIT') throw new RangeError('output limit');
  };
  const writeln = (...a) => {
    let s = '';
    for (let i = 0; i < a.length; i++) s += S(a[i]);
    if (H(1, s + '\n') === 'LIMIT') throw new RangeError('output limit');
  };
  Object.defineProperty(globalThis, 'document', {
    value: Object.freeze({ write, writeln }),
    writable: false, configurable: false, enumerable: true
  });
  Object.defineProperty(globalThis, 'console', {
    value: Object.freeze({ log() {}, warn() {}, error() {}, info() {}, debug() {} }),
    writable: false, configurable: false, enumerable: true
  });
  globalThis.structuredClone = function structuredClone(v) {
    if (v === null || typeof v !== 'object') {
      if (typeof v === 'function' || typeof v === 'symbol') throw new TypeError('__sx_unsupported');
      return v;
    }
    if (Array.isArray(v)) return v.map(structuredClone);
    const o = {};
    for (const k of Object.keys(v)) o[k] = structuredClone(v[k]);
    return o;
  };
  Object.defineProperty(globalThis, 'eval', {
    value: function () { throw new Error('__sx_unsupported'); },
    writable: false, configurable: false
  });
  globalThis.__sx_err = (e) => {
    const name = e && e.name ? String(e.name) : '';
    const msg = e && e.message ? String(e.message) : String(e);
    H(2, name, msg);
  };
})();"#;

struct WritePage {
    out: Vec<u8>,
    max_output: usize,
    overflow: bool,
    err_kind: Option<ReaderError>,
    ticks: u64,
    limit_ticks: u64,
    timed_out: bool,
}

impl Page for WritePage {
    fn call(&mut self, op: u32, args: &[&str]) -> Option<String> {
        match op {
            OP_WRITE => {
                let s = args.first().copied().unwrap_or("");
                if self.out.len().saturating_add(s.len()) > self.max_output {
                    self.overflow = true;
                    return Some(String::from("LIMIT"));
                }
                self.out.extend_from_slice(s.as_bytes());
                None
            }
            OP_ERROR => {
                let name = args.first().copied().unwrap_or("");
                let msg = args.get(1).copied().unwrap_or("");
                self.err_kind = Some(if msg.contains("__sx_unsupported") {
                    ReaderError::Unsupported
                } else if msg.contains("interrupted") || msg.contains("stack") || msg.contains("memory") || msg.contains("output limit") {
                    ReaderError::Limit
                } else if name == "SyntaxError" {
                    ReaderError::Syntax
                } else if name == "InternalError" {
                    ReaderError::Limit
                } else {
                    ReaderError::Thrown
                });
                None
            }
            _ => None,
        }
    }

    fn now_ns(&mut self) -> u64 {
        self.ticks = self.ticks.saturating_add(1);
        if self.ticks > self.limit_ticks {
            self.timed_out = true;
        }
        // Advance 1 ms per interrupt check so runaway loops stop immediately.
        self.ticks.saturating_mul(1_000_000)
    }
}

/// Run an inline reader-mode `<script>` under strict memory/step/output bounds and
/// return the bytes written via `document.write` / `document.writeln`.
pub fn run_document_write(source: &[u8]) -> Result<Vec<u8>, ReaderError> {
    if source.len() > MAX_SOURCE {
        return Err(ReaderError::Limit);
    }
    let src = core::str::from_utf8(source).map_err(|_| ReaderError::Syntax)?;
    let page = WritePage {
        out: Vec::new(),
        max_output: MAX_OUTPUT,
        overflow: false,
        err_kind: None,
        ticks: 0,
        limit_ticks: 40,
        timed_out: false,
    };
    let limits = Limits {
        memory_bytes: 8 << 20,
        heap_bytes: 4 << 20,
        budget_ms: 40,
        load_budget_ms: 40,
    };
    let mut vm = Script::new_bare(page, limits).map_err(|_| ReaderError::Limit)?;
    vm.eval(SHIM, "reader-shim.js").map_err(|_| ReaderError::Limit)?;
    // Reset virtual clock after shim setup.
    vm.page_mut().ticks = 0;
    vm.page_mut().timed_out = false;
    // Run user script in strict mode so undeclared assignments (`x = 1`) throw ReferenceError
    // instead of mutating globalThis; catch errors to classify SyntaxError vs Limit vs Thrown.
    let mut wrapped = String::with_capacity(src.len() + 64);
    wrapped.push_str("'use strict';\n");
    wrapped.push_str(src);
    let res = vm.eval(&wrapped, "inline.js");
    let p = vm.page();
    if p.overflow || p.timed_out {
        return Err(ReaderError::Limit);
    }
    match res {
        Ok(()) => Ok(p.out.clone()),
        Err(JsError::Trapped(_)) | Err(JsError::Engine(_)) => Err(ReaderError::Limit),
        Err(JsError::Thrown) => Err(p.err_kind.unwrap_or(ReaderError::Thrown)),
    }
}
