// SPDX-License-Identifier: GPL-3.0-only
//! ECMA-262 §21.1.3.3 `Number.prototype.toFixed` regression tests covering both
//! `format_to_fixed` and `Script::new` (the full `prelude.js` path used by `apps/web`).
use sex_js::{format_to_fixed, op, Limits, Page, Script};

struct LogPage(Vec<String>);
impl Page for LogPage {
    fn call(&mut self, op_code: u32, args: &[&str]) -> Option<String> {
        if op_code == op::LOG {
            self.0.push(args.get(1).copied().unwrap_or("").into());
        }
        None
    }
    fn now_ns(&mut self) -> u64 {
        0
    }
}

#[test]
fn format_to_fixed_ecma262_half_away_from_zero() {
    assert_eq!(format_to_fixed(2.5, 0), "3");
    assert_eq!(format_to_fixed(-2.5, 0), "-3");
    assert_eq!(format_to_fixed(0.5, 0), "1");
    assert_eq!(format_to_fixed(-0.5, 0), "-1");
    assert_eq!(format_to_fixed(1.005, 2), "1.00");
    assert_eq!(format_to_fixed(-1.005, 2), "-1.00");
    assert_eq!(format_to_fixed(1.45, 1), "1.4");
    assert_eq!(format_to_fixed(2.25, 1), "2.3");
    assert_eq!(format_to_fixed(3.14159, 2), "3.14");
    assert_eq!(format_to_fixed(0.0, 2), "0.00");
    assert_eq!(format_to_fixed(-0.0, 2), "0.00");
    assert_eq!(format_to_fixed(1e-7, 3), "0.000");
    assert_eq!(format_to_fixed(0.000001, 7), "0.0000010");
    assert_eq!(format_to_fixed(12.0, 1), "12.0");
}

#[test]
fn script_prelude_to_fixed_matches_browsers() {
    let mut js = Script::new(LogPage(Vec::new()), Limits::default()).unwrap();
    js.eval(
        "console.log(\
            (2.5).toFixed(0), \
            (-2.5).toFixed(0), \
            (1.005).toFixed(2), \
            (1.45).toFixed(1), \
            (2.25).toFixed(1), \
            (0.5).toFixed(0), \
            (2.5).toFixed(NaN), \
            (1e21).toFixed(0)\
        );",
        "test.js",
    )
    .unwrap();
    assert_eq!(js.page().0, vec!["3 -3 1.00 1.4 2.3 1 3 1e+21"]);
}
