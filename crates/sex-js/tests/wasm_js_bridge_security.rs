// SPDX-License-Identifier: GPL-3.0-only
//! Security & hardening regression tests for `sex_js::wasm_js_bridge`.
//!
//! Covers every P0 OOM/hang bomb and twin crack in `.wasm` binary parsing and execution.

use sex_js::wasm_js_bridge::{
    ImportObject, MAX_TABLE_ELEMENTS, MAX_WASM_PAGES, WasmError, WasmValue, WebAssembly,
    WASM_MAGIC, WASM_VERSION,
};

fn push_leb_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_name(out: &mut Vec<u8>, s: &str) {
    push_leb_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
    wasm.push(id);
    push_leb_u32(wasm, payload.len() as u32);
    wasm.extend_from_slice(payload);
}

fn wasm_header() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&WASM_MAGIC);
    b.extend_from_slice(&WASM_VERSION.to_le_bytes());
    b
}

fn assert_compile_err(bytes: &[u8], label: &str) {
    match WebAssembly::compile(bytes) {
        Err(WasmError::CompileError(_)) => {}
        Err(other) => panic!("{label}: expected CompileError, got {other:?}"),
        Ok(_) => panic!("{label}: expected CompileError, but module compiled"),
    }
}

// ---------------------------------------------------------------------------
// P0 #1: Unbounded Type section param_count / result_count OOM bombs
// ---------------------------------------------------------------------------

#[test]
fn rejects_type_param_and_result_oom_bombs() {
    // 16-byte .wasm declaring param_count = u32::MAX (previously attempted 16 GiB+ alloc).
    let mut param_bomb = wasm_header();
    let type_sec_param = [
        0x01, // 1 type
        0x60, // functype
        0xFF, 0xFF, 0xFF, 0xFF, 0x0F, // param_count = u32::MAX
        0x00, // result_count = 0
    ];
    push_section(&mut param_bomb, 1, &type_sec_param);
    assert!(param_bomb.len() <= 30);
    assert_compile_err(&param_bomb, "param_count = u32::MAX");

    // 16-byte .wasm declaring result_count = u32::MAX.
    let mut result_bomb = wasm_header();
    let type_sec_result = [
        0x01, // 1 type
        0x60, // functype
        0x00, // param_count = 0
        0xFF, 0xFF, 0xFF, 0xFF, 0x0F, // result_count = u32::MAX
    ];
    push_section(&mut result_bomb, 1, &type_sec_result);
    assert!(result_bomb.len() <= 30);
    assert_compile_err(&result_bomb, "result_count = u32::MAX");

    // param_count fits in bytes but exceeds MAX_WASM_FUNC_PARAMS (1_000).
    let mut too_many_params = wasm_header();
    let mut type_sec = Vec::new();
    push_leb_u32(&mut type_sec, 1);
    type_sec.push(0x60);
    push_leb_u32(&mut type_sec, 1_001);
    type_sec.extend(std::iter::repeat_n(0x7F, 1_001));
    push_leb_u32(&mut type_sec, 0);
    push_section(&mut too_many_params, 1, &type_sec);
    assert_compile_err(&too_many_params, "param_count = 1001");

    // result_count fits in bytes but exceeds MAX_WASM_FUNC_RESULTS (1_000).
    let mut too_many_results = wasm_header();
    let mut type_sec = Vec::new();
    push_leb_u32(&mut type_sec, 1);
    type_sec.push(0x60);
    push_leb_u32(&mut type_sec, 0);
    push_leb_u32(&mut type_sec, 1_001);
    type_sec.extend(std::iter::repeat_n(0x7F, 1_001));
    push_section(&mut too_many_results, 1, &type_sec);
    assert_compile_err(&too_many_results, "result_count = 1001");

    // param_count under cap (500) but exceeds remaining section bytes.
    let mut truncated_params = wasm_header();
    let mut type_sec = Vec::new();
    push_leb_u32(&mut type_sec, 1);
    type_sec.push(0x60);
    push_leb_u32(&mut type_sec, 500);
    type_sec.extend_from_slice(&[0x7F, 0x7F]);
    push_section(&mut truncated_params, 1, &type_sec);
    assert_compile_err(&truncated_params, "param_count > remaining");
}

// ---------------------------------------------------------------------------
// P0 #2: Code section local-run n = u32::MAX hang/OOM bomb
// ---------------------------------------------------------------------------

fn module_with_single_body(body: &[u8]) -> Vec<u8> {
    let mut wasm = wasm_header();
    push_section(&mut wasm, 1, &[0x01, 0x60, 0x00, 0x00]); // () -> ()
    push_section(&mut wasm, 3, &[0x01, 0x00]); // func 0: type 0
    let mut code = Vec::new();
    push_leb_u32(&mut code, 1);
    push_leb_u32(&mut code, body.len() as u32);
    code.extend_from_slice(body);
    push_section(&mut wasm, 10, &code);
    wasm
}

#[test]
fn rejects_code_local_run_hang_and_cumulative_overflow() {
    // n = u32::MAX in a single local run (previously spun 4.29B pushes).
    let wasm_max = module_with_single_body(&[
        0x01, // 1 local decl
        0xFF, 0xFF, 0xFF, 0xFF, 0x0F, // n = u32::MAX
        0x7F, // i32
        0x0B, // end
    ]);
    assert_compile_err(&wasm_max, "local run n = u32::MAX");

    // Two runs individually under cap (30_000 each) whose sum (60_000) exceeds MAX_WASM_LOCALS.
    let mut body_cum = Vec::new();
    push_leb_u32(&mut body_cum, 2);
    push_leb_u32(&mut body_cum, 30_000);
    body_cum.push(0x7F);
    push_leb_u32(&mut body_cum, 30_000);
    body_cum.push(0x7F);
    body_cum.push(0x0B);
    assert_compile_err(
        &module_with_single_body(&body_cum),
        "cumulative local runs > cap",
    );

    // local_decl_count = u32::MAX.
    let wasm_decl_max = module_with_single_body(&[
        0xFF, 0xFF, 0xFF, 0xFF, 0x0F, // local_decl_count = u32::MAX
        0x0B,
    ]);
    assert_compile_err(&wasm_decl_max, "local_decl_count = u32::MAX");

    // body_size = u32::MAX.
    let mut wasm_body_size = wasm_header();
    push_section(&mut wasm_body_size, 1, &[0x01, 0x60, 0x00, 0x00]);
    push_section(&mut wasm_body_size, 3, &[0x01, 0x00]);
    push_section(&mut wasm_body_size, 10, &[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);
    assert_compile_err(&wasm_body_size, "body_size = u32::MAX");
}

#[test]
fn handles_many_functions_with_large_rle_locals_without_amplification() {
    let n_funcs = 200u32;
    let mut wasm = wasm_header();
    push_section(&mut wasm, 1, &[0x01, 0x60, 0x00, 0x00]);

    let mut func_sec = Vec::new();
    push_leb_u32(&mut func_sec, n_funcs);
    for _ in 0..n_funcs {
        push_leb_u32(&mut func_sec, 0);
    }
    push_section(&mut wasm, 3, &func_sec);

    let mut body = Vec::new();
    push_leb_u32(&mut body, 1);
    push_leb_u32(&mut body, 50_000); // exactly at MAX_WASM_LOCALS
    body.push(0x7F);
    body.push(0x0B);

    let mut code_sec = Vec::new();
    push_leb_u32(&mut code_sec, n_funcs);
    for _ in 0..n_funcs {
        push_leb_u32(&mut code_sec, body.len() as u32);
        code_sec.extend_from_slice(&body);
    }
    push_section(&mut wasm, 10, &code_sec);

    // Compiles fast with RLE locals (200 * 1 run instead of 10M WasmValType entries).
    let module = WebAssembly::compile(&wasm).expect("valid RLE locals should compile");
    assert_eq!(module.types().len(), 1);
}

// ---------------------------------------------------------------------------
// LEB128 & section-size overflow / truncation
// ---------------------------------------------------------------------------

#[test]
fn rejects_section_size_overflow_and_overlong_leb128() {
    // Section size = u32::MAX.
    let mut sec_overflow = wasm_header();
    sec_overflow.extend_from_slice(&[1, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);
    assert_compile_err(&sec_overflow, "section size = u32::MAX");

    // Overlong u32 LEB128 (6 bytes) as section size.
    let mut u32_6byte = wasm_header();
    u32_6byte.extend_from_slice(&[1, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00]);
    assert_compile_err(&u32_6byte, "6-byte u32 LEB128");

    // Byte 5 unused high bit set in u32 LEB128 (0x10).
    let mut u32_overflow_bit = wasm_header();
    u32_overflow_bit.extend_from_slice(&[1, 0x80, 0x80, 0x80, 0x80, 0x10]);
    assert_compile_err(&u32_overflow_bit, "u32 LEB128 5th byte overflow");

    // Truncated LEB128.
    let mut truncated_leb = wasm_header();
    truncated_leb.extend_from_slice(&[1, 0x80, 0x80]);
    assert_compile_err(&truncated_leb, "truncated LEB128");

    // i32 LEB128 5th-byte sign extension mismatch: 0x08 (sign bit 1, unused bits 0).
    let mut i32_bad_sign_neg = wasm_header();
    push_section(
        &mut i32_bad_sign_neg,
        6,
        &[0x01, 0x7F, 0x00, 0x41, 0x80, 0x80, 0x80, 0x80, 0x08, 0x0B],
    );
    assert_compile_err(&i32_bad_sign_neg, "i32 LEB128 sign mismatch 0x08");

    // i32 LEB128 5th-byte sign extension mismatch: 0x70 (sign bit 0, unused bits 1).
    let mut i32_bad_sign_pos = wasm_header();
    push_section(
        &mut i32_bad_sign_pos,
        6,
        &[0x01, 0x7F, 0x00, 0x41, 0x80, 0x80, 0x80, 0x80, 0x70, 0x0B],
    );
    assert_compile_err(&i32_bad_sign_pos, "i32 LEB128 sign mismatch 0x70");

    // i64 LEB128 10th-byte sign extension mismatch: 0x01 (sign bit 1, unused bits 0).
    let mut i64_bad_sign_neg = wasm_header();
    let mut glob_neg = vec![0x01, 0x7E, 0x00, 0x42];
    glob_neg.extend_from_slice(&[0x80; 9]);
    glob_neg.push(0x01);
    glob_neg.push(0x0B);
    push_section(&mut i64_bad_sign_neg, 6, &glob_neg);
    assert_compile_err(&i64_bad_sign_neg, "i64 LEB128 sign mismatch 0x01");

    // i64 LEB128 10th-byte sign extension mismatch: 0x7E (sign bit 0, unused bits 1).
    let mut i64_bad_sign_pos = wasm_header();
    let mut glob_pos = vec![0x01, 0x7E, 0x00, 0x42];
    glob_pos.extend_from_slice(&[0x80; 9]);
    glob_pos.push(0x7E);
    glob_pos.push(0x0B);
    push_section(&mut i64_bad_sign_pos, 6, &glob_pos);
    assert_compile_err(&i64_bad_sign_pos, "i64 LEB128 sign mismatch 0x7E");

    // i64 LEB128 11-byte encoding.
    let mut i64_11byte = wasm_header();
    let mut glob_long = vec![0x01, 0x7E, 0x00, 0x42];
    glob_long.extend_from_slice(&[0x80; 10]);
    glob_long.push(0x00);
    glob_long.push(0x0B);
    push_section(&mut i64_11byte, 6, &glob_long);
    assert_compile_err(&i64_11byte, "11-byte i64 LEB128");
}

// ---------------------------------------------------------------------------
// Twin cracks: Huge vector counts, memory/table/elem/data/name bombs
// ---------------------------------------------------------------------------

#[test]
fn rejects_huge_section_counts_across_all_sections() {
    let max_u32: &[u8] = &[0xFF, 0xFF, 0xFF, 0xFF, 0x0F];
    for &sec_id in &[1u8, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12] {
        let mut wasm = wasm_header();
        push_section(&mut wasm, sec_id, max_u32);
        assert_compile_err(&wasm, &format!("section {sec_id} count = u32::MAX"));
    }
}

#[test]
fn rejects_huge_memory_table_element_data_and_name_declarations() {
    // Memory initial > MAX_WASM_PAGES.
    let mut mem_init_huge = wasm_header();
    let mut sec = vec![0x01, 0x00];
    push_leb_u32(&mut sec, MAX_WASM_PAGES + 1);
    push_section(&mut mem_init_huge, 5, &sec);
    assert_compile_err(&mem_init_huge, "memory initial > MAX_WASM_PAGES");

    // Memory maximum = u32::MAX.
    let mut mem_max_huge = wasm_header();
    let mut sec = vec![0x01, 0x01];
    push_leb_u32(&mut sec, 1);
    push_leb_u32(&mut sec, u32::MAX);
    push_section(&mut mem_max_huge, 5, &sec);
    assert_compile_err(&mem_max_huge, "memory maximum = u32::MAX");

    // Too many memories (65 > MAX_WASM_MEMORIES=64).
    let mut too_many_mems = wasm_header();
    let mut sec = Vec::new();
    push_leb_u32(&mut sec, 65);
    for _ in 0..65 {
        sec.extend_from_slice(&[0x00, 0x00]);
    }
    push_section(&mut too_many_mems, 5, &sec);
    assert_compile_err(&too_many_mems, "65 memories");

    // Table initial > MAX_TABLE_ELEMENTS.
    let mut tab_init_huge = wasm_header();
    let mut sec = vec![0x01, 0x70, 0x00];
    push_leb_u32(&mut sec, MAX_TABLE_ELEMENTS + 1);
    push_section(&mut tab_init_huge, 4, &sec);
    assert_compile_err(&tab_init_huge, "table initial > MAX_TABLE_ELEMENTS");

    // Table maximum = u32::MAX.
    let mut tab_max_huge = wasm_header();
    let mut sec = vec![0x01, 0x70, 0x01];
    push_leb_u32(&mut sec, 0);
    push_leb_u32(&mut sec, u32::MAX);
    push_section(&mut tab_max_huge, 4, &sec);
    assert_compile_err(&tab_max_huge, "table maximum = u32::MAX");

    // Too many tables (1001 > MAX_WASM_TABLES=1000).
    let mut too_many_tabs = wasm_header();
    let mut sec = Vec::new();
    push_leb_u32(&mut sec, 1_001);
    for _ in 0..1_001 {
        sec.extend_from_slice(&[0x70, 0x00, 0x00]);
    }
    push_section(&mut too_many_tabs, 4, &sec);
    assert_compile_err(&too_many_tabs, "1001 tables");

    // Element section with invalid flags and huge vec(funcidx).
    let mut elem_bad_flags = wasm_header();
    push_section(&mut elem_bad_flags, 9, &[0x01, 0x08, 0x00, 0x00]);
    assert_compile_err(&elem_bad_flags, "element flags = 8");

    let mut elem_huge_vec = wasm_header();
    push_section(
        &mut elem_huge_vec,
        9,
        &[0x01, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F],
    );
    assert_compile_err(&elem_huge_vec, "element funcidx count = u32::MAX");

    // Element section with trailing garbage bytes.
    let mut elem_trailing = wasm_header();
    push_section(&mut elem_trailing, 9, &[0x00, 0xDE, 0xAD]);
    assert_compile_err(&elem_trailing, "element trailing bytes");

    // Data segment with len = u32::MAX.
    let mut data_len_huge = wasm_header();
    push_section(&mut data_len_huge, 5, &[0x01, 0x00, 0x01]);
    push_section(
        &mut data_len_huge,
        11,
        &[0x01, 0x00, 0x41, 0x00, 0x0B, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F],
    );
    assert_compile_err(&data_len_huge, "data segment len = u32::MAX");

    // Invalid UTF-8 in custom section name.
    let mut bad_utf8 = wasm_header();
    push_section(&mut bad_utf8, 0, &[0x02, 0xFF, 0xFE]);
    assert_compile_err(&bad_utf8, "invalid UTF-8 custom section name");

    // Huge custom section name length.
    let mut huge_name = wasm_header();
    push_section(&mut huge_name, 0, &[0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);
    assert_compile_err(&huge_name, "huge custom section name length");
}

// ---------------------------------------------------------------------------
// Runtime hardening: call depth, instruction budget, operand stack
// ---------------------------------------------------------------------------

#[test]
fn traps_unbounded_recursion_call_tree_budget_and_operand_stack() {
    // 1. Self-recursive function: () -> () { call 0; end } -> call stack exhausted (O(1) Rust stack!)
    let mut wasm = wasm_header();
    push_section(&mut wasm, 1, &[0x01, 0x60, 0x00, 0x00]);
    push_section(&mut wasm, 3, &[0x01, 0x00]);
    let mut exp = Vec::new();
    push_leb_u32(&mut exp, 1);
    push_name(&mut exp, "loop_rec");
    exp.extend_from_slice(&[0x00, 0x00]);
    push_section(&mut wasm, 7, &exp);
    push_section(&mut wasm, 10, &[0x01, 0x04, 0x00, 0x10, 0x00, 0x0B]);

    let mut src = WebAssembly::instantiate(&wasm, &ImportObject::new()).unwrap();
    let err = src.instance.call_export("loop_rec", &[]).unwrap_err();
    assert!(
        matches!(&err, WasmError::RuntimeError(msg) if msg.contains("call stack exhausted")),
        "got {err:?}"
    );

    // 2. Shallow binary call-tree bomb (depth 25 << 1024, 2^25 calls) -> instruction budget exceeded
    let depth = 25u32;
    let mut fork = wasm_header();
    push_section(&mut fork, 1, &[0x01, 0x60, 0x00, 0x00]);
    let mut func_sec = Vec::new();
    push_leb_u32(&mut func_sec, depth + 1);
    for _ in 0..=depth {
        push_leb_u32(&mut func_sec, 0);
    }
    push_section(&mut fork, 3, &func_sec);
    let mut exp = Vec::new();
    push_leb_u32(&mut exp, 1);
    push_name(&mut exp, "fork");
    exp.push(0x00);
    push_leb_u32(&mut exp, depth);
    push_section(&mut fork, 7, &exp);
    let mut code = Vec::new();
    push_leb_u32(&mut code, depth + 1);
    // func 0: nop; end
    code.extend_from_slice(&[0x03, 0x00, 0x01, 0x0B]);
    // func i: call (i-1); call (i-1); end
    for i in 1..=depth {
        let mut body = vec![0x00, 0x10];
        push_leb_u32(&mut body, i - 1);
        body.push(0x10);
        push_leb_u32(&mut body, i - 1);
        body.push(0x0B);
        push_leb_u32(&mut code, body.len() as u32);
        code.extend_from_slice(&body);
    }
    push_section(&mut fork, 10, &code);

    let mut src = WebAssembly::instantiate(&fork, &ImportObject::new()).unwrap();
    let err = src.instance.call_export("fork", &[]).unwrap_err();
    assert!(
        matches!(&err, WasmError::RuntimeError(msg) if msg.contains("instruction budget exceeded")),
        "got {err:?}"
    );

    // 3. Operand stack exhaustion (10_001 pushes) -> operand stack exhausted
    let mut stack_bomb = wasm_header();
    push_section(&mut stack_bomb, 1, &[0x01, 0x60, 0x00, 0x00]);
    push_section(&mut stack_bomb, 3, &[0x01, 0x00]);
    let mut exp = Vec::new();
    push_leb_u32(&mut exp, 1);
    push_name(&mut exp, "blow_stack");
    exp.extend_from_slice(&[0x00, 0x00]);
    push_section(&mut stack_bomb, 7, &exp);
    let mut body = vec![0x00];
    for _ in 0..10_001 {
        body.extend_from_slice(&[0x41, 0x00]);
    }
    body.push(0x0B);
    let mut code = Vec::new();
    push_leb_u32(&mut code, 1);
    push_leb_u32(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_section(&mut stack_bomb, 10, &code);

    let mut src = WebAssembly::instantiate(&stack_bomb, &ImportObject::new()).unwrap();
    let err = src.instance.call_export("blow_stack", &[]).unwrap_err();
    assert!(
        matches!(&err, WasmError::RuntimeError(msg) if msg.contains("operand stack exhausted")),
        "got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// GAP_AUDITOR regressions: P0 local-init budget, P1 aggregate limits, P2s
// ---------------------------------------------------------------------------

#[test]
fn traps_local_allocation_call_tree_bomb_via_step_budget() {
    // 17-level binary call tree calling a 50,000-local leaf (2^17 = 131k calls).
    // Previously took ~15s in release due to uncharged local expansion in prepare_call;
    // now charges (1 + frame_locals) per call and traps in <200 calls (~<1ms).
    let depth = 17u32;
    let mut wasm = wasm_header();
    push_section(&mut wasm, 1, &[0x01, 0x60, 0x00, 0x00]);
    let mut func_sec = Vec::new();
    push_leb_u32(&mut func_sec, depth + 1);
    for _ in 0..=depth {
        push_leb_u32(&mut func_sec, 0);
    }
    push_section(&mut wasm, 3, &func_sec);
    let mut exp = Vec::new();
    push_leb_u32(&mut exp, 1);
    push_name(&mut exp, "bomb");
    exp.push(0x00);
    push_leb_u32(&mut exp, depth);
    push_section(&mut wasm, 7, &exp);

    let mut code = Vec::new();
    push_leb_u32(&mut code, depth + 1);
    // func 0: leaf declaring 50,000 i32 locals; end
    let mut leaf = vec![0x01];
    push_leb_u32(&mut leaf, 50_000);
    leaf.push(0x7F);
    leaf.push(0x0B);
    push_leb_u32(&mut code, leaf.len() as u32);
    code.extend_from_slice(&leaf);
    // func i: call (i-1); call (i-1); end
    for i in 1..=depth {
        let mut body = vec![0x00, 0x10];
        push_leb_u32(&mut body, i - 1);
        body.push(0x10);
        push_leb_u32(&mut body, i - 1);
        body.push(0x0B);
        push_leb_u32(&mut code, body.len() as u32);
        code.extend_from_slice(&body);
    }
    push_section(&mut wasm, 10, &code);

    let mut src = WebAssembly::instantiate(&wasm, &ImportObject::new()).unwrap();
    let start = std::time::Instant::now();
    let err = src.instance.call_export("bomb", &[]).unwrap_err();
    let elapsed = start.elapsed();
    assert!(
        matches!(&err, WasmError::RuntimeError(msg) if msg.contains("instruction budget exceeded")),
        "got {err:?}"
    );
    assert!(
        elapsed.as_secs() < 2,
        "local allocation call-tree bomb took too long: {elapsed:?}"
    );
}

#[test]
fn rejects_aggregate_memory_and_table_bombs_without_allocating() {
    // 64 memories x 100 pages = 6,400 pages (400 MiB) > MAX_INSTANCE_MEMORY_PAGES (4,096).
    let mut mem_bomb = wasm_header();
    let mut mem_sec = Vec::new();
    push_leb_u32(&mut mem_sec, 64);
    for _ in 0..64 {
        mem_sec.push(0x00);
        push_leb_u32(&mut mem_sec, 100);
    }
    push_section(&mut mem_bomb, 5, &mem_sec);
    assert_compile_err(&mem_bomb, "64 x 100-page aggregate memory bomb");

    // 1000 tables x 2,000 elements = 2,000,000 > MAX_INSTANCE_TABLE_ELEMENTS (1,000,000).
    let mut tab_bomb = wasm_header();
    let mut tab_sec = Vec::new();
    push_leb_u32(&mut tab_sec, 1_000);
    for _ in 0..1_000 {
        tab_sec.push(0x70);
        tab_sec.push(0x00);
        push_leb_u32(&mut tab_sec, 2_000);
    }
    push_section(&mut tab_bomb, 4, &tab_sec);
    assert_compile_err(&tab_bomb, "1000 x 2000-element aggregate table bomb");
}

#[test]
fn rejects_missing_data_section_for_nonzero_datacount_and_oob_elem_global_get() {
    // DataCount = 1 with no Data section present.
    let mut missing_data = wasm_header();
    push_section(&mut missing_data, 12, &[0x01]);
    assert_compile_err(&missing_data, "nonzero datacount without data section");

    // DataCount = 0 with no Data section is valid.
    let mut zero_datacount = wasm_header();
    push_section(&mut zero_datacount, 12, &[0x00]);
    assert!(WebAssembly::compile(&zero_datacount).is_ok());

    // Element expression using global.get 0 when module declares 0 globals.
    let mut oob_elem_global = wasm_header();
    push_section(
        &mut oob_elem_global,
        9,
        &[
            0x01, // 1 segment
            0x05, // passive, expressions
            0x6F, // externref
            0x01, // 1 expr
            0x23, 0x00, 0x0B, // global.get 0; end
        ],
    );
    assert_compile_err(&oob_elem_global, "element global.get out of bounds");
}

// ---------------------------------------------------------------------------
// Valid module regression: RLE locals, element section, padded LEB128, execution
// ---------------------------------------------------------------------------

#[test]
fn valid_module_with_rle_locals_elements_and_padded_leb128_executes() {
    let mut wasm = wasm_header();

    // Type 0: (i32) -> (i32)
    push_section(&mut wasm, 1, &[0x01, 0x60, 0x01, 0x7F, 0x01, 0x7F]);
    // Func 0: type 0
    push_section(&mut wasm, 3, &[0x01, 0x00]);
    // Table 0: funcref, initial 1, max 2
    push_section(&mut wasm, 4, &[0x01, 0x70, 0x01, 0x01, 0x02]);
    // Memory 0: initial 1
    push_section(&mut wasm, 5, &[0x01, 0x00, 0x01]);
    // Export "compute" -> func 0
    let mut exp = Vec::new();
    push_leb_u32(&mut exp, 1);
    push_name(&mut exp, "compute");
    exp.extend_from_slice(&[0x00, 0x00]);
    push_section(&mut wasm, 7, &exp);
    // Element section: active segment table 0, offset 0, [func 0]
    push_section(&mut wasm, 9, &[0x01, 0x00, 0x41, 0x00, 0x0B, 0x01, 0x00]);
    // Code body:
    //   locals: 2 x i32, 1 x i64 (indices: 0=param, 1=i32, 2=i32, 3=i64)
    //   local.get 0; i32.const 10 (5-byte padded LEB128); i32.add; local.set 1;
    //   local.get 1; i32.load 0; local.get 1; i32.add; end
    let body: &[u8] = &[
        0x02, 0x02, 0x7F, 0x01, 0x7E, // 2 runs: (2, i32), (1, i64)
        0x20, 0x00, // local.get 0
        0x41, 0x8A, 0x80, 0x80, 0x80, 0x00, // i32.const 10 (padded 5-byte LEB128)
        0x6A, // i32.add -> param + 10
        0x21, 0x01, // local.set 1
        0x20, 0x01, // local.get 1
        0x28, 0x02, 0x00, // i32.load align=4 offset=0 (reads memory[param+10])
        0x20, 0x01, // local.get 1
        0x6A, // i32.add
        0x0B, // end
    ];
    let mut code = Vec::new();
    push_leb_u32(&mut code, 1);
    push_leb_u32(&mut code, body.len() as u32);
    code.extend_from_slice(body);
    push_section(&mut wasm, 10, &code);
    // Active data segment: store u32(100) at offset 16
    let mut data = vec![0x01, 0x00, 0x41, 0x10, 0x0B, 0x04];
    data.extend_from_slice(&100u32.to_le_bytes());
    push_section(&mut wasm, 11, &data);

    let mut src = WebAssembly::instantiate(&wasm, &ImportObject::new())
        .expect("valid module should instantiate");
    let out = src
        .instance
        .call_export("compute", &[WasmValue::I32(6)])
        .expect("compute(6) should succeed");
    assert_eq!(out, vec![WasmValue::I32(116)]);
}
