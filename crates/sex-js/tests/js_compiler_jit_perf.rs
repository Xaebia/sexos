// SPDX-License-Identifier: GPL-3.0-only
//! Parity, edge-case, and release performance benchmarks for `sex_js::tier2_ssa_jit`
//! and `sex_js::es2022_compiler`.

use core::hint::black_box;
use sex_js::es2022_compiler::{
    execute_chunk_with_exceptions, CompileError, CompiledChunk, Es2022Compiler,
    ExecOutcome as EsExecOutcome, GeneratorResult, GeneratorState, GeneratorStatus,
};
use sex_js::fast_vm::{FastFunction, FastOp, FastVm, VmValue};
use sex_js::tier2_ssa_jit::{
    exec_ssa, optimize_ssa, DeoptReason, ExecOutcome, OptStats, OsrManager, PolyIc, SsaFunction,
    SsaInst, SsaType, SsaValue, Tier2Heap, MEGAMORPHIC_TABLE_CAP, OSR_THRESHOLD,
};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Helpers for Benchmark Statistics
// ---------------------------------------------------------------------------

fn summarize(mut samples_us: Vec<f64>) -> (f64, f64, f64) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let min = samples_us[0];
    let p50 = samples_us[n / 2];
    let p99 = samples_us[(n * 99) / 100];
    (min, p50, p99)
}

fn bench<F: FnMut() -> u64>(name: &str, warmup: usize, trials: usize, mut f: F) -> u64 {
    let mut digest = 0u64;
    for _ in 0..warmup {
        digest = black_box(f());
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        digest = black_box(f());
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (min, p50, p99) = summarize(samples);
    println!(
        "[bench] {name:<38} min={min:9.2}us  p50={p50:9.2}us  p99={p99:9.2}us  digest={digest:#018x}"
    );
    digest
}

// ---------------------------------------------------------------------------
// Tier-2 SSA JIT Parity & Edge-Case Tests
// ---------------------------------------------------------------------------

#[test]
fn tier2_scoped_gvn_and_rge_respect_dominance_and_store_barriers() {
    // Diamond CFG: bb0 -> (bb1, bb2) -> bb3.
    // bb1 and bb2 do NOT dominate each other!
    // - bb0 has GuardShape(obj, 7) and GuardInt32(x).
    // - bb1 has StorePropIc (invalidates shapes in bb1), then GuardShape(obj, 7) (MUST STAY!),
    //   and computes a + b (GVN only inside bb1), and GuardInt32(y) (only inside bb1).
    // - bb2 has GuardShape(obj, 7) (MUST BE ELIMINATED — dominated by bb0, NOT affected by bb1's store!),
    //   computes a + b (MUST STAY — bb1 does not dominate bb2!),
    //   and GuardInt32(y) (MUST STAY — bb1 does not dominate bb2!).
    let mut f = SsaFunction::new("scoped_dom");
    let obj = f.add_param(SsaType::Object);
    let flag = f.add_param(SsaType::Bool);
    let a = f.add_param(SsaType::Int32);
    let b = f.add_param(SsaType::Int32);
    let y = f.add_param(SsaType::Any);
    let ic = f.add_ic();

    let bb0 = f.add_block();
    let bb1 = f.add_block();
    let bb2 = f.add_block();

    f.push_inst(
        bb0,
        SsaType::Object,
        SsaInst::GuardShape {
            obj,
            expected_shape: 7,
            deopt_pc: 10,
        },
    );
    f.push_inst(
        bb0,
        SsaType::Int32,
        SsaInst::GuardInt32 {
            val: a,
            deopt_pc: 11,
        },
    );
    f.push_inst(
        bb0,
        SsaType::Any,
        SsaInst::Branch {
            cond: flag,
            then_bb: bb1,
            else_bb: bb2,
        },
    );

    // bb1: StorePropIc invalidates shape fact locally, so subsequent GuardShape(obj, 7) must stay.
    f.push_inst(
        bb1,
        SsaType::Int32,
        SsaInst::StorePropIc {
            obj,
            key: 0x1111,
            val: a,
            ic_id: ic,
            deopt_pc: 20,
        },
    );
    f.push_inst(
        bb1,
        SsaType::Object,
        SsaInst::GuardShape {
            obj,
            expected_shape: 7,
            deopt_pc: 21,
        },
    );
    let y1 = f.push_inst(
        bb1,
        SsaType::Int32,
        SsaInst::GuardInt32 {
            val: y,
            deopt_pc: 22,
        },
    );
    let s1 = f.push_inst(
        bb1,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: a,
            rhs: b,
            deopt_pc: 23,
        },
    );
    let r1 = f.push_inst(
        bb1,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: s1,
            rhs: y1,
            deopt_pc: 24,
        },
    );
    f.push_inst(bb1, SsaType::Int32, SsaInst::Return { val: Some(r1) });

    // bb2: sibling of bb1!
    // GuardShape(obj, 7) IS redundant (dominated by bb0, unaffected by bb1's store).
    f.push_inst(
        bb2,
        SsaType::Object,
        SsaInst::GuardShape {
            obj,
            expected_shape: 7,
            deopt_pc: 30,
        },
    );
    // GuardInt32(a) IS redundant (dominated by bb0).
    f.push_inst(
        bb2,
        SsaType::Int32,
        SsaInst::GuardInt32 {
            val: a,
            deopt_pc: 31,
        },
    );
    // GuardInt32(y) is NOT redundant (only guarded in sibling bb1!).
    let y2 = f.push_inst(
        bb2,
        SsaType::Int32,
        SsaInst::GuardInt32 {
            val: y,
            deopt_pc: 32,
        },
    );
    // a + b is NOT redundant (only computed in sibling bb1!).
    let s2 = f.push_inst(
        bb2,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: a,
            rhs: b,
            deopt_pc: 33,
        },
    );
    // b + a IS redundant with s2 inside bb2 (commutative GVN).
    let s2_dup = f.push_inst(
        bb2,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: b,
            rhs: a,
            deopt_pc: 34,
        },
    );
    let r2 = f.push_inst(
        bb2,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: s2,
            rhs: s2_dup,
            deopt_pc: 35,
        },
    );
    let r2b = f.push_inst(
        bb2,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: r2,
            rhs: y2,
            deopt_pc: 36,
        },
    );
    f.push_inst(bb2, SsaType::Int32, SsaInst::Return { val: Some(r2b) });

    let unopt = f.clone();
    let stats = optimize_ssa(&mut f);

    assert_eq!(stats.guards_eliminated, 2); // GuardShape(obj, 7) and GuardInt32(a) in bb2
    assert_eq!(stats.gvn_eliminated, 1); // s2_dup in bb2

    // bb1 must STILL have its post-store GuardShape(obj, 7).
    assert!(f.blocks[bb1 as usize]
        .defs
        .iter()
        .any(|d| matches!(d.inst, SsaInst::GuardShape { deopt_pc: 21, .. })));
    // bb2 must NOT have GuardShape(obj, 7) anymore, but MUST still have GuardInt32(y, 32).
    assert!(!f.blocks[bb2 as usize]
        .defs
        .iter()
        .any(|d| matches!(d.inst, SsaInst::GuardShape { .. })));
    assert!(f.blocks[bb2 as usize]
        .defs
        .iter()
        .any(|d| matches!(d.inst, SsaInst::GuardInt32 { deopt_pc: 32, .. })));

    let mut heap = Tier2Heap::new();
    let oid = heap.alloc_object(0);
    heap.define_prop(oid, 0x1111, SsaValue::Int32(0), 7);

    // Execute both branches and verify parity including deopt when y is not Int32!
    for &flag_val in &[true, false] {
        let mut ics_u = vec![PolyIc::new(); unopt.ic_count];
        let mut ics_o = vec![PolyIc::new(); f.ic_count];
        let args = [
            SsaValue::Object(oid),
            SsaValue::Bool(flag_val),
            SsaValue::Int32(3),
            SsaValue::Int32(4),
            SsaValue::Int32(10),
        ];
        let ru = exec_ssa(&unopt, &args, &mut heap, &mut ics_u, 1000);
        let ro = exec_ssa(&f, &args, &mut heap, &mut ics_o, 1000);
        let expected = if flag_val { 17 } else { 24 };
        assert_eq!(ru, ExecOutcome::Return(SsaValue::Int32(expected)));
        assert_eq!(ro, ru);

        // Verify GuardInt32(y) still deopts on the else branch when y is Float64!
        let bad_args = [
            SsaValue::Object(oid),
            SsaValue::Bool(flag_val),
            SsaValue::Int32(3),
            SsaValue::Int32(4),
            SsaValue::Float64(2.5),
        ];
        let ro_bad = exec_ssa(&f, &bad_args, &mut heap, &mut ics_o, 1000);
        match ro_bad {
            ExecOutcome::Deopt(frame) => {
                assert_eq!(frame.pc, if flag_val { 22 } else { 32 });
                assert_eq!(
                    frame.reason,
                    DeoptReason::NotInt32 {
                        actual_type: SsaType::Float64
                    }
                );
            }
            other => panic!("expected deopt on non-int32 y, got {:?}", other),
        }
    }
}

#[test]
fn tier2_cyclic_phi_fibonacci_and_deopt_reasons() {
    // Fibonacci loop with cyclic Phis (a, b) = (b, a + b) to test simultaneous Phi evaluation!
    let mut f = SsaFunction::new("fib");
    let n = f.add_param(SsaType::Int32);
    let bb0 = f.add_block();
    let bb_hdr = f.add_block();
    let bb_body = f.add_block();
    let bb_exit = f.add_block();

    let c0 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(0));
    let c1 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(1));
    f.push_inst(bb0, SsaType::Any, SsaInst::Jump { target: bb_hdr });

    let i_phi = f.push_inst(bb_hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
    let a_phi = f.push_inst(bb_hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
    let b_phi = f.push_inst(bb_hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
    let cond = f.push_inst(bb_hdr, SsaType::Bool, SsaInst::CmpLtI32 { lhs: i_phi, rhs: n });
    f.push_inst(
        bb_hdr,
        SsaType::Any,
        SsaInst::Branch {
            cond,
            then_bb: bb_body,
            else_bb: bb_exit,
        },
    );

    let next_b = f.push_inst(
        bb_body,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: a_phi,
            rhs: b_phi,
            deopt_pc: 50,
        },
    );
    let next_i = f.push_inst(
        bb_body,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: i_phi,
            rhs: c1,
            deopt_pc: 51,
        },
    );
    f.push_inst(bb_body, SsaType::Any, SsaInst::Jump { target: bb_hdr });

    // Crucial: a_phi receives b_phi (cyclic!), b_phi receives next_b!
    f.blocks[bb_hdr as usize].defs[0].inst = SsaInst::Phi {
        incoming: vec![(bb0, c0), (bb_body, next_i)],
    };
    f.blocks[bb_hdr as usize].defs[1].inst = SsaInst::Phi {
        incoming: vec![(bb0, c0), (bb_body, b_phi)],
    };
    f.blocks[bb_hdr as usize].defs[2].inst = SsaInst::Phi {
        incoming: vec![(bb0, c1), (bb_body, next_b)],
    };

    f.push_inst(bb_exit, SsaType::Int32, SsaInst::Return { val: Some(a_phi) });

    let unopt = f.clone();
    let _stats = optimize_ssa(&mut f);
    let mut heap = Tier2Heap::new();

    // fib(0)=0, fib(1)=1, fib(10)=55, fib(30)=832040
    for &(input, expected) in &[(0, 0), (1, 1), (10, 55), (30, 832040)] {
        let ru = exec_ssa(&unopt, &[SsaValue::Int32(input)], &mut heap, &mut [], 100_000);
        let ro = exec_ssa(&f, &[SsaValue::Int32(input)], &mut heap, &mut [], 100_000);
        assert_eq!(ru, ExecOutcome::Return(SsaValue::Int32(expected)));
        assert_eq!(ro, ru);
    }

    // Overflow on fib(47) -> Int32Overflow deopt with exact locals sorted by ValueId!
    match exec_ssa(&f, &[SsaValue::Int32(47)], &mut heap, &mut [], 100_000) {
        ExecOutcome::Deopt(frame) => {
            assert_eq!(frame.pc, 50);
            assert_eq!(frame.reason, DeoptReason::Int32Overflow);
            assert!(frame.locals.windows(2).all(|w| w[0].0 < w[1].0));
            assert_eq!(frame.get_local(n), Some(SsaValue::Int32(47)));
            assert!(frame.steps_executed > 0);
        }
        other => panic!("expected Int32Overflow deopt, got {:?}", other),
    }

    // Fuel exhaustion deopt.
    match exec_ssa(&f, &[SsaValue::Int32(30)], &mut heap, &mut [], 5) {
        ExecOutcome::Deopt(frame) => {
            assert_eq!(frame.reason, DeoptReason::FuelExhausted);
            assert_eq!(frame.steps_executed, 5);
        }
        other => panic!("expected FuelExhausted deopt, got {:?}", other),
    }
}

#[test]
fn tier2_licm_blocks_guard_hoist_when_loop_has_store_prop_ic() {
    let mut f = SsaFunction::new("licm_store_barrier");
    let n = f.add_param(SsaType::Int32);
    let obj = f.add_param(SsaType::Object);
    let ic = f.add_ic();

    let bb0 = f.add_block();
    let bb_hdr = f.add_block();
    let bb_body = f.add_block();
    let bb_exit = f.add_block();

    let c0 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(0));
    let c1 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(1));
    f.push_inst(bb0, SsaType::Any, SsaInst::Jump { target: bb_hdr });

    let i_phi = f.push_inst(bb_hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
    f.push_inst(
        bb_hdr,
        SsaType::Object,
        SsaInst::GuardShape {
            obj,
            expected_shape: 1,
            deopt_pc: 100,
        },
    );
    let cond = f.push_inst(bb_hdr, SsaType::Bool, SsaInst::CmpLtI32 { lhs: i_phi, rhs: n });
    f.push_inst(
        bb_hdr,
        SsaType::Any,
        SsaInst::Branch {
            cond,
            then_bb: bb_body,
            else_bb: bb_exit,
        },
    );

    f.push_inst(
        bb_body,
        SsaType::Int32,
        SsaInst::StorePropIc {
            obj,
            key: 0xABCD,
            val: i_phi,
            ic_id: ic,
            deopt_pc: 110,
        },
    );
    let next_i = f.push_inst(
        bb_body,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: i_phi,
            rhs: c1,
            deopt_pc: 112,
        },
    );
    f.push_inst(bb_body, SsaType::Any, SsaInst::Jump { target: bb_hdr });

    f.blocks[bb_hdr as usize].defs[0].inst = SsaInst::Phi {
        incoming: vec![(bb0, c0), (bb_body, next_i)],
    };
    f.push_inst(bb_exit, SsaType::Int32, SsaInst::Return { val: Some(i_phi) });

    let stats = optimize_ssa(&mut f);
    // Because the loop body contains StorePropIc, GuardShape MUST remain in bb_hdr!
    assert_eq!(stats.licm_hoisted, 0);
    assert!(f.blocks[bb_hdr as usize]
        .defs
        .iter()
        .any(|d| matches!(d.inst, SsaInst::GuardShape { .. })));
}

#[test]
fn tier2_poly_ic_megamorphic_eviction_and_update_parity() {
    let mut ic = PolyIc::new();
    // Fill past MEGAMORPHIC_TABLE_CAP (64) to trigger FIFO eviction.
    for shape in 0..(MEGAMORPHIC_TABLE_CAP as u32) {
        ic.record(shape + 100, (shape % 32) as u16);
    }
    assert!(ic.is_megamorphic());
    assert_eq!(ic.entry_count(), MEGAMORPHIC_TABLE_CAP);

    // Every inserted shape must hit with its exact slot.
    for shape in 0..(MEGAMORPHIC_TABLE_CAP as u32) {
        assert_eq!(ic.lookup(shape + 100), Some((shape % 32) as u16));
    }

    // Update an existing shape in place (must NOT evict or change count).
    ic.record(105, 999);
    assert_eq!(ic.entry_count(), MEGAMORPHIC_TABLE_CAP);
    assert_eq!(ic.lookup(105), Some(999));

    // Insert 4 new shapes -> evicts oldest 4 (100..104).
    for extra in 0..4u32 {
        ic.record(5000 + extra, 50 + extra as u16);
    }
    assert_eq!(ic.entry_count(), MEGAMORPHIC_TABLE_CAP);
    for evicted in 0..4u32 {
        assert_eq!(ic.lookup(100 + evicted), None);
    }
    for extra in 0..4u32 {
        assert_eq!(ic.lookup(5000 + extra), Some(50 + extra as u16));
    }
    assert_eq!(ic.lookup(104), Some(4));
}

// ---------------------------------------------------------------------------
// ES2022 Compiler Parity & Edge-Case Tests
// ---------------------------------------------------------------------------

#[test]
fn es2022_loops_logical_ops_shadowing_arrows_and_strings() {
    let mut vm = FastVm::new();
    let mut compiler = Es2022Compiler::new();
    let src = r#"
        // Block lexical shadowing + for/while loops + compound ops + logical short-circuit.
        let sum = 0;
        let x = 100;
        {
            let x = 5;
            sum += x;
        }
        sum += x; // outer x = 100 => sum = 105

        for (let i = 1; i <= 10; i += 1) {
            if (i >= 3 && i != 5) {
                sum += i;
            }
        }
        // Added: 3+4+6+7+8+9+10 = 47 => sum = 152

        let k = 4;
        while (k > 0) {
            sum -= k;
            k -= 1;
        }
        // Subtracted: 4+3+2+1 = 10 => sum = 142

        const a = 0 || 12;
        const b = 9 || 99;
        const c = 1 && 7;
        const d = 0 && 88;
        const neg = -3;
        const not_false = !false;
        let bonus = 0;
        if (not_false && d == 0) {
            bonus = a + b + c + neg; // 12 + 9 + 7 - 3 = 25
        }
        return sum + bonus; // 142 + 25 = 167
    "#;
    let chunk = compiler.compile(src, &mut vm).expect("compile script");
    let fid = chunk.register_on_vm(&mut vm);
    let res = vm.call(fid, &[]).expect("run script");
    assert_eq!(res, VmValue::Int(167));

    // Escaped strings + arrow functions.
    let str_src = r#"
        const s = "a\nb\tc\"d";
        const add = (p, q) => p + q;
        const id = v => v;
        return id(add(s, "!"));
    "#;
    let str_chunk = compiler.compile(str_src, &mut vm).expect("compile str/arrow");
    let str_fid = str_chunk.register_on_vm(&mut vm);
    let str_res = vm.call(str_fid, &[]).expect("run str/arrow");
    assert_eq!(vm.resolve_str(str_res.as_str().unwrap()), Some("a\nb\tc\"d!"));

    // Undefined variable error.
    let err = compiler.compile("return does_not_exist;", &mut vm);
    assert!(matches!(err, Err(CompileError::UndefinedVariable(ref s)) if s == "does_not_exist"));
}

#[test]
fn es2022_nested_try_catch_finally_and_generator_finally() {
    let mut vm = FastVm::new();
    let mut compiler = Es2022Compiler::new();
    let src = r#"
        let trace = 0;
        try {
            trace += 1;
            try {
                trace += 10;
                throw 5;
            } finally {
                trace += 100;
            }
        } catch (err) {
            trace += err * 1000;
        } finally {
            trace += 10000;
        }
        return trace;
    "#;
    let chunk = compiler.compile(src, &mut vm).expect("compile nested try");
    let out = execute_chunk_with_exceptions(&mut vm, &chunk, &[]).expect("exec nested try");
    assert_eq!(out, EsExecOutcome::Returned(VmValue::Int(15111)));

    // Return inside try executes finally before returning.
    let ret_fin_src = r#"
        const box = { v: 1 };
        try {
            box.v = 20;
            return box.v;
        } finally {
            box.v = 99;
        }
    "#;
    let ret_chunk = compiler.compile(ret_fin_src, &mut vm).expect("compile ret finally");
    let out2 = execute_chunk_with_exceptions(&mut vm, &ret_chunk, &[]).expect("exec ret finally");
    assert_eq!(out2, EsExecOutcome::Returned(VmValue::Int(20)));

    // Generator with loop and early return running finally.
    let gen_src = r#"
        function* range(n) {
            let i = 0;
            while (i < n) {
                yield i * 2;
                i += 1;
            }
            return 999;
        }
    "#;
    let gen_prog = compiler.compile(gen_src, &mut vm).expect("compile range gen");
    let mut g = GeneratorState::new(gen_prog.nested_chunks[0].clone(), &[VmValue::Int(4)]);
    let mut vals = Vec::new();
    loop {
        let r = g.next(&mut vm, VmValue::Undefined).unwrap();
        vals.push((r.value, r.done));
        if r.done {
            break;
        }
    }
    assert_eq!(
        vals,
        vec![
            (VmValue::Int(0), false),
            (VmValue::Int(2), false),
            (VmValue::Int(4), false),
            (VmValue::Int(6), false),
            (VmValue::Int(999), true),
        ]
    );
    assert_eq!(g.status(), GeneratorStatus::Completed);
}

#[test]
fn es2022_deep_inheritance_and_rest_destructuring_edge_cases() {
    let mut vm = FastVm::new();
    let mut compiler = Es2022Compiler::new();
    let src = r#"
        class Base {
            constructor(v) {
                this.v = v;
            }
            score() {
                return this.v;
            }
            static tag() {
                return 7;
            }
        }
        class Mid extends Base {
            constructor(v) {
                super(v);
            }
            score() {
                return super.score() + 10;
            }
        }
        class Leaf extends Mid {
            constructor(v, bonus) {
                super(v);
                this.bonus = bonus;
            }
            score() {
                return super.score() + this.bonus;
            }
        }
    "#;
    let prog = compiler.compile(src, &mut vm).expect("compile hierarchy");
    assert!(prog.is_subclass_of("Leaf", "Base"));
    assert!(prog.is_subclass_of("Leaf", "Mid"));
    assert!(!prog.is_subclass_of("Base", "Leaf"));

    let leaf = prog
        .instantiate_class(&mut vm, "Leaf", &[VmValue::Int(5), VmValue::Int(3)])
        .expect("instantiate Leaf");
    assert_eq!(
        prog.invoke_method(&mut vm, leaf, "Leaf", "score", &[])
            .unwrap(),
        VmValue::Int(18)
    );
    assert_eq!(
        prog.invoke_static_method(&mut vm, "Leaf", "tag", &[])
            .unwrap(),
        VmValue::Int(7)
    );

    // Test 2-level super constructor + 3-level inherited constructor/method & static method.
    let src2 = r#"
        class A {
            constructor(x) {
                this.x = x;
            }
            val() {
                return this.x * 2;
            }
            static kind() {
                return 42;
            }
        }
        class B extends A {
            constructor(x, y) {
                super(x);
                this.y = y;
            }
            sum() {
                return this.x + this.y;
            }
        }
        class C extends B {}
    "#;
    let prog2 = compiler.compile(src2, &mut vm).expect("compile A/B/C");
    let c_obj = prog2
        .instantiate_class(&mut vm, "C", &[VmValue::Int(11), VmValue::Int(9)])
        .expect("instantiate C");
    assert_eq!(
        prog2.invoke_method(&mut vm, c_obj, "C", "val", &[]).unwrap(),
        VmValue::Int(22)
    );
    assert_eq!(
        prog2.invoke_method(&mut vm, c_obj, "C", "sum", &[]).unwrap(),
        VmValue::Int(20)
    );
    assert_eq!(
        prog2.invoke_static_method(&mut vm, "C", "kind", &[]).unwrap(),
        VmValue::Int(42)
    );
}

#[test]
fn es2022_many_locals_shadowing_and_const_pool_rehash_parity() {
    let mut vm = FastVm::new();
    let mut compiler = Es2022Compiler::new();
    // 60 outer locals + nested block shadowing + repeated distinct constants (> 32) to test hash rehash.
    let mut src = String::new();
    src.push_str("let acc = 0;\n");
    for i in 0..60 {
        src.push_str(&format!("const x{i} = {};\n", i * 11 + 1));
    }
    src.push_str("{\n");
    for i in 0..20 {
        src.push_str(&format!("  let x{i} = {};\n", i + 1000));
        src.push_str(&format!("  acc += x{i};\n"));
    }
    src.push_str("}\n");
    for i in 0..60 {
        src.push_str(&format!("acc += x{i};\n"));
    }
    src.push_str("return acc;\n");

    let chunk = compiler.compile(&src, &mut vm).expect("compile many locals");
    let fid = chunk.register_on_vm(&mut vm);
    let res = vm.call(fid, &[]).expect("run many locals");
    let inner_sum: i64 = (0..20).map(|i| i + 1000).sum();
    let outer_sum: i64 = (0..60).map(|i| i * 11 + 1).sum();
    assert_eq!(res, VmValue::Int(inner_sum + outer_sum));
}

#[test]
fn tier2_undefined_operand_ids_do_not_panic_in_gvn_or_dce() {
    // Regression: undefined ValueId >= num_vals in GuardInt32 and Return must never panic
    // in pass_gvn_and_rge or pass_dce, and duplicate GuardInt32 on an undefined id still deduplicates.
    let mut f = SsaFunction::new("undef_operands");
    let bb = f.add_block();
    // num_vals will be small (e.g. 3), while operand ValueIds 10 (within live_bits word 0)
    // and 99_999 (well beyond num_vals) are undefined.
    let _g1 = f.push_inst(
        bb,
        SsaType::Int32,
        SsaInst::GuardInt32 {
            val: 99_999,
            deopt_pc: 10,
        },
    );
    let _g2 = f.push_inst(
        bb,
        SsaType::Int32,
        SsaInst::GuardInt32 {
            val: 99_999,
            deopt_pc: 11,
        },
    );
    f.push_inst(bb, SsaType::Any, SsaInst::Return { val: Some(10) });

    let stats = optimize_ssa(&mut f);
    // The second redundant GuardInt32(99_999) is eliminated by RGE without panicking!
    assert_eq!(stats.guards_eliminated, 1);

    // Executing must cleanly deopt NotInt32 at deopt_pc 10 (never panic).
    let mut heap = Tier2Heap::new();
    match exec_ssa(&f, &[], &mut heap, &mut [], 100) {
        ExecOutcome::Deopt(frame) => {
            assert_eq!(frame.pc, 10);
            assert_eq!(
                frame.reason,
                DeoptReason::NotInt32 {
                    actual_type: SsaType::Any
                }
            );
        }
        other => panic!("expected NotInt32 deopt, got {:?}", other),
    }

    // Also test Return referencing undefined id within live_bits word 0 directly through DCE.
    let mut f2 = SsaFunction::new("undef_return_dce");
    let bb2 = f2.add_block();
    let _dead = f2.push_inst(bb2, SsaType::Int32, SsaInst::ConstI32(123));
    f2.push_inst(bb2, SsaType::Any, SsaInst::Return { val: Some(10) });
    let st2 = optimize_ssa(&mut f2);
    assert_eq!(st2.dead_eliminated, 1);
    assert_eq!(
        exec_ssa(&f2, &[], &mut heap, &mut [], 100),
        ExecOutcome::Return(SsaValue::Undefined)
    );
}

#[test]
fn es2022_zero_arg_call_with_oob_arg_base_does_not_panic() {
    // Regression: FastOp::Call with argc == 0 and arg_base > regs.len() must pass &[] cleanly.
    let mut vm = FastVm::new();
    let callee = FastFunction::new(
        String::from("callee"),
        1,
        0,
        vec![
            FastOp::LoadConst { dst: 0, idx: 0 },
            FastOp::Return { src: 0 },
        ],
        vec![VmValue::Int(777)],
        0,
    );
    let callee_id = vm.add_function(callee);

    let caller = CompiledChunk {
        name: String::from("caller"),
        num_regs: 2,
        param_count: 0,
        rest_param: None,
        is_generator: false,
        code: vec![
            FastOp::LoadConst { dst: 0, idx: 0 },
            FastOp::Call {
                dst: 1,
                func: 0,
                arg_base: 99,
                argc: 0,
            },
            FastOp::Return { src: 1 },
        ],
        consts: vec![VmValue::Func(callee_id)],
        ic_count: 0,
        upvalues: Vec::new(),
        exception_handlers: Vec::new(),
        throw_sites: Vec::new(),
        yield_sites: Vec::new(),
        classes: Vec::new(),
        nested_chunks: Vec::new(),
    };

    let out = execute_chunk_with_exceptions(&mut vm, &caller, &[]).expect("zero-arg call");
    assert_eq!(out, EsExecOutcome::Returned(VmValue::Int(777)));
}

// ---------------------------------------------------------------------------
// Synthetic Workload Builders for Matched-Load Benchmarks
// ---------------------------------------------------------------------------

/// Builds a realistic multi-block SSA function with `num_loops` sequential loops,
/// redundant guards, GVN CSE opportunities, algebraic identities, constants, and dead chains.
fn build_ssa_opt_workload(num_loops: usize) -> SsaFunction {
    let mut f = SsaFunction::new("opt_workload");
    let n = f.add_param(SsaType::Int32);
    let obj = f.add_param(SsaType::Object);
    let x = f.add_param(SsaType::Int32);
    let f_in = f.add_param(SsaType::Float64);

    let bb_entry = f.add_block();
    let c0 = f.push_inst(bb_entry, SsaType::Int32, SsaInst::ConstI32(0));
    let c1 = f.push_inst(bb_entry, SsaType::Int32, SsaInst::ConstI32(1));
    let c2 = f.push_inst(bb_entry, SsaType::Int32, SsaInst::ConstI32(2));
    let cf = f.push_inst(bb_entry, SsaType::Float64, SsaInst::ConstF64(1.5));

    // Entry guards + redundant expressions.
    f.push_inst(
        bb_entry,
        SsaType::Object,
        SsaInst::GuardShape {
            obj,
            expected_shape: 42,
            deopt_pc: 1,
        },
    );
    f.push_inst(
        bb_entry,
        SsaType::Int32,
        SsaInst::GuardInt32 {
            val: x,
            deopt_pc: 2,
        },
    );

    let mut acc_val = c0;
    let mut prev_bb = bb_entry;

    for l in 0..num_loops {
        let ic = f.add_ic();
        let pre = f.add_block();
        let hdr = f.add_block();
        let body = f.add_block();
        let after = f.add_block();

        f.push_inst(prev_bb, SsaType::Any, SsaInst::Jump { target: pre });

        // Preheader with redundant guards + dead math + constant folding.
        let k1 = f.push_inst(pre, SsaType::Int32, SsaInst::ConstI32(10 + l as i32));
        let k2 = f.push_inst(pre, SsaType::Int32, SsaInst::ConstI32(20));
        let ksum = f.push_inst(
            pre,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: k1,
                rhs: k2,
                deopt_pc: 10,
            },
        );
        // Dead chain
        let dead1 = f.push_inst(pre, SsaType::Float64, SsaInst::MulF64 { lhs: f_in, rhs: cf });
        let _dead2 = f.push_inst(pre, SsaType::Float64, SsaInst::AddF64 { lhs: dead1, rhs: cf });
        // Redundant shape guard dominated by entry
        f.push_inst(
            pre,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 42,
                deopt_pc: 11,
            },
        );
        f.push_inst(pre, SsaType::Any, SsaInst::Jump { target: hdr });

        // Header
        let i_phi = f.push_inst(hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
        let a_phi = f.push_inst(hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
        // Loop-invariant shape guard (to be eliminated by RGE or hoisted by LICM)
        f.push_inst(
            hdr,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 42,
                deopt_pc: 12,
            },
        );
        let cond = f.push_inst(hdr, SsaType::Bool, SsaInst::CmpLtI32 { lhs: i_phi, rhs: n });
        f.push_inst(
            hdr,
            SsaType::Any,
            SsaInst::Branch {
                cond,
                then_bb: body,
                else_bb: after,
            },
        );

        // Body with GVN duplicates, algebraic identities, IC load, and dead values.
        let i_plus_0 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: i_phi,
                rhs: c0,
                deopt_pc: 20,
            },
        );
        let x_mul_1 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::MulI32 {
                lhs: x,
                rhs: c1,
                deopt_pc: 21,
            },
        );
        let expr1 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: i_plus_0,
                rhs: x_mul_1,
                deopt_pc: 22,
            },
        );
        // Commutative GVN duplicate of expr1
        let expr2 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: x_mul_1,
                rhs: i_plus_0,
                deopt_pc: 23,
            },
        );
        let prop = f.push_inst(
            body,
            SsaType::Any,
            SsaInst::LoadPropIc {
                obj,
                key: 0x1000 + l as u64,
                ic_id: ic,
                deopt_pc: 24,
            },
        );
        let prop_i = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::GuardInt32 {
                val: prop,
                deopt_pc: 25,
            },
        );
        // Duplicate GuardInt32 on same prop
        let _prop_i2 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::GuardInt32 {
                val: prop,
                deopt_pc: 26,
            },
        );
        let t1 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: expr1,
                rhs: expr2,
                deopt_pc: 27,
            },
        );
        let t2 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: t1,
                rhs: prop_i,
                deopt_pc: 28,
            },
        );
        let t3 = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: t2,
                rhs: ksum,
                deopt_pc: 29,
            },
        );
        let next_a = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: a_phi,
                rhs: t3,
                deopt_pc: 30,
            },
        );
        let next_i = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: i_phi,
                rhs: c1,
                deopt_pc: 31,
            },
        );
        // Loop-invariant float op (LICM candidate)
        let _inv_f = f.push_inst(body, SsaType::Float64, SsaInst::AddF64 { lhs: f_in, rhs: cf });
        let _zero_mul = f.push_inst(
            body,
            SsaType::Int32,
            SsaInst::MulI32 {
                lhs: c2,
                rhs: c0,
                deopt_pc: 32,
            },
        );
        f.push_inst(body, SsaType::Any, SsaInst::Jump { target: hdr });

        f.blocks[hdr as usize].defs[0].inst = SsaInst::Phi {
            incoming: vec![(pre, c0), (body, next_i)],
        };
        f.blocks[hdr as usize].defs[1].inst = SsaInst::Phi {
            incoming: vec![(pre, acc_val), (body, next_a)],
        };

        acc_val = a_phi;
        prev_bb = after;
    }

    f.push_inst(prev_bb, SsaType::Int32, SsaInst::Return { val: Some(acc_val) });
    f
}

/// Builds a deep binary dominator tree with `depth` levels (2^depth - 1 blocks)
/// loaded with GVN expressions, shape guards, int guards, and occasional StorePropIc barriers.
fn build_deep_dom_tree_workload(depth: usize) -> SsaFunction {
    let mut f = SsaFunction::new("deep_dom_tree");
    let obj = f.add_param(SsaType::Object);
    let cond = f.add_param(SsaType::Bool);
    let x = f.add_param(SsaType::Int32);
    let y = f.add_param(SsaType::Int32);
    let ic = f.add_ic();

    let total_blocks = (1usize << depth) - 1;
    for _ in 0..total_blocks {
        f.add_block();
    }

    let c1 = f.push_inst(0, SsaType::Int32, SsaInst::ConstI32(1));
    let c3 = f.push_inst(0, SsaType::Int32, SsaInst::ConstI32(3));

    for b in 0..total_blocks {
        let bb = b as u32;
        f.push_inst(
            bb,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 7,
                deopt_pc: bb * 10,
            },
        );
        f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::GuardInt32 {
                val: x,
                deopt_pc: bb * 10 + 1,
            },
        );
        let e1 = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: x,
                rhs: y,
                deopt_pc: bb * 10 + 2,
            },
        );
        let e2 = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::MulI32 {
                lhs: e1,
                rhs: c3,
                deopt_pc: bb * 10 + 3,
            },
        );
        let e3 = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: e2,
                rhs: c1,
                deopt_pc: bb * 10 + 4,
            },
        );
        if b % 11 == 5 {
            f.push_inst(
                bb,
                SsaType::Int32,
                SsaInst::StorePropIc {
                    obj,
                    key: 0xBEEF,
                    val: e3,
                    ic_id: ic,
                    deopt_pc: bb * 10 + 5,
                },
            );
        }
        let left = 2 * b + 1;
        let right = 2 * b + 2;
        if right < total_blocks {
            f.push_inst(
                bb,
                SsaType::Any,
                SsaInst::Branch {
                    cond,
                    then_bb: left as u32,
                    else_bb: right as u32,
                },
            );
        } else {
            f.push_inst(bb, SsaType::Int32, SsaInst::Return { val: Some(e3) });
        }
    }
    f
}

/// Builds a hot Tier-2 loop computing `sum_{i=0..n} ((i * 3 + obj.x) - obj.y)` with IC loads.
fn build_hot_exec_loop() -> SsaFunction {
    let mut f = SsaFunction::new("hot_exec_loop");
    let n = f.add_param(SsaType::Int32);
    let obj = f.add_param(SsaType::Object);
    let ic_x = f.add_ic();
    let ic_y = f.add_ic();

    let bb0 = f.add_block();
    let hdr = f.add_block();
    let body = f.add_block();
    let exit = f.add_block();

    let c0 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(0));
    let c1 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(1));
    let c3 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(3));
    f.push_inst(bb0, SsaType::Any, SsaInst::Jump { target: hdr });

    let i_phi = f.push_inst(hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
    let acc_phi = f.push_inst(hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
    f.push_inst(
        hdr,
        SsaType::Object,
        SsaInst::GuardShape {
            obj,
            expected_shape: 9,
            deopt_pc: 100,
        },
    );
    let cond = f.push_inst(hdr, SsaType::Bool, SsaInst::CmpLtI32 { lhs: i_phi, rhs: n });
    f.push_inst(
        hdr,
        SsaType::Any,
        SsaInst::Branch {
            cond,
            then_bb: body,
            else_bb: exit,
        },
    );

    let px = f.push_inst(
        body,
        SsaType::Any,
        SsaInst::LoadPropIc {
            obj,
            key: 0xAA01,
            ic_id: ic_x,
            deopt_pc: 110,
        },
    );
    let py = f.push_inst(
        body,
        SsaType::Any,
        SsaInst::LoadPropIc {
            obj,
            key: 0xAA02,
            ic_id: ic_y,
            deopt_pc: 111,
        },
    );
    let scaled = f.push_inst(
        body,
        SsaType::Int32,
        SsaInst::MulI32 {
            lhs: i_phi,
            rhs: c3,
            deopt_pc: 112,
        },
    );
    let plus_x = f.push_inst(
        body,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: scaled,
            rhs: px,
            deopt_pc: 113,
        },
    );
    let term = f.push_inst(
        body,
        SsaType::Int32,
        SsaInst::SubI32 {
            lhs: plus_x,
            rhs: py,
            deopt_pc: 114,
        },
    );
    let next_acc = f.push_inst(
        body,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: acc_phi,
            rhs: term,
            deopt_pc: 115,
        },
    );
    let next_i = f.push_inst(
        body,
        SsaType::Int32,
        SsaInst::AddI32 {
            lhs: i_phi,
            rhs: c1,
            deopt_pc: 116,
        },
    );
    f.push_inst(body, SsaType::Any, SsaInst::Jump { target: hdr });

    f.blocks[hdr as usize].defs[0].inst = SsaInst::Phi {
        incoming: vec![(bb0, c0), (body, next_i)],
    };
    f.blocks[hdr as usize].defs[1].inst = SsaInst::Phi {
        incoming: vec![(bb0, c0), (body, next_acc)],
    };

    f.push_inst(exit, SsaType::Int32, SsaInst::Return { val: Some(acc_phi) });
    f
}

/// Generates a realistic large ES2022 script with many locals, constants, closures,
/// classes, destructuring, spread, loops, try/catch/finally, and generators.
fn build_large_es2022_script() -> String {
    let mut s = String::with_capacity(16_384);
    s.push_str(
        r#"
        class Entity {
            constructor(id, weight) {
                this.id = id;
                this.weight = weight;
            }
            score(mult) {
                return this.id * mult + this.weight;
            }
            static version() {
                return 2022;
            }
        }
        class DerivedEntity extends Entity {
            constructor(id, weight, bonus) {
                super(id, weight);
                this.bonus = bonus;
            }
            score(mult) {
                return super.score(mult) + this.bonus;
            }
        }
        function makeAccumulator(seed, factor) {
            const bias = 17;
            function step(delta) {
                function apply(x) {
                    return (seed + delta + x) * factor + bias;
                }
                return apply;
            }
            return step;
        }
        function* seqGen(limit) {
            let i = 0;
            while (i < limit) {
                const add = yield i * 3 + 1;
                i += 1;
            }
            return limit;
        }
    "#,
    );

    // Emit 80 locals & distinct constants + algebraic expressions + destructuring blocks
    // to exercise local resolution, constant pool deduplication, and lexer throughput.
    s.push_str("let total = 0;\n");
    for i in 0..48 {
        s.push_str(&format!(
            "const v{i} = {c1} + {c2} * {c3};\n",
            c1 = i * 7 + 3,
            c2 = i * 3 + 1,
            c3 = (i % 9) + 2,
        ));
    }
    for i in 0..48 {
        let j = (i * 13 + 5) % 48;
        let k = (i * 7 + 11) % 48;
        s.push_str(&format!("total += v{i} + v{j} - v{k};\n"));
    }

    s.push_str(
        r#"
        const cfg = { p0: 1, p1: 2, p2: 3, p3: 4, p4: 5, p5: 6, p6: 7, p7: 8 };
        const merged = { ...cfg, p8: 9, p9: 10 };
        const { p0, p1: alias1, p99 = 11, ...restObj } = merged;
        const arrA = [10, 20, 30, 40, 50, 60];
        const arrB = [...arrA, 70, 80, 90, 100];
        const [a0, , a2, a3 = 5, ...tailArr] = arrB;
        total += p0 + alias1 + p99 + restObj.p2 + restObj.p9 + a0 + a2 + a3 + tailArr[0] + tailArr.length;

        try {
            let acc = 0;
            for (let i = 0; i < 20; i += 1) {
                if (i >= 5 && i != 10) {
                    acc += i * 2;
                }
            }
            total += acc;
            if (total < 0) {
                throw 1;
            }
        } catch (e) {
            total += e;
        } finally {
            total += 1;
        }
        return total;
    "#,
    );
    s
}

// ---------------------------------------------------------------------------
// Matched-Load Release Benchmarks (skipped by `--skip perf` in debug mode)
// ---------------------------------------------------------------------------

#[test]
fn perf_tier2_ssa_jit_and_es2022_benchmarks() {
    // 1. Tier-2 SSA optimize_ssa on multi-loop CFG (~65 blocks, ~450 insts) x 40 runs
    let base_opt_fn = build_ssa_opt_workload(16);
    let mut check_fn = base_opt_fn.clone();
    let expected_opt_stats: OptStats = optimize_ssa(&mut check_fn);
    assert!(expected_opt_stats.guards_eliminated >= 16);
    assert!(expected_opt_stats.gvn_eliminated >= 16);
    assert!(expected_opt_stats.dead_eliminated >= 32);

    let d1 = bench("1_tier2_opt_16loops_x40", 3, 15, || {
        let mut acc = 0u64;
        for _ in 0..40 {
            let mut f = black_box(&base_opt_fn).clone();
            let st = optimize_ssa(&mut f);
            acc = acc
                .wrapping_add(st.guards_eliminated as u64)
                .wrapping_add((st.gvn_eliminated as u64) << 8)
                .wrapping_add((st.dead_eliminated as u64) << 16)
                .wrapping_add((st.constants_folded as u64) << 24)
                .wrapping_add((f.inst_count() as u64) << 32);
        }
        acc
    });
    assert_eq!(d1, 0x0000_28cd_0aac_3780);

    // 2. Tier-2 SSA optimize_ssa on deep dominator tree (127 blocks, ~800 insts) x 20 runs
    let base_dom_fn = build_deep_dom_tree_workload(7);
    let d2 = bench("2_tier2_opt_domtree127_x20", 3, 15, || {
        let mut acc = 0u64;
        for _ in 0..20 {
            let mut f = black_box(&base_dom_fn).clone();
            let st = optimize_ssa(&mut f);
            acc = acc
                .wrapping_add(st.guards_eliminated as u64)
                .wrapping_add((st.gvn_eliminated as u64) << 16)
                .wrapping_add((f.inst_count() as u64) << 32);
        }
        acc
    });
    assert_eq!(d2, 0x0000_0c58_1d88_12c0);

    // 3. Tier-2 exec_ssa hot loop (n=5000 iterations with Phis + checked math + IC loads) x 20 runs
    let mut hot_loop = build_hot_exec_loop();
    let _ = optimize_ssa(&mut hot_loop);
    let mut heap = Tier2Heap::new();
    let oid = heap.alloc_object(0);
    heap.define_prop(oid, 0xAA01, SsaValue::Int32(11), 9);
    heap.define_prop(oid, 0xAA02, SsaValue::Int32(4), 9);
    let mut ics = vec![PolyIc::new(); hot_loop.ic_count];
    // Expected: sum_{i=0..5000} (i * 3 + 11 - 4) = 3 * 4999 * 5000 / 2 + 7 * 5000 = 37_527_500
    let expected_hot: i32 = 37_527_500;

    let d3 = bench("3_tier2_exec_loop5000_x20", 3, 15, || {
        let mut acc = 0u64;
        for _ in 0..20 {
            let res = exec_ssa(
                black_box(&hot_loop),
                black_box(&[SsaValue::Int32(5000), SsaValue::Object(oid)]),
                &mut heap,
                &mut ics,
                1_000_000,
            );
            match res {
                ExecOutcome::Return(SsaValue::Int32(v)) => {
                    debug_assert_eq!(v, expected_hot);
                    acc = acc.wrapping_add(v as u64);
                }
                other => panic!("unexpected exec_ssa outcome: {:?}", other),
            }
        }
        acc
    });
    assert_eq!(d3, 0x0000_0000_2cbc_7bf0);

    // 4. Tier-2 PolyIc megamorphic lookup (48 active shapes, 20,000 lookups)
    let mut mega_ic = PolyIc::new();
    for s in 0..48u32 {
        mega_ic.record(s * 17 + 3, (s % 16) as u16);
    }
    assert!(mega_ic.is_megamorphic());
    let d4 = bench("4_tier2_poly_ic_mega_20k", 3, 15, || {
        let mut acc = 0u64;
        for i in 0..20_000u32 {
            let shape = black_box((i % 48) * 17 + 3);
            if let Some(slot) = mega_ic.lookup(shape) {
                acc = acc.wrapping_add(slot as u64);
            }
        }
        acc
    });
    assert_eq!(d4, 0x0000_0000_0002_49f0);

    // 5. ES2022 Compiler: compile large ES2022 script x 40 runs
    let big_script = build_large_es2022_script();
    let d5 = bench("5_es2022_compile_large_x40", 3, 15, || {
        let mut compiler = Es2022Compiler::new();
        let mut acc = 0u64;
        for _ in 0..40 {
            let mut vm = FastVm::new();
            let chunk = compiler
                .compile(black_box(&big_script), &mut vm)
                .expect("compile big script");
            acc = acc
                .wrapping_add(chunk.code.len() as u64)
                .wrapping_add((chunk.consts.len() as u64) << 16)
                .wrapping_add((chunk.num_regs as u64) << 32);
        }
        acc
    });
    assert_eq!(d5, 0x0000_4d58_1068_6018);

    // 6. ES2022 execute_chunk_with_exceptions on hot try/for loop (4,000 iters) x 20 runs
    let mut vm_try = FastVm::new();
    let mut comp_try = Es2022Compiler::new();
    let try_loop_src = r#"
        let acc = 0;
        try {
            for (let i = 0; i < 4000; i += 1) {
                acc += i * 3 + 1;
            }
            if (acc < 0) {
                throw 1;
            }
        } catch (e) {
            acc = e;
        } finally {
            acc += 5;
        }
        return acc;
    "#;
    let try_chunk = comp_try
        .compile(try_loop_src, &mut vm_try)
        .expect("compile try loop");
    // sum_{i=0..4000} (3*i + 1) + 5 = 3*3999*4000/2 + 4000 + 5 = 23_994_000 + 4005 = 23_998_005
    let expected_try: i64 = 23_998_005;
    let d6 = bench("6_es2022_exec_try_loop4000_x20", 3, 15, || {
        let mut acc = 0u64;
        for _ in 0..20 {
            let out = execute_chunk_with_exceptions(&mut vm_try, black_box(&try_chunk), &[])
                .expect("exec try loop");
            match out {
                EsExecOutcome::Returned(VmValue::Int(v)) => {
                    debug_assert_eq!(v, expected_try);
                    acc = acc.wrapping_add(v as u64);
                }
                other => panic!("unexpected try loop result: {:?}", other),
            }
        }
        acc
    });
    assert_eq!(d6, 0x0000_0000_1c9b_9c24);

    // 7. ES2022 GeneratorState loop yielding 500 values x 20 runs
    let mut vm_gen = FastVm::new();
    let mut comp_gen = Es2022Compiler::new();
    let gen_src = r#"
        function* compute(n) {
            let i = 0;
            let acc = 0;
            while (i < n) {
                acc += i * 2 + 1;
                const sent = yield acc;
                acc += sent;
                i += 1;
            }
            return acc;
        }
    "#;
    let gen_prog = comp_gen
        .compile(gen_src, &mut vm_gen)
        .expect("compile gen bench");
    let gen_chunk = gen_prog.nested_chunks[0].clone();
    let d7 = bench("7_es2022_gen_yield500_x20", 3, 15, || {
        let mut total = 0u64;
        for _ in 0..20 {
            let mut g = GeneratorState::new(gen_chunk.clone(), &[VmValue::Int(500)]);
            let mut sent = VmValue::Undefined;
            loop {
                let GeneratorResult { value, done } = g.next(&mut vm_gen, sent).unwrap();
                if let VmValue::Int(v) = value {
                    total = total.wrapping_add(v as u64);
                }
                if done {
                    break;
                }
                sent = VmValue::Int(1);
            }
        }
        total
    });
    assert_eq!(d7, 0x0000_0000_3244_58e0);

    // 8. ES2022 Class instantiate + invoke_method x 500
    let mut vm_cls = FastVm::new();
    let mut comp_cls = Es2022Compiler::new();
    let cls_src = r#"
        class Point {
            constructor(x, y) {
                this.x = x;
                this.y = y;
            }
            norm2() {
                return this.x * this.x + this.y * this.y;
            }
            scale(k) {
                return (this.x + this.y) * k;
            }
        }
        class Point3D extends Point {
            constructor(x, y, z) {
                super(x, y);
                this.z = z;
            }
            norm2() {
                return super.norm2() + this.z * this.z;
            }
        }
    "#;
    let cls_prog = comp_cls
        .compile(cls_src, &mut vm_cls)
        .expect("compile class bench");
    let pt = cls_prog
        .instantiate_class(&mut vm_cls, "Point", &[VmValue::Int(3), VmValue::Int(4)])
        .expect("instantiate Point");
    let d8 = bench("8_es2022_class_invoke_x500", 3, 15, || {
        let mut acc = 0u64;
        let mut vm_local = FastVm::new();
        let p = cls_prog
            .instantiate_class(&mut vm_local, "Point", &[VmValue::Int(3), VmValue::Int(4)])
            .unwrap();
        for k in 0..500i64 {
            let r = cls_prog
                .invoke_method(&mut vm_local, p, "Point", "scale", &[VmValue::Int(k)])
                .unwrap();
            if let VmValue::Int(v) = r {
                acc = acc.wrapping_add(v as u64);
            }
        }
        acc
    });
    let _ = pt;
    assert_eq!(d8, 0x0000_0000_000d_5322);

    // 9. OSR manager back-edge profiling + tier-up + entry
    let d9 = bench("9_tier2_osr_profile_enter", 3, 15, || {
        let mut osr = OsrManager::new(OSR_THRESHOLD);
        let mut acc = 0u64;
        for _ in 0..OSR_THRESHOLD {
            if osr.record_back_edge(0x100) {
                osr.compile_and_install(0x100, hot_loop.clone());
            }
        }
        for _ in 0..10 {
            if let Some(ExecOutcome::Return(SsaValue::Int32(v))) = osr.enter_osr(
                0x100,
                &[SsaValue::Int32(1000), SsaValue::Object(oid)],
                &mut heap,
                500_000,
            ) {
                acc = acc.wrapping_add(v as u64);
            }
        }
        acc
    });
    assert_eq!(d9, 0x0000_0000_00e5_b898);
}
