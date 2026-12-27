// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ray queries, SPIR-V to SPIR-V: the `OpRayQuery*` instructions become calls to the
//! functions of `shaders/lib/rays.comp`, a query a variable of its `Query` struct, and an
//! acceleration structure the 64-bit address of a tree that `sex-satin` built.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::inline::names_id;
use crate::spirv::{deco, op, string_words, words_from_bytes, Error, Module};

const TYPE_FORWARD_POINTER: u16 = 39;
const TYPE_RAY_QUERY: u16 = 4472;
const TYPE_ACCELERATION_STRUCTURE: u16 = 5341;
const CONVERT_U_TO_ACCELERATION_STRUCTURE: u16 = 4447;

/// The instructions and the functions they become. Those without a result come first.
const CALLS: [(u16, &str); 25] = [
    (4473, "rqInit"),
    (4474, "rqTerminate"),
    (4475, "rqGenerate"),
    (4476, "rqConfirm"),
    (4477, "rqProceed"),
    (4479, "rqKind"),
    (6016, "rqTmin"),
    (6017, "rqFlags"),
    (6018, "rqT"),
    (6019, "rqCustom"),
    (6020, "rqInstance"),
    (6021, "rqSbt"),
    (6022, "rqGeometry"),
    (6023, "rqPrimitive"),
    (6024, "rqBary"),
    (6025, "rqFront"),
    (6026, "rqBoxOpaque"),
    (6027, "rqObjectDir"),
    (6028, "rqObjectOrigin"),
    (6029, "rqDir"),
    (6030, "rqOrigin"),
    (6031, "rqToWorld"),
    (6032, "rqToObject"),
    // Not functions of ours: refused by name.
    (4478, ""),
    (5340, ""),
];
const LAST_WITHOUT_RESULT: u16 = 4476;

/// Ampere's ray tracing cores, as instructions of ours (not SPIR-V's) with a result type
/// and id: store four words in a slot, trace (from the root where the operand holds), load
/// a slot of the last trace.
pub const TRACE_STORE: u16 = 0xffe0;
pub const TRACE_GO: u16 = 0xffe1;
pub const TRACE_LOAD: u16 = 0xffe2;
/// The functions that stand for them in GLSL; their bodies are never used.
const CORE_CALLS: [(&str, u16); 3] = [("rtStore", TRACE_STORE), ("rtTrace", TRACE_GO), ("rtLoad", TRACE_LOAD)];

fn core_calls(m: &Module) -> BTreeMap<u32, u16> {
    let named = |i: &[u32]| {
        let name: Vec<u8> = i[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
        CORE_CALLS.iter().find(|c| name.strip_prefix(c.0.as_bytes()).is_some_and(|r| r.first() == Some(&b'('))).map(|c| (i[0], c.1))
    };
    m.insts().filter(|i| i.op == op::NAME).filter_map(|i| named(i.args)).collect()
}

/// `words` with its calls of [`CORE_CALLS`] as those instructions, or `None` without any.
pub fn cores(words: &[u32]) -> Result<Option<Vec<u32>>, Error> {
    let m = Module::parse(words)?;
    let calls = core_calls(&m);
    if calls.is_empty() {
        return Ok(None);
    }
    let mut out = words[..5].to_vec();
    for i in m.insts() {
        let (o, a) = core_call(&calls, i.op, i.args.to_vec());
        out.push((a.len() as u32 + 1) << 16 | u32::from(o));
        out.extend(a);
    }
    Ok(Some(out))
}

fn core_call(calls: &BTreeMap<u32, u16>, o: u16, mut a: Vec<u32>) -> (u16, Vec<u32>) {
    match a.get(2).filter(|_| o == op::FUNCTION_CALL).and_then(|f| calls.get(f)) {
        Some(&core) => {
            a.remove(2);
            (core, a)
        }
        None => (o, a),
    }
}

/// Whether operand `k` of an instruction outside of functions names an id.
fn names_global(o: u16, a: &[u32], k: usize) -> bool {
    match o {
        op::TYPE_INT | op::TYPE_FLOAT | op::DECORATE | op::MEMBER_DECORATE | op::EXT_INST_IMPORT | TYPE_FORWARD_POINTER => k == 0,
        op::TYPE_VECTOR | op::TYPE_MATRIX | op::CONSTANT => k < 2,
        op::TYPE_POINTER => k != 1,
        op::FUNCTION => k != 2,
        _ => names_id(o, a, k),
    }
}

struct Library {
    bound: u32,
    insts: Vec<(u16, Vec<u32>)>,
    /// Instruction -> function id.
    functions: BTreeMap<u16, u32>,
    glsl: u32,
    query: u32,
    main: u32,
}

/// The library's module, its ids moved up by `base`.
fn library(base: u32, on_cores: bool) -> Result<Library, Error> {
    let bad = Error::Shape("the ray query library");
    let words = if on_cores {
        cores(&words_from_bytes(include_bytes!("../shaders/lib/rays_cores.spv")).ok_or(bad)?)?.ok_or(bad)?
    } else {
        words_from_bytes(include_bytes!("../shaders/lib/rays.spv")).ok_or(bad)?
    };
    let m = Module::parse(&words)?;
    let mut l = Library { bound: m.bound, insts: Vec::new(), functions: BTreeMap::new(), glsl: 0, query: 0, main: 0 };
    let mut pointers = BTreeMap::new();
    for i in m.insts() {
        let first = i.args.first().map_or(0, |&id| id + base);
        match i.op {
            op::CAPABILITY | op::MEMORY_MODEL | op::EXECUTION_MODE | op::SOURCE | op::SOURCE_EXTENSION | op::MEMBER_NAME => continue,
            // OpExtension
            10 => continue,
            op::ENTRY_POINT => {
                l.main = i.args[1] + base;
                continue;
            }
            op::NAME => {
                let is = |n: &str| {
                    let name: Vec<u8> = i.args[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
                    name.strip_prefix(n.as_bytes()).is_some_and(|r| r.first() == Some(&b'('))
                };
                if let Some(&(o, _)) = CALLS.iter().find(|c| !c.1.is_empty() && is(c.1)) {
                    l.functions.insert(o, first);
                }
                continue;
            }
            op::EXT_INST_IMPORT => l.glsl = first,
            op::TYPE_POINTER => {
                pointers.insert(first, i.args[2] + base);
            }
            _ => {}
        }
        let mut a = i.args.to_vec();
        for k in 0..a.len() {
            if names_global(i.op, i.args, k) {
                a[k] += base;
            }
        }
        // `rqTerminate` takes a query and nothing else.
        if i.op == op::FUNCTION && l.functions.get(&4474) == Some(&a[1]) {
            l.query = u32::MAX;
        } else if i.op == op::FUNCTION_PARAMETER && l.query == u32::MAX {
            l.query = pointers.get(&a[0]).copied().ok_or(bad)?;
        }
        l.insts.push((i.op, a));
    }
    if l.functions.len() != CALLS.iter().filter(|c| !c.1.is_empty()).count() || l.query == 0 {
        return Err(bad);
    }
    Ok(l)
}

/// `words` without its ray queries, or `None` if it has none. `on_cores`: the ray tracing
/// cores walk the tree, otherwise the shader itself.
pub fn link(words: &[u32], on_cores: bool) -> Result<Option<Vec<u32>>, Error> {
    let m = Module::parse(words)?;
    if !m.insts().any(|i| matches!(i.op, TYPE_RAY_QUERY | TYPE_ACCELERATION_STRUCTURE)) {
        return Ok(None);
    }
    let mut lib = library(m.bound, on_cores)?;
    let mut out = words[..5].to_vec();
    out[3] = m.bound + lib.bound;
    let put = |out: &mut Vec<u32>, o: u16, a: &[u32]| {
        out.push((a.len() as u32 + 1) << 16 | o as u32);
        out.extend_from_slice(a);
    };
    let glsl = string_words("GLSL.std.450");
    let import = m.insts().find(|i| i.op == op::EXT_INST_IMPORT && i.args[1..] == glsl[..]).map(|i| i.args[0]);
    if let Some(import) = import {
        for (o, a) in lib.insts.iter_mut() {
            if *o == op::EXT_INST && a[2] == lib.glsl {
                a[2] = import;
            }
        }
        lib.insts.retain(|i| i.0 != op::EXT_INST_IMPORT);
    }
    let split = lib.insts.iter().position(|i| i.0 == op::FUNCTION).ok_or(Error::Truncated)?;
    let mut query_types = Vec::new();
    let mut globals = true;
    for i in m.insts() {
        let a = i.args.to_vec();
        if i.op == op::FUNCTION && globals {
            globals = false;
            for (o, a) in &lib.insts[..split] {
                // Its one buffer is only for `main`.
                let of_main = *o == op::VARIABLE || *o == op::DECORATE && matches!(a[1], deco::BINDING | deco::DESCRIPTOR_SET);
                if !of_main {
                    put(&mut out, *o, a);
                }
            }
        }
        match i.op {
            TYPE_RAY_QUERY => query_types.push(a[0]),
            TYPE_ACCELERATION_STRUCTURE => put(&mut out, op::TYPE_INT, &[a[0], 64, 0]),
            // A 64-bit integer or a two-word vector: the same registers either way.
            CONVERT_U_TO_ACCELERATION_STRUCTURE => put(&mut out, op::BITCAST, &a),
            op::TYPE_POINTER if query_types.contains(&a[2]) => put(&mut out, op::TYPE_POINTER, &[a[0], a[1], lib.query]),
            op::TYPE_ARRAY | op::TYPE_STRUCT if a[1..].iter().any(|t| query_types.contains(t)) => {
                return Err(Error::Shape("an array or struct of ray queries"));
            }
            o => match CALLS.iter().find(|c| c.0 == o) {
                Some((_, "")) => return Err(Error::Shape("this ray tracing instruction")),
                Some(_) => {
                    let (ty, id, rest) = if o <= LAST_WITHOUT_RESULT {
                        // Its result, nothing, is never named: one id serves all.
                        (void(&lib.insts), 0, &a[..])
                    } else {
                        (a[0], a[1], &a[2..])
                    };
                    let mut call = vec![ty, id, lib.functions[&o]];
                    call.extend_from_slice(rest);
                    put(&mut out, op::FUNCTION_CALL, &call);
                }
                None => put(&mut out, o, &a),
            },
        }
    }
    let mut skip = false;
    for (o, a) in &lib.insts[split..] {
        skip |= *o == op::FUNCTION && a[1] == lib.main;
        if !skip {
            put(&mut out, *o, a);
        }
        skip &= *o != op::FUNCTION_END;
    }
    Ok(Some(out))
}

fn void(insts: &[(u16, Vec<u32>)]) -> u32 {
    insts.iter().find(|i| i.0 == op::TYPE_VOID).map_or(0, |i| i.1[0])
}
