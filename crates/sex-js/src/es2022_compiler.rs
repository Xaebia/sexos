// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` + `alloc` ES2022 Source-to-Bytecode Compiler targeting [`FastVm`].
//!
//! Compiles ES2022 JavaScript source into [`CompiledChunk`]s carrying [`FastOp`]
//! register bytecode executable directly on [`FastVm`], together with:
//! - Lexical block scoping & multi-level closure upvalue capture resolution ([`UpvalueDesc`])
//! - `class` / `extends` / `super` prototype chain descriptors ([`ClassDescriptor`])
//! - Array & object destructuring (`const {a, b} = obj; const [x, ...rest] = arr`),
//!   default initializers, and spread/rest operations
//! - `try` / `catch` / `finally` exception handler tables ([`ExceptionHandler`]) and
//!   unwinding execution
//! - Resumable `function*` generators ([`GeneratorState`] / [`GeneratorStatus`]) with
//!   `SuspendedStart`, `SuspendedYield`, and `Completed` states supporting
//!   `next(val)`, `return_val(val)` / `r#return(val)`, and `throw(err)`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::fast_vm::{ConstIdx, FastFunction, FastOp, FastVm, FuncId, IcSlot, Reg, VmError, VmValue};
use crate::string_intern::fnv1a_64;

// ---------------------------------------------------------------------------
// Public Compiler & Runtime Data Structures
// ---------------------------------------------------------------------------

/// Compilation error produced by [`Es2022Compiler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    UnexpectedToken { line: usize, message: String },
    InvalidSyntax { line: usize, message: String },
    UndefinedVariable(String),
    TooManyRegisters,
    TooManyConstants,
}

/// Describes a lexically captured variable in a nested function closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpvalueDesc {
    /// `true` if captured directly from the immediately enclosing function's local register;
    /// `false` if chained from the immediately enclosing function's upvalue table.
    pub is_local: bool,
    /// Local register index (when `is_local`) or enclosing upvalue slot (when `!is_local`).
    pub index: u16,
    /// Identifier name of the captured variable.
    pub name: String,
}

/// Bytecode range entry for a `try / catch / finally` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionHandler {
    /// Inclusive start bytecode PC of the protected `try` region.
    pub try_start: u32,
    /// Exclusive end bytecode PC of the protected `try` region.
    pub try_end: u32,
    /// Entry PC of the `catch` handler, if present.
    pub catch_pc: Option<u32>,
    /// Register bound to the caught exception parameter (`catch (e)`), if any.
    pub catch_reg: Option<Reg>,
    /// Entry PC of the `finally` block, if present.
    pub finally_pc: Option<u32>,
    /// PC immediately after the entire `try/catch/finally` statement.
    pub end_pc: u32,
}

/// Records a `throw` bytecode site so the exception unwinder can dispatch to [`ExceptionHandler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThrowSite {
    pub pc: u32,
    pub value_reg: Reg,
}

/// Records a `yield` suspension site inside a generator [`CompiledChunk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YieldSite {
    pub pc: u32,
    pub yield_reg: Reg,
    pub resume_dst: Reg,
    pub resume_pc: u32,
}

/// Prototype chain descriptor for an ES2022 `class` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassDescriptor {
    pub name: String,
    pub super_class: Option<String>,
    /// Index into [`CompiledChunk::nested_chunks`] for `constructor`, if declared.
    pub constructor_chunk: Option<usize>,
    /// Instance methods on `Class.prototype`: method name -> nested chunk index.
    pub methods: BTreeMap<String, usize>,
    /// Static methods on `Class`: method name -> nested chunk index.
    pub static_methods: BTreeMap<String, usize>,
    /// Instance field names declared inside the class body.
    pub fields: Vec<String>,
}

/// Compiled ES2022 bytecode chunk targeting [`FastVm`].
#[derive(Clone, Debug)]
pub struct CompiledChunk {
    pub name: String,
    pub num_regs: u16,
    /// Number of declared user parameters (for class methods, includes `this` at reg 0).
    pub param_count: u8,
    /// Optional rest parameter `(name, register)`.
    pub rest_param: Option<(String, Reg)>,
    pub is_generator: bool,
    pub code: Vec<FastOp>,
    pub consts: Vec<VmValue>,
    pub ic_count: usize,
    pub upvalues: Vec<UpvalueDesc>,
    pub exception_handlers: Vec<ExceptionHandler>,
    pub throw_sites: Vec<ThrowSite>,
    pub yield_sites: Vec<YieldSite>,
    pub classes: Vec<ClassDescriptor>,
    pub nested_chunks: Vec<CompiledChunk>,
}

impl CompiledChunk {
    /// Converts this chunk into a [`FastFunction`] executable on [`FastVm`].
    ///
    /// Upvalue registers sit immediately after `param_count`, so closures can be
    /// called directly by passing `[args..., upvalues...]`.
    pub fn to_fast_function(&self) -> FastFunction {
        let total_params = (self.param_count as usize + self.upvalues.len()).min(u8::MAX as usize) as u8;
        FastFunction::new(
            self.name.clone(),
            self.num_regs.max(total_params as u16).max(1),
            total_params,
            self.code.clone(),
            self.consts.clone(),
            self.ic_count,
        )
    }

    /// Registers this chunk and all nested chunks on `vm`, returning this chunk's [`FuncId`].
    pub fn register_on_vm(&self, vm: &mut FastVm) -> FuncId {
        let mut child_ids = Vec::with_capacity(self.nested_chunks.len());
        for child in &self.nested_chunks {
            child_ids.push(child.register_on_vm(vm));
        }
        let mut func = self.to_fast_function();
        // Patch nested function placeholders (negative-encoded? No: Func(idx) relative to nested_chunks).
        for c in &mut func.consts {
            if let VmValue::Func(local_idx) = *c {
                if let Some(&real_id) = child_ids.get(local_idx as usize) {
                    *c = VmValue::Func(real_id);
                }
            }
        }
        vm.add_function(func)
    }

    /// Finds the innermost [`ExceptionHandler`] covering `pc`.
    pub fn find_handler(&self, pc: u32) -> Option<&ExceptionHandler> {
        self.exception_handlers
            .iter()
            .filter(|h| pc >= h.try_start && pc < h.try_end)
            .min_by_key(|h| h.try_end - h.try_start)
    }

    /// Looks up a [`ClassDescriptor`] by name.
    pub fn find_class(&self, name: &str) -> Option<&ClassDescriptor> {
        self.classes.iter().find(|c| c.name == name)
    }

    /// Walks the `class` / `extends` prototype chain to resolve an instance method.
    pub fn resolve_class_method(
        &self,
        class_name: &str,
        method_name: &str,
    ) -> Option<(&ClassDescriptor, usize)> {
        let mut cur = Some(class_name);
        let mut depth = 0usize;
        while let Some(name) = cur {
            if depth > 64 {
                break;
            }
            depth += 1;
            let desc = self.find_class(name)?;
            if let Some(&chunk_idx) = desc.methods.get(method_name) {
                return Some((desc, chunk_idx));
            }
            cur = desc.super_class.as_deref();
        }
        None
    }

    /// Walks the `extends` prototype chain starting at `class_name`'s superclass (`super.method`).
    pub fn resolve_super_method(
        &self,
        class_name: &str,
        method_name: &str,
    ) -> Option<(&ClassDescriptor, usize)> {
        let desc = self.find_class(class_name)?;
        let super_name = desc.super_class.as_deref()?;
        self.resolve_class_method(super_name, method_name)
    }

    /// Walks the `extends` prototype chain to resolve a static method.
    pub fn resolve_static_method(
        &self,
        class_name: &str,
        method_name: &str,
    ) -> Option<(&ClassDescriptor, usize)> {
        let mut cur = Some(class_name);
        let mut depth = 0usize;
        while let Some(name) = cur {
            if depth > 64 {
                break;
            }
            depth += 1;
            let desc = self.find_class(name)?;
            if let Some(&chunk_idx) = desc.static_methods.get(method_name) {
                return Some((desc, chunk_idx));
            }
            cur = desc.super_class.as_deref();
        }
        None
    }

    /// Returns `true` if `child` is `ancestor` or inherits from `ancestor`.
    pub fn is_subclass_of(&self, child: &str, ancestor: &str) -> bool {
        let mut cur = Some(child);
        let mut depth = 0usize;
        while let Some(name) = cur {
            if name == ancestor {
                return true;
            }
            if depth > 64 {
                break;
            }
            depth += 1;
            cur = self
                .find_class(name)
                .and_then(|d| d.super_class.as_deref());
        }
        false
    }

    /// Instantiates `class_name` on `vm`, running its constructor (or inherited constructor)
    /// and returning the new object [`VmValue::Obj`].
    pub fn instantiate_class(
        &self,
        vm: &mut FastVm,
        class_name: &str,
        args: &[VmValue],
    ) -> Result<VmValue, VmError> {
        let obj = vm.alloc_object();
        let class_key = vm.intern_key("__class");
        let class_str = vm.intern_str(class_name);
        vm.set_property(obj, class_key, VmValue::Str(class_str))?;

        // Find constructor along the prototype chain.
        let mut cur = Some(class_name);
        let mut ctor_idx = None;
        while let Some(name) = cur {
            if let Some(desc) = self.find_class(name) {
                if desc.constructor_chunk.is_some() {
                    ctor_idx = desc.constructor_chunk;
                    break;
                }
                cur = desc.super_class.as_deref();
            } else {
                break;
            }
        }

        if let Some(idx) = ctor_idx {
            let ctor_chunk = &self.nested_chunks[idx];
            let fid = self.register_chunk_with_siblings(vm, ctor_chunk);
            if args.len() < 8 {
                let mut stack_args = [VmValue::Undefined; 8];
                stack_args[0] = VmValue::Obj(obj);
                stack_args[1..1 + args.len()].copy_from_slice(args);
                let _ = vm.call(fid, &stack_args[..1 + args.len()])?;
            } else {
                let mut full_args = Vec::with_capacity(1 + args.len());
                full_args.push(VmValue::Obj(obj));
                full_args.extend_from_slice(args);
                let _ = vm.call(fid, &full_args)?;
            }
        }
        Ok(VmValue::Obj(obj))
    }

    /// Invokes an instance method on `obj` using prototype chain resolution for `class_name`.
    pub fn invoke_method(
        &self,
        vm: &mut FastVm,
        obj: VmValue,
        class_name: &str,
        method_name: &str,
        args: &[VmValue],
    ) -> Result<VmValue, VmError> {
        let Some((_, chunk_idx)) = self.resolve_class_method(class_name, method_name) else {
            return Err(VmError::TypeError("Method not found on prototype chain"));
        };
        let method_chunk = &self.nested_chunks[chunk_idx];
        let fid = self.register_chunk_with_siblings(vm, method_chunk);
        if args.len() < 8 {
            let mut stack_args = [VmValue::Undefined; 8];
            stack_args[0] = obj;
            stack_args[1..1 + args.len()].copy_from_slice(args);
            vm.call(fid, &stack_args[..1 + args.len()])
        } else {
            let mut full_args = Vec::with_capacity(1 + args.len());
            full_args.push(obj);
            full_args.extend_from_slice(args);
            vm.call(fid, &full_args)
        }
    }

    /// Invokes a static method on `class_name` using prototype chain resolution.
    pub fn invoke_static_method(
        &self,
        vm: &mut FastVm,
        class_name: &str,
        method_name: &str,
        args: &[VmValue],
    ) -> Result<VmValue, VmError> {
        let Some((_, chunk_idx)) = self.resolve_static_method(class_name, method_name) else {
            return Err(VmError::TypeError("Static method not found on class"));
        };
        let method_chunk = &self.nested_chunks[chunk_idx];
        let fid = self.register_chunk_with_siblings(vm, method_chunk);
        vm.call(fid, args)
    }

    fn register_chunk_with_siblings(&self, vm: &mut FastVm, target: &CompiledChunk) -> FuncId {
        let has_func_const = target.consts.iter().any(|c| matches!(c, VmValue::Func(_)));
        if !has_func_const {
            return vm.add_function(target.to_fast_function());
        }
        // Register all sibling chunks so `super(...)` / `super.method(...)` references resolve.
        let mut sibling_ids = Vec::with_capacity(self.nested_chunks.len());
        for sibling in &self.nested_chunks {
            sibling_ids.push(sibling.register_on_vm(vm));
        }
        let mut func = target.to_fast_function();
        for c in &mut func.consts {
            if let VmValue::Func(local_idx) = *c {
                if let Some(&real_id) = sibling_ids.get(local_idx as usize) {
                    *c = VmValue::Func(real_id);
                }
            }
        }
        vm.add_function(func)
    }

    /// Executes a closure chunk on `vm`, binding `args` to parameters and `captured` to upvalues.
    pub fn call_closure(
        &self,
        vm: &mut FastVm,
        args: &[VmValue],
        captured: &[VmValue],
    ) -> Result<VmValue, VmError> {
        let fid = self.register_on_vm(vm);
        let total = self.param_count as usize + self.upvalues.len();
        let copy_args = args.len().min(self.param_count as usize);
        let copy_up = captured.len().min(self.upvalues.len());
        if total <= 8 {
            let mut stack_args = [VmValue::Undefined; 8];
            stack_args[..copy_args].copy_from_slice(&args[..copy_args]);
            stack_args[self.param_count as usize..self.param_count as usize + copy_up]
                .copy_from_slice(&captured[..copy_up]);
            vm.call(fid, &stack_args[..total])
        } else {
            let mut full_args = vec![VmValue::Undefined; total];
            full_args[..copy_args].copy_from_slice(&args[..copy_args]);
            full_args[self.param_count as usize..self.param_count as usize + copy_up]
                .copy_from_slice(&captured[..copy_up]);
            vm.call(fid, &full_args)
        }
    }
}

// ---------------------------------------------------------------------------
// Exception Unwinding Execution on FastVm
// ---------------------------------------------------------------------------

/// Result of executing a [`CompiledChunk`] with `try/catch/finally` exception unwinding.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecOutcome {
    /// Normal return value.
    Returned(VmValue),
    /// Uncaught thrown exception value.
    UncaughtThrow(VmValue),
}

#[inline]
fn find_throw_site(sites: &[ThrowSite], pc: u32, sorted: bool) -> Option<&ThrowSite> {
    if sites.is_empty() {
        return None;
    }
    if sorted {
        sites
            .binary_search_by_key(&pc, |s| s.pc)
            .ok()
            .map(|i| &sites[i])
    } else {
        sites.iter().find(|s| s.pc == pc)
    }
}

#[inline]
fn find_yield_site(sites: &[YieldSite], pc: u32, sorted: bool) -> Option<&YieldSite> {
    if sites.is_empty() {
        return None;
    }
    if sorted {
        sites
            .binary_search_by_key(&pc, |y| y.pc)
            .ok()
            .map(|i| &sites[i])
    } else {
        sites.iter().find(|y| y.pc == pc)
    }
}

/// Executes `chunk` on `vm` with full `try / catch / finally` exception table unwinding.
pub fn execute_chunk_with_exceptions(
    vm: &mut FastVm,
    chunk: &CompiledChunk,
    args: &[VmValue],
) -> Result<ExecOutcome, VmError> {
    let reg_count = chunk.num_regs.max(1) as usize;
    if reg_count <= 64 {
        let mut inline_regs = [VmValue::Undefined; 64];
        execute_chunk_with_exceptions_regs(vm, chunk, args, &mut inline_regs[..reg_count])
    } else {
        let mut heap_regs = vec![VmValue::Undefined; reg_count];
        execute_chunk_with_exceptions_regs(vm, chunk, args, &mut heap_regs)
    }
}

fn execute_chunk_with_exceptions_regs(
    vm: &mut FastVm,
    chunk: &CompiledChunk,
    args: &[VmValue],
    regs: &mut [VmValue],
) -> Result<ExecOutcome, VmError> {
    let copy_n = args.len().min(chunk.param_count as usize).min(regs.len());
    regs[..copy_n].copy_from_slice(&args[..copy_n]);
    let mut pc: usize = 0;

    // Pending completion to resume after a `finally` block finishes.
    #[derive(Clone, Copy)]
    enum PendingAfterFinally {
        None,
        Return(VmValue),
        Rethrow(VmValue),
    }

    let code = chunk.code.as_slice();
    let consts = chunk.consts.as_slice();
    let throw_sites = chunk.throw_sites.as_slice();
    let all_throws_on_return = throw_sites
        .iter()
        .all(|s| matches!(code.get(s.pc as usize), Some(FastOp::Return { .. })));
    let throws_sorted = throw_sites.windows(2).all(|w| w[0].pc < w[1].pc);

    // Sentinel `u32::MAX` means no active pending `finally` block (single integer compare per op).
    let mut active_finally_end: u32 = u32::MAX;
    let mut pending = PendingAfterFinally::None;
    let mut fuel = vm.config().fuel_budget;

    loop {
        if fuel == 0 {
            return Err(VmError::FuelExhausted);
        }

        // Check if we just exited a `finally` block that had a pending abrupt completion.
        if (pc as u32) >= active_finally_end {
            let end_pc = active_finally_end;
            active_finally_end = u32::MAX;
            match pending {
                PendingAfterFinally::None => {}
                PendingAfterFinally::Return(v) => return Ok(ExecOutcome::Returned(v)),
                PendingAfterFinally::Rethrow(err_val) => {
                    pending = PendingAfterFinally::None;
                    // Unwind to any enclosing handler.
                    if let Some(handler) = chunk.find_handler(end_pc.saturating_sub(1)) {
                        if let Some(catch_pc) = handler.catch_pc {
                            if let Some(cr) = handler.catch_reg {
                                regs[cr as usize] = err_val;
                            }
                            pc = catch_pc as usize;
                            continue;
                        } else if let Some(fin_pc) = handler.finally_pc {
                            active_finally_end = handler.end_pc;
                            pending = PendingAfterFinally::Rethrow(err_val);
                            pc = fin_pc as usize;
                            continue;
                        }
                    }
                    return Ok(ExecOutcome::UncaughtThrow(err_val));
                }
            }
        }

        let Some(&op) = code.get(pc) else {
            return Ok(ExecOutcome::Returned(VmValue::Undefined));
        };

        if !all_throws_on_return {
            let cur_pc = pc as u32;
            if let Some(throw_site) = find_throw_site(throw_sites, cur_pc, throws_sorted) {
                let err_val = regs[throw_site.value_reg as usize];
                if let Some(handler) = chunk.find_handler(cur_pc) {
                    if let Some(catch_pc) = handler.catch_pc {
                        if let Some(cr) = handler.catch_reg {
                            regs[cr as usize] = err_val;
                        }
                        pc = catch_pc as usize;
                        continue;
                    } else if let Some(fin_pc) = handler.finally_pc {
                        active_finally_end = handler.end_pc;
                        pending = PendingAfterFinally::Rethrow(err_val);
                        pc = fin_pc as usize;
                        continue;
                    }
                }
                return Ok(ExecOutcome::UncaughtThrow(err_val));
            }
        }

        // Compiler always encodes `throw` at a `Return` site, so non-Return ops skip throw_sites completely!
        if let FastOp::Return { src } = op {
            let cur_pc = pc as u32;
            if all_throws_on_return {
                if let Some(throw_site) = find_throw_site(throw_sites, cur_pc, throws_sorted) {
                    let err_val = regs[throw_site.value_reg as usize];
                    if let Some(handler) = chunk.find_handler(cur_pc) {
                        if let Some(catch_pc) = handler.catch_pc {
                            if let Some(cr) = handler.catch_reg {
                                regs[cr as usize] = err_val;
                            }
                            pc = catch_pc as usize;
                            continue;
                        } else if let Some(fin_pc) = handler.finally_pc {
                            active_finally_end = handler.end_pc;
                            pending = PendingAfterFinally::Rethrow(err_val);
                            pc = fin_pc as usize;
                            continue;
                        }
                    }
                    return Ok(ExecOutcome::UncaughtThrow(err_val));
                }
            }

            let ret_val = regs[src as usize];
            if active_finally_end == u32::MAX && !chunk.exception_handlers.is_empty() {
                if let Some(handler) = chunk
                    .exception_handlers
                    .iter()
                    .filter(|h| {
                        h.finally_pc.is_some()
                            && cur_pc >= h.try_start
                            && cur_pc < h.finally_pc.unwrap()
                    })
                    .min_by_key(|h| h.end_pc - h.try_start)
                {
                    active_finally_end = handler.end_pc;
                    pending = PendingAfterFinally::Return(ret_val);
                    pc = handler.finally_pc.unwrap() as usize;
                    continue;
                }
            }
            return Ok(ExecOutcome::Returned(ret_val));
        }

        pc += 1;
        fuel -= 1;
        exec_single_op(vm, consts, op, regs, &mut pc)?;
    }
}

// ---------------------------------------------------------------------------
// Resumable GeneratorState (ES2022 §27.5)
// ---------------------------------------------------------------------------

/// Lifecycle phase of an ES2022 generator instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratorStatus {
    /// Created, not yet started (before first `.next()`).
    SuspendedStart,
    /// Paused at a `yield` expression awaiting `.next(val)` / `.return(val)` / `.throw(err)`.
    SuspendedYield,
    /// Finished via `return`, reaching end of body, or uncaught `throw`.
    Completed,
}

/// Iterator result `{ value, done }` returned by [`GeneratorState`] operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeneratorResult {
    pub value: VmValue,
    pub done: bool,
}

/// Resumable ES2022 generator execution frame supporting `next`, `return`, and `throw`.
#[derive(Clone, Debug)]
pub struct GeneratorState {
    chunk: CompiledChunk,
    status: GeneratorStatus,
    pc: usize,
    regs: Vec<VmValue>,
    pending_resume_dst: Option<Reg>,
    all_special_on_return: bool,
    yields_sorted: bool,
    throws_sorted: bool,
}

impl GeneratorState {
    /// Instantiates a generator from a compiled `function*` chunk in `SuspendedStart` state.
    pub fn new(chunk: CompiledChunk, args: &[VmValue]) -> Self {
        let mut regs = vec![VmValue::Undefined; chunk.num_regs.max(1) as usize];
        let copy_n = args.len().min(chunk.param_count as usize).min(regs.len());
        regs[..copy_n].copy_from_slice(&args[..copy_n]);
        let all_special_on_return = chunk
            .yield_sites
            .iter()
            .all(|y| matches!(chunk.code.get(y.pc as usize), Some(FastOp::Return { .. })))
            && chunk
                .throw_sites
                .iter()
                .all(|t| matches!(chunk.code.get(t.pc as usize), Some(FastOp::Return { .. })));
        let yields_sorted = chunk.yield_sites.windows(2).all(|w| w[0].pc < w[1].pc);
        let throws_sorted = chunk.throw_sites.windows(2).all(|w| w[0].pc < w[1].pc);
        Self {
            chunk,
            status: GeneratorStatus::SuspendedStart,
            pc: 0,
            regs,
            pending_resume_dst: None,
            all_special_on_return,
            yields_sorted,
            throws_sorted,
        }
    }

    /// Returns the current [`GeneratorStatus`] (`SuspendedStart`, `SuspendedYield`, or `Completed`).
    #[inline]
    pub const fn status(&self) -> GeneratorStatus {
        self.status
    }

    /// Resumes the generator with `sent_val` (ignored on the initial `SuspendedStart` call).
    pub fn next(
        &mut self,
        vm: &mut FastVm,
        sent_val: VmValue,
    ) -> Result<GeneratorResult, VmError> {
        match self.status {
            GeneratorStatus::Completed => {
                return Ok(GeneratorResult {
                    value: VmValue::Undefined,
                    done: true,
                });
            }
            GeneratorStatus::SuspendedStart => {}
            GeneratorStatus::SuspendedYield => {
                if let Some(dst) = self.pending_resume_dst.take() {
                    self.regs[dst as usize] = sent_val;
                }
            }
        }
        self.resume_loop(vm)
    }

    /// Completes the generator with `val` (`generator.return(val)`), running any active `finally`.
    pub fn return_val(
        &mut self,
        vm: &mut FastVm,
        val: VmValue,
    ) -> Result<GeneratorResult, VmError> {
        if self.status == GeneratorStatus::Completed {
            return Ok(GeneratorResult {
                value: val,
                done: true,
            });
        }
        // If suspended inside a `try` block with a `finally`, run the `finally` block.
        if self.status == GeneratorStatus::SuspendedYield {
            let cur_pc = self.pc.saturating_sub(1) as u32;
            if let Some(handler) = self.chunk.find_handler(cur_pc) {
                if let Some(fin_pc) = handler.finally_pc {
                    self.pc = fin_pc as usize;
                    let end_pc = handler.end_pc as usize;
                    let mut fuel = vm.config().fuel_budget;
                    let consts = self.chunk.consts.as_slice();
                    while self.pc < end_pc {
                        if fuel == 0 {
                            return Err(VmError::FuelExhausted);
                        }
                        let Some(&op) = self.chunk.code.get(self.pc) else {
                            break;
                        };
                        if let FastOp::Return { src } = op {
                            self.status = GeneratorStatus::Completed;
                            return Ok(GeneratorResult {
                                value: self.regs[src as usize],
                                done: true,
                            });
                        }
                        self.pc += 1;
                        fuel -= 1;
                        exec_single_op(vm, consts, op, &mut self.regs, &mut self.pc)?;
                    }
                }
            }
        }
        self.status = GeneratorStatus::Completed;
        self.pending_resume_dst = None;
        Ok(GeneratorResult {
            value: val,
            done: true,
        })
    }

    /// Rust raw-identifier alias for [`Self::return_val`] (`gen.r#return(vm, val)`).
    #[inline]
    pub fn r#return(
        &mut self,
        vm: &mut FastVm,
        val: VmValue,
    ) -> Result<GeneratorResult, VmError> {
        self.return_val(vm, val)
    }

    /// Injects an exception `err` at the current suspension point (`generator.throw(err)`).
    ///
    /// If suspended inside a `try/catch`, resumes execution in the `catch` handler;
    /// otherwise transitions to `Completed` and returns `Err(VmError::TypeError(...))`
    /// or `Ok(GeneratorResult)` if caught.
    pub fn throw(
        &mut self,
        vm: &mut FastVm,
        err: VmValue,
    ) -> Result<Result<GeneratorResult, VmValue>, VmError> {
        match self.status {
            GeneratorStatus::SuspendedStart | GeneratorStatus::Completed => {
                self.status = GeneratorStatus::Completed;
                return Ok(Err(err));
            }
            GeneratorStatus::SuspendedYield => {
                let yield_pc = self.pc.saturating_sub(1) as u32;
                if let Some(handler) = self.chunk.find_handler(yield_pc) {
                    if let Some(catch_pc) = handler.catch_pc {
                        if let Some(cr) = handler.catch_reg {
                            self.regs[cr as usize] = err;
                        }
                        self.pc = catch_pc as usize;
                        self.pending_resume_dst = None;
                        return self.resume_loop(vm).map(Ok);
                    }
                }
                self.status = GeneratorStatus::Completed;
                self.pending_resume_dst = None;
                Ok(Err(err))
            }
        }
    }

    fn resume_loop(&mut self, vm: &mut FastVm) -> Result<GeneratorResult, VmError> {
        let mut fuel = vm.config().fuel_budget;
        let all_special_on_return = self.all_special_on_return;
        let yields_sorted = self.yields_sorted;
        let throws_sorted = self.throws_sorted;
        loop {
            if fuel == 0 {
                return Err(VmError::FuelExhausted);
            }
            let Some(&op) = self.chunk.code.get(self.pc) else {
                self.status = GeneratorStatus::Completed;
                return Ok(GeneratorResult {
                    value: VmValue::Undefined,
                    done: true,
                });
            };

            if !all_special_on_return {
                let cur_pc = self.pc as u32;
                if let Some(ys) = find_yield_site(&self.chunk.yield_sites, cur_pc, yields_sorted) {
                    let yielded = self.regs[ys.yield_reg as usize];
                    self.pc = ys.resume_pc as usize;
                    self.pending_resume_dst = Some(ys.resume_dst);
                    self.status = GeneratorStatus::SuspendedYield;
                    return Ok(GeneratorResult {
                        value: yielded,
                        done: false,
                    });
                }
                if let Some(ts) = find_throw_site(&self.chunk.throw_sites, cur_pc, throws_sorted) {
                    let err_val = self.regs[ts.value_reg as usize];
                    if let Some(handler) = self.chunk.find_handler(cur_pc) {
                        if let Some(catch_pc) = handler.catch_pc {
                            if let Some(cr) = handler.catch_reg {
                                self.regs[cr as usize] = err_val;
                            }
                            self.pc = catch_pc as usize;
                            continue;
                        }
                    }
                    self.status = GeneratorStatus::Completed;
                    return Err(VmError::TypeError("Uncaught exception in generator"));
                }
            }

            if let FastOp::Return { src } = op {
                let cur_pc = self.pc as u32;
                if all_special_on_return {
                    if let Some(ys) =
                        find_yield_site(&self.chunk.yield_sites, cur_pc, yields_sorted)
                    {
                        let yielded = self.regs[ys.yield_reg as usize];
                        self.pc = ys.resume_pc as usize;
                        self.pending_resume_dst = Some(ys.resume_dst);
                        self.status = GeneratorStatus::SuspendedYield;
                        return Ok(GeneratorResult {
                            value: yielded,
                            done: false,
                        });
                    }
                    if let Some(ts) =
                        find_throw_site(&self.chunk.throw_sites, cur_pc, throws_sorted)
                    {
                        let err_val = self.regs[ts.value_reg as usize];
                        if let Some(handler) = self.chunk.find_handler(cur_pc) {
                            if let Some(catch_pc) = handler.catch_pc {
                                if let Some(cr) = handler.catch_reg {
                                    self.regs[cr as usize] = err_val;
                                }
                                self.pc = catch_pc as usize;
                                continue;
                            }
                        }
                        self.status = GeneratorStatus::Completed;
                        return Err(VmError::TypeError("Uncaught exception in generator"));
                    }
                }
                let ret_val = self.regs[src as usize];
                self.status = GeneratorStatus::Completed;
                return Ok(GeneratorResult {
                    value: ret_val,
                    done: true,
                });
            }

            self.pc += 1;
            fuel -= 1;
            exec_single_op(
                vm,
                self.chunk.consts.as_slice(),
                op,
                &mut self.regs,
                &mut self.pc,
            )?;
        }
    }
}

/// Executes a single non-terminating [`FastOp`] against `vm` and `regs`.
#[inline(always)]
fn exec_single_op(
    vm: &mut FastVm,
    consts: &[VmValue],
    op: FastOp,
    regs: &mut [VmValue],
    pc: &mut usize,
) -> Result<(), VmError> {
    match op {
        FastOp::LoadConst { dst, idx } => {
            let v = *consts.get(idx as usize).ok_or(VmError::InvalidConst(idx))?;
            regs[dst as usize] = v;
        }
        FastOp::Move { dst, src } => {
            regs[dst as usize] = regs[src as usize];
        }
        FastOp::Add { dst, lhs, rhs } => {
            let out = match (regs[lhs as usize], regs[rhs as usize]) {
                (VmValue::Int(a), VmValue::Int(b)) => VmValue::Int(a.wrapping_add(b)),
                (VmValue::Float(a), VmValue::Float(b)) => VmValue::Float(a + b),
                (VmValue::Int(a), VmValue::Float(b)) => VmValue::Float(a as f64 + b),
                (VmValue::Float(a), VmValue::Int(b)) => VmValue::Float(a + b as f64),
                (VmValue::Str(sa), VmValue::Str(sb)) => {
                    let s1 = vm.resolve_str(sa).unwrap_or("");
                    let s2 = vm.resolve_str(sb).unwrap_or("");
                    let mut combined = String::with_capacity(s1.len() + s2.len());
                    combined.push_str(s1);
                    combined.push_str(s2);
                    VmValue::Str(vm.intern_str(&combined))
                }
                _ => return Err(VmError::TypeError("Add expects numeric or string operands")),
            };
            regs[dst as usize] = out;
        }
        FastOp::Sub { dst, lhs, rhs } => {
            let out = match (regs[lhs as usize], regs[rhs as usize]) {
                (VmValue::Int(a), VmValue::Int(b)) => VmValue::Int(a.wrapping_sub(b)),
                (VmValue::Float(a), VmValue::Float(b)) => VmValue::Float(a - b),
                (VmValue::Int(a), VmValue::Float(b)) => VmValue::Float(a as f64 - b),
                (VmValue::Float(a), VmValue::Int(b)) => VmValue::Float(a - b as f64),
                _ => return Err(VmError::TypeError("Sub expects numeric operands")),
            };
            regs[dst as usize] = out;
        }
        FastOp::Mul { dst, lhs, rhs } => {
            let out = match (regs[lhs as usize], regs[rhs as usize]) {
                (VmValue::Int(a), VmValue::Int(b)) => VmValue::Int(a.wrapping_mul(b)),
                (VmValue::Float(a), VmValue::Float(b)) => VmValue::Float(a * b),
                (VmValue::Int(a), VmValue::Float(b)) => VmValue::Float(a as f64 * b),
                (VmValue::Float(a), VmValue::Int(b)) => VmValue::Float(a * b as f64),
                _ => return Err(VmError::TypeError("Mul expects numeric operands")),
            };
            regs[dst as usize] = out;
        }
        FastOp::LessThan { dst, lhs, rhs } => {
            let out = match (regs[lhs as usize], regs[rhs as usize]) {
                (VmValue::Int(a), VmValue::Int(b)) => VmValue::Bool(a < b),
                (VmValue::Float(a), VmValue::Float(b)) => VmValue::Bool(a < b),
                (VmValue::Int(a), VmValue::Float(b)) => VmValue::Bool((a as f64) < b),
                (VmValue::Float(a), VmValue::Int(b)) => VmValue::Bool(a < (b as f64)),
                _ => return Err(VmError::TypeError("LessThan expects numeric operands")),
            };
            regs[dst as usize] = out;
        }
        FastOp::Equal { dst, lhs, rhs } => {
            regs[dst as usize] = VmValue::Bool(regs[lhs as usize] == regs[rhs as usize]);
        }
        FastOp::NewObject { dst } => {
            let obj = vm.alloc_object();
            regs[dst as usize] = VmValue::Obj(obj);
        }
        FastOp::GetPropIc { dst, obj, key, .. } => {
            let VmValue::Obj(obj_ref) = regs[obj as usize] else {
                return Err(VmError::TypeError("GetPropIc expects an object"));
            };
            regs[dst as usize] = vm
                .get_property(obj_ref, key)
                .unwrap_or(VmValue::Undefined);
        }
        FastOp::SetPropIc { obj, key, val, .. } => {
            let VmValue::Obj(obj_ref) = regs[obj as usize] else {
                return Err(VmError::TypeError("SetPropIc expects an object"));
            };
            vm.set_property(obj_ref, key, regs[val as usize])?;
        }
        FastOp::Call {
            dst,
            func,
            arg_base,
            argc,
        } => {
            let VmValue::Func(fid) = regs[func as usize] else {
                return Err(VmError::TypeError("Call expects a function handle"));
            };
            let call_args: &[VmValue] = if argc == 0 {
                &[]
            } else {
                let base = arg_base as usize;
                let end = base + argc as usize;
                &regs[base..end]
            };
            let result = vm.call(fid, call_args)?;
            regs[dst as usize] = result;
        }
        FastOp::Jump { target } => {
            *pc = target as usize;
        }
        FastOp::JumpIfFalse { cond, target } => {
            if !regs[cond as usize].is_truthy() {
                *pc = target as usize;
            }
        }
        FastOp::NewPromise { dst } => {
            let pid = vm.promises_mut().create_pending();
            regs[dst as usize] = VmValue::Promise(pid);
        }
        FastOp::ResolvePromise { promise, val } => {
            let pv = regs[val as usize].to_promise_value(vm.interner());
            if let VmValue::Promise(pid) = regs[promise as usize] {
                vm.promises_mut().fulfill(pid, pv);
            }
        }
        FastOp::DrainMicrotasks => {
            vm.drain_microtasks();
        }
        FastOp::RegexMatch { dst, .. } => {
            regs[dst as usize] = VmValue::Null;
        }
        FastOp::Return { .. } => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum TokenKind {
    Ident(u32, u32),
    Int(i64),
    Float(f64),
    StrSlice(u32, u32),
    StrEscaped(u32),
    // Keywords
    Const,
    Let,
    Var,
    Function,
    Return,
    If,
    Else,
    While,
    For,
    Class,
    Extends,
    Super,
    Static,
    This,
    New,
    Try,
    Catch,
    Finally,
    Throw,
    Yield,
    True,
    False,
    Null,
    Undefined,
    // Punctuation & Operators
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semicolon,
    Colon,
    Dot,
    Ellipsis,
    Arrow,
    Assign,
    PlusAssign,
    MinusAssign,
    Plus,
    Minus,
    Star,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    EqEqEq,
    BangEq,
    BangEqEq,
    Bang,
    AndAnd,
    OrOr,
    Eof,
}

#[derive(Clone, Copy, Debug)]
struct Token {
    kind: TokenKind,
    line: usize,
}

#[inline]
fn fmt_usize_stack(mut n: usize, buf: &mut [u8; 24]) -> &str {
    if n == 0 {
        buf[23] = b'0';
        return core::str::from_utf8(&buf[23..24]).unwrap();
    }
    let mut idx = 24;
    while n > 0 {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    core::str::from_utf8(&buf[idx..24]).unwrap()
}

#[inline]
fn fmt_i64_stack(n: i64, buf: &mut [u8; 24]) -> &str {
    let neg = n < 0;
    let mut mag = n.unsigned_abs();
    if mag == 0 {
        buf[23] = b'0';
        return core::str::from_utf8(&buf[23..24]).unwrap();
    }
    let mut idx = 24;
    while mag > 0 {
        idx -= 1;
        buf[idx] = b'0' + (mag % 10) as u8;
        mag /= 10;
    }
    if neg {
        idx -= 1;
        buf[idx] = b'-';
    }
    core::str::from_utf8(&buf[idx..24]).unwrap()
}

fn tokenize(
    source: &str,
    tokens: &mut Vec<Token>,
    escaped_strings: &mut Vec<String>,
) -> Result<(), CompileError> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    tokens.clear();
    escaped_strings.clear();
    let est = len / 4 + 1;
    if tokens.capacity() < est {
        tokens.reserve(est - tokens.len());
    }

    while i < len {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                line += 1;
                i += 1;
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'/' => {
                i += 2;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
                i = (i + 2).min(len);
            }
            b'"' | b'\'' | b'`' => {
                let quote = b;
                i += 1;
                let content_start = i;
                let mut has_escape = false;
                while i < len && bytes[i] != quote {
                    if bytes[i] == b'\\' && i + 1 < len {
                        has_escape = true;
                        i += 2;
                    } else {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        i += 1;
                    }
                }
                if i >= len {
                    return Err(CompileError::InvalidSyntax {
                        line,
                        message: String::from("unterminated string literal"),
                    });
                }
                let content_end = i;
                i += 1;
                let kind = if !has_escape {
                    TokenKind::StrSlice(content_start as u32, content_end as u32)
                } else {
                    let mut s = String::with_capacity(content_end - content_start);
                    let mut j = content_start;
                    while j < content_end {
                        if bytes[j] == b'\\' && j + 1 < content_end {
                            j += 1;
                            match bytes[j] {
                                b'n' => s.push('\n'),
                                b't' => s.push('\t'),
                                b'r' => s.push('\r'),
                                other => s.push(other as char),
                            }
                        } else {
                            s.push(bytes[j] as char);
                        }
                        j += 1;
                    }
                    let idx = escaped_strings.len() as u32;
                    escaped_strings.push(s);
                    TokenKind::StrEscaped(idx)
                };
                tokens.push(Token { kind, line });
            }
            b'0'..=b'9' => {
                let start = i;
                let mut is_float = false;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                    is_float = true;
                    i += 1;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if is_float {
                    let slice = &source[start..i];
                    let f = slice.parse::<f64>().map_err(|_| CompileError::InvalidSyntax {
                        line,
                        message: format!("invalid float literal: {}", slice),
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::Float(f),
                        line,
                    });
                } else {
                    let mut acc: i64 = 0;
                    let mut overflow = false;
                    for &d in &bytes[start..i] {
                        if let Some(v) = acc
                            .checked_mul(10)
                            .and_then(|v| v.checked_add((d - b'0') as i64))
                        {
                            acc = v;
                        } else {
                            overflow = true;
                            break;
                        }
                    }
                    let n = if !overflow {
                        acc
                    } else {
                        let slice = &source[start..i];
                        slice.parse::<i64>().map_err(|_| CompileError::InvalidSyntax {
                            line,
                            message: format!("invalid integer literal: {}", slice),
                        })?
                    };
                    tokens.push(Token {
                        kind: TokenKind::Int(n),
                        line,
                    });
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'$' => {
                let start = i;
                i += 1;
                while i < len
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
                {
                    i += 1;
                }
                let word = &source[start..i];
                let kind = match word {
                    "const" => TokenKind::Const,
                    "let" => TokenKind::Let,
                    "var" => TokenKind::Var,
                    "function" => TokenKind::Function,
                    "return" => TokenKind::Return,
                    "if" => TokenKind::If,
                    "else" => TokenKind::Else,
                    "while" => TokenKind::While,
                    "for" => TokenKind::For,
                    "class" => TokenKind::Class,
                    "extends" => TokenKind::Extends,
                    "super" => TokenKind::Super,
                    "static" => TokenKind::Static,
                    "this" => TokenKind::This,
                    "new" => TokenKind::New,
                    "try" => TokenKind::Try,
                    "catch" => TokenKind::Catch,
                    "finally" => TokenKind::Finally,
                    "throw" => TokenKind::Throw,
                    "yield" => TokenKind::Yield,
                    "true" => TokenKind::True,
                    "false" => TokenKind::False,
                    "null" => TokenKind::Null,
                    "undefined" => TokenKind::Undefined,
                    _ => TokenKind::Ident(start as u32, i as u32),
                };
                tokens.push(Token { kind, line });
            }
            b'.' if i + 2 < len && bytes[i + 1] == b'.' && bytes[i + 2] == b'.' => {
                tokens.push(Token {
                    kind: TokenKind::Ellipsis,
                    line,
                });
                i += 3;
            }
            b'=' if i + 2 < len && bytes[i + 1] == b'=' && bytes[i + 2] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::EqEqEq,
                    line,
                });
                i += 3;
            }
            b'!' if i + 2 < len && bytes[i + 1] == b'=' && bytes[i + 2] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::BangEqEq,
                    line,
                });
                i += 3;
            }
            b'=' if i + 1 < len && bytes[i + 1] == b'>' => {
                tokens.push(Token {
                    kind: TokenKind::Arrow,
                    line,
                });
                i += 2;
            }
            b'=' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::EqEq,
                    line,
                });
                i += 2;
            }
            b'!' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::BangEq,
                    line,
                });
                i += 2;
            }
            b'<' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Le,
                    line,
                });
                i += 2;
            }
            b'>' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Ge,
                    line,
                });
                i += 2;
            }
            b'+' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::PlusAssign,
                    line,
                });
                i += 2;
            }
            b'-' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::MinusAssign,
                    line,
                });
                i += 2;
            }
            b'&' if i + 1 < len && bytes[i + 1] == b'&' => {
                tokens.push(Token {
                    kind: TokenKind::AndAnd,
                    line,
                });
                i += 2;
            }
            b'|' if i + 1 < len && bytes[i + 1] == b'|' => {
                tokens.push(Token {
                    kind: TokenKind::OrOr,
                    line,
                });
                i += 2;
            }
            b'(' => {
                tokens.push(Token { kind: TokenKind::LParen, line });
                i += 1;
            }
            b')' => {
                tokens.push(Token { kind: TokenKind::RParen, line });
                i += 1;
            }
            b'{' => {
                tokens.push(Token { kind: TokenKind::LBrace, line });
                i += 1;
            }
            b'}' => {
                tokens.push(Token { kind: TokenKind::RBrace, line });
                i += 1;
            }
            b'[' => {
                tokens.push(Token { kind: TokenKind::LBracket, line });
                i += 1;
            }
            b']' => {
                tokens.push(Token { kind: TokenKind::RBracket, line });
                i += 1;
            }
            b',' => {
                tokens.push(Token { kind: TokenKind::Comma, line });
                i += 1;
            }
            b';' => {
                tokens.push(Token { kind: TokenKind::Semicolon, line });
                i += 1;
            }
            b':' => {
                tokens.push(Token { kind: TokenKind::Colon, line });
                i += 1;
            }
            b'.' => {
                tokens.push(Token { kind: TokenKind::Dot, line });
                i += 1;
            }
            b'=' => {
                tokens.push(Token { kind: TokenKind::Assign, line });
                i += 1;
            }
            b'+' => {
                tokens.push(Token { kind: TokenKind::Plus, line });
                i += 1;
            }
            b'-' => {
                tokens.push(Token { kind: TokenKind::Minus, line });
                i += 1;
            }
            b'*' => {
                tokens.push(Token { kind: TokenKind::Star, line });
                i += 1;
            }
            b'<' => {
                tokens.push(Token { kind: TokenKind::Lt, line });
                i += 1;
            }
            b'>' => {
                tokens.push(Token { kind: TokenKind::Gt, line });
                i += 1;
            }
            b'!' => {
                tokens.push(Token { kind: TokenKind::Bang, line });
                i += 1;
            }
            other => {
                return Err(CompileError::UnexpectedToken {
                    line,
                    message: format!("unexpected character '{}'", other as char),
                });
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// Compiler Scope & Codegen State
// ---------------------------------------------------------------------------

const LOCAL_BUCKET_EMPTY: u32 = u32::MAX;
const CONST_SLOT_EMPTY: u16 = u16::MAX;

#[inline]
fn hash_vm_value(val: VmValue) -> Option<usize> {
    let (tag, payload): (u64, u64) = match val {
        VmValue::Undefined => (0, 0),
        VmValue::Null => (1, 0),
        VmValue::Bool(b) => (2, b as u64),
        VmValue::Int(n) => (3, n as u64),
        VmValue::Float(f) => {
            if f.is_nan() {
                return None;
            } else if f == 0.0 {
                (4, 0)
            } else {
                (4, f.to_bits())
            }
        }
        VmValue::Str(s) => (5, s.0 as u64),
        VmValue::Obj(r) => (6, ((r.index() as u64) << 32) | (r.epoch() as u64)),
        VmValue::Promise(p) => (7, p.0 as u64),
        VmValue::Func(f) => (8, f as u64),
        VmValue::Regex(rx) => (9, rx as u64),
    };
    let mut h = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ payload.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    Some((h ^ (h >> 31)) as usize)
}

#[derive(Clone, Debug)]
struct LocalBinding<'a> {
    name: &'a str,
    name_hash: u64,
    prev_in_bucket: u32,
    reg: Reg,
    depth: usize,
    /// Optional compile-time shape metadata for literal arrays/objects (enables spread/rest lowering).
    known_array_len: Option<usize>,
    known_object_keys: Option<Vec<&'a str>>,
}

struct FunctionState<'a> {
    name: String,
    param_count: u8,
    rest_param: Option<(String, Reg)>,
    is_generator: bool,
    enclosing_class: Option<&'a str>,
    enclosing_super: Option<&'a str>,
    next_reg: u16,
    max_regs: u16,
    scope_depth: usize,
    locals: Vec<LocalBinding<'a>>,
    local_buckets: Vec<u32>,
    upvalues: Vec<UpvalueDesc>,
    upvalue_hashes: Vec<u64>,
    code: Vec<FastOp>,
    consts: Vec<VmValue>,
    const_table: Vec<u16>,
    ic_count: usize,
    exception_handlers: Vec<ExceptionHandler>,
    throw_sites: Vec<ThrowSite>,
    yield_sites: Vec<YieldSite>,
    classes: Vec<ClassDescriptor>,
    nested_chunks: Vec<CompiledChunk>,
}

impl<'a> FunctionState<'a> {
    fn new(name: impl Into<String>, is_generator: bool) -> Self {
        Self {
            name: name.into(),
            param_count: 0,
            rest_param: None,
            is_generator,
            enclosing_class: None,
            enclosing_super: None,
            next_reg: 0,
            max_regs: 1,
            scope_depth: 0,
            locals: Vec::new(),
            local_buckets: Vec::new(),
            upvalues: Vec::new(),
            upvalue_hashes: Vec::new(),
            code: Vec::new(),
            consts: Vec::new(),
            const_table: Vec::new(),
            ic_count: 0,
            exception_handlers: Vec::new(),
            throw_sites: Vec::new(),
            yield_sites: Vec::new(),
            classes: Vec::new(),
            nested_chunks: Vec::new(),
        }
    }

    fn alloc_reg(&mut self) -> Result<Reg, CompileError> {
        if self.next_reg >= 4096 {
            return Err(CompileError::TooManyRegisters);
        }
        let r = self.next_reg;
        self.next_reg += 1;
        if self.next_reg > self.max_regs {
            self.max_regs = self.next_reg;
        }
        Ok(r)
    }

    fn alloc_ic(&mut self) -> IcSlot {
        let slot = self.ic_count as IcSlot;
        self.ic_count += 1;
        slot
    }

    fn rebuild_const_table(&mut self, new_cap: usize) {
        self.const_table.clear();
        self.const_table.resize(new_cap, CONST_SLOT_EMPTY);
        let mask = new_cap - 1;
        for (pos, &val) in self.consts.iter().enumerate() {
            if let Some(h) = hash_vm_value(val) {
                let mut slot = h & mask;
                while self.const_table[slot] != CONST_SLOT_EMPTY {
                    slot = (slot + 1) & mask;
                }
                self.const_table[slot] = pos as u16;
            }
        }
    }

    fn add_const(&mut self, val: VmValue) -> Result<ConstIdx, CompileError> {
        if let Some(h) = hash_vm_value(val) {
            if self.const_table.is_empty() {
                if let Some(pos) = self.consts.iter().position(|&v| v == val) {
                    return Ok(pos as ConstIdx);
                }
            } else {
                let mask = self.const_table.len() - 1;
                let mut slot = h & mask;
                loop {
                    let existing = self.const_table[slot];
                    if existing == CONST_SLOT_EMPTY {
                        break;
                    }
                    if self.consts[existing as usize] == val {
                        return Ok(existing);
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        if self.consts.len() >= u16::MAX as usize {
            return Err(CompileError::TooManyConstants);
        }
        let idx = self.consts.len() as ConstIdx;
        self.consts.push(val);

        if self.const_table.is_empty() {
            if self.consts.len() >= 8 {
                self.rebuild_const_table(32);
            }
        } else if (self.consts.len() + 1) * 2 > self.const_table.len() {
            let new_cap = (self.const_table.len() * 2).max(32);
            self.rebuild_const_table(new_cap);
        } else if let Some(h) = hash_vm_value(val) {
            let mask = self.const_table.len() - 1;
            let mut slot = h & mask;
            while self.const_table[slot] != CONST_SLOT_EMPTY {
                slot = (slot + 1) & mask;
            }
            self.const_table[slot] = idx;
        }
        Ok(idx)
    }

    fn emit(&mut self, op: FastOp) -> u32 {
        let pc = self.code.len() as u32;
        self.code.push(op);
        pc
    }

    fn rebuild_local_buckets(&mut self, new_cap: usize) {
        self.local_buckets.clear();
        self.local_buckets.resize(new_cap, LOCAL_BUCKET_EMPTY);
        let mask = new_cap - 1;
        for (idx, l) in self.locals.iter_mut().enumerate() {
            let b = (l.name_hash as usize) & mask;
            l.prev_in_bucket = self.local_buckets[b];
            self.local_buckets[b] = idx as u32;
        }
    }

    fn declare_local(&mut self, name: &'a str) -> Result<Reg, CompileError> {
        let reg = self.alloc_reg()?;
        let name_hash = fnv1a_64(name.as_bytes());
        let idx = self.locals.len();
        let mut prev_in_bucket = LOCAL_BUCKET_EMPTY;
        if !self.local_buckets.is_empty() {
            if idx >= self.local_buckets.len() {
                self.locals.push(LocalBinding {
                    name,
                    name_hash,
                    prev_in_bucket: LOCAL_BUCKET_EMPTY,
                    reg,
                    depth: self.scope_depth,
                    known_array_len: None,
                    known_object_keys: None,
                });
                let new_cap = (self.local_buckets.len() * 2).max(32);
                self.rebuild_local_buckets(new_cap);
                return Ok(reg);
            }
            let mask = self.local_buckets.len() - 1;
            let b = (name_hash as usize) & mask;
            prev_in_bucket = self.local_buckets[b];
            self.local_buckets[b] = idx as u32;
        }
        self.locals.push(LocalBinding {
            name,
            name_hash,
            prev_in_bucket,
            reg,
            depth: self.scope_depth,
            known_array_len: None,
            known_object_keys: None,
        });
        if self.local_buckets.is_empty() && self.locals.len() >= 12 {
            self.rebuild_local_buckets(32);
        }
        Ok(reg)
    }

    #[inline]
    fn lookup_local_index(&self, name: &str, h: u64) -> Option<usize> {
        if self.local_buckets.is_empty() {
            return self
                .locals
                .iter()
                .rposition(|l| l.name_hash == h && l.name == name);
        }
        let mask = self.local_buckets.len() - 1;
        let mut cur = self.local_buckets[(h as usize) & mask];
        while cur != LOCAL_BUCKET_EMPTY {
            let l = &self.locals[cur as usize];
            if l.name_hash == h && l.name == name {
                return Some(cur as usize);
            }
            cur = l.prev_in_bucket;
        }
        None
    }

    #[inline]
    fn lookup_local(&self, name: &str) -> Option<&LocalBinding<'a>> {
        let h = fnv1a_64(name.as_bytes());
        self.lookup_local_index(name, h).map(|i| &self.locals[i])
    }

    #[inline]
    fn lookup_local_mut(&mut self, name: &str) -> Option<&mut LocalBinding<'a>> {
        let h = fnv1a_64(name.as_bytes());
        self.lookup_local_index(name, h)
            .map(move |i| &mut self.locals[i])
    }

    fn begin_scope(&mut self) {
        self.scope_depth += 1;
    }

    fn end_scope(&mut self) {
        let has_buckets = !self.local_buckets.is_empty();
        let mask = self.local_buckets.len().wrapping_sub(1);
        while let Some(last) = self.locals.last() {
            if last.depth == self.scope_depth {
                let popped = self.locals.pop().unwrap();
                if has_buckets {
                    let b = (popped.name_hash as usize) & mask;
                    self.local_buckets[b] = popped.prev_in_bucket;
                }
            } else {
                break;
            }
        }
        self.scope_depth = self.scope_depth.saturating_sub(1);
    }

    fn finish(mut self) -> CompiledChunk {
        let up_count = self.upvalues.len() as u16;
        let param_count = self.param_count as u16;
        if up_count > 0 {
            let remap = |r: Reg| -> Reg {
                if r >= UPVALUE_REG_BASE {
                    param_count + (r - UPVALUE_REG_BASE)
                } else if r >= param_count {
                    r + up_count
                } else {
                    r
                }
            };
            for op in &mut self.code {
                match op {
                    FastOp::LoadConst { dst, .. }
                    | FastOp::NewObject { dst }
                    | FastOp::NewPromise { dst } => {
                        *dst = remap(*dst);
                    }
                    FastOp::Move { dst, src } => {
                        *dst = remap(*dst);
                        *src = remap(*src);
                    }
                    FastOp::Add { dst, lhs, rhs }
                    | FastOp::Sub { dst, lhs, rhs }
                    | FastOp::Mul { dst, lhs, rhs }
                    | FastOp::LessThan { dst, lhs, rhs }
                    | FastOp::Equal { dst, lhs, rhs } => {
                        *dst = remap(*dst);
                        *lhs = remap(*lhs);
                        *rhs = remap(*rhs);
                    }
                    FastOp::GetPropIc { dst, obj, .. } => {
                        *dst = remap(*dst);
                        *obj = remap(*obj);
                    }
                    FastOp::SetPropIc { obj, val, .. } => {
                        *obj = remap(*obj);
                        *val = remap(*val);
                    }
                    FastOp::Call {
                        dst,
                        func,
                        arg_base,
                        ..
                    } => {
                        *dst = remap(*dst);
                        *func = remap(*func);
                        *arg_base = remap(*arg_base);
                    }
                    FastOp::Jump { .. } | FastOp::DrainMicrotasks => {}
                    FastOp::JumpIfFalse { cond, .. } => {
                        *cond = remap(*cond);
                    }
                    FastOp::RegexMatch { dst, input, .. } => {
                        *dst = remap(*dst);
                        *input = remap(*input);
                    }
                    FastOp::ResolvePromise { promise, val } => {
                        *promise = remap(*promise);
                        *val = remap(*val);
                    }
                    FastOp::Return { src } => {
                        *src = remap(*src);
                    }
                }
            }
            for h in &mut self.exception_handlers {
                if let Some(r) = &mut h.catch_reg {
                    *r = remap(*r);
                }
            }
            for t in &mut self.throw_sites {
                t.value_reg = remap(t.value_reg);
            }
            for y in &mut self.yield_sites {
                y.yield_reg = remap(y.yield_reg);
                y.resume_dst = remap(y.resume_dst);
            }
            if let Some((_, r)) = &mut self.rest_param {
                *r = remap(*r);
            }
            for child in &mut self.nested_chunks {
                for u in &mut child.upvalues {
                    if u.is_local && u.index >= param_count {
                        u.index += up_count;
                    }
                }
            }
            self.max_regs += up_count;
        }
        CompiledChunk {
            name: self.name,
            num_regs: self.max_regs.max(param_count + up_count),
            param_count: self.param_count,
            rest_param: self.rest_param,
            is_generator: self.is_generator,
            code: self.code,
            consts: self.consts,
            ic_count: self.ic_count,
            upvalues: self.upvalues,
            exception_handlers: self.exception_handlers,
            throw_sites: self.throw_sites,
            yield_sites: self.yield_sites,
            classes: self.classes,
            nested_chunks: self.nested_chunks,
        }
    }
}

/// Temporary register tag for upvalues during codegen; remapped in [`FunctionState::finish`].
const UPVALUE_REG_BASE: Reg = 0x8000;

#[derive(Clone, Debug)]
struct ExprMeta<'a> {
    reg: Reg,
    known_array_len: Option<usize>,
    known_object_keys: Option<Vec<&'a str>>,
}

/// ES2022 source-to-bytecode compiler targeting [`FastVm`].
pub struct Es2022Compiler {
    tokens: Vec<Token>,
    escaped_strings: Vec<String>,
}

impl Default for Es2022Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Es2022Compiler {
    pub fn new() -> Self {
        Self {
            tokens: Vec::new(),
            escaped_strings: Vec::new(),
        }
    }

    /// Compiles an ES2022 script/module source string into a [`CompiledChunk`]
    /// whose [`FastOp`] bytecode is directly executable on `vm`.
    pub fn compile(
        &mut self,
        source: &str,
        vm: &mut FastVm,
    ) -> Result<CompiledChunk, CompileError> {
        tokenize(source, &mut self.tokens, &mut self.escaped_strings)?;
        let mut parser = Parser {
            source,
            tokens: &self.tokens,
            escaped: &self.escaped_strings,
            pos: 0,
            scopes: vec![FunctionState::new("<script>", false)],
        };
        parser.compile_program(vm)
    }
}

struct Parser<'a> {
    source: &'a str,
    tokens: &'a [Token],
    escaped: &'a [String],
    pos: usize,
    scopes: Vec<FunctionState<'a>>,
}

impl<'a> Parser<'a> {
    fn compile_program(&mut self, vm: &mut FastVm) -> Result<CompiledChunk, CompileError> {
        while !self.check(&TokenKind::Eof) {
            self.compile_stmt(vm)?;
        }

        // Ensure implicit return if last instruction is not a Return.
        let needs_ret = !matches!(self.cur().code.last(), Some(FastOp::Return { .. }));
        if needs_ret {
            let r = self.cur_mut().alloc_reg()?;
            let idx = self.cur_mut().add_const(VmValue::Undefined)?;
            self.cur_mut().emit(FastOp::LoadConst { dst: r, idx });
            self.cur_mut().emit(FastOp::Return { src: r });
        }

        Ok(self.scopes.pop().unwrap().finish())
    }

    #[inline]
    fn slice(&self, start: u32, end: u32) -> &'a str {
        &self.source[start as usize..end as usize]
    }

    #[inline]
    fn cur(&self) -> &FunctionState<'a> {
        self.scopes.last().unwrap()
    }

    #[inline]
    fn cur_mut(&mut self) -> &mut FunctionState<'a> {
        self.scopes.last_mut().unwrap()
    }

    #[inline]
    fn peek(&self) -> Token {
        self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    #[inline]
    fn peek_next(&self) -> Token {
        self.tokens[(self.pos + 1).min(self.tokens.len() - 1)]
    }

    #[inline]
    fn advance(&mut self) -> Token {
        let tok = self.peek();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    #[inline]
    fn check(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    #[inline]
    fn consume_if(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind) -> Result<Token, CompileError> {
        if self.check(kind) {
            Ok(self.advance())
        } else {
            let t = self.peek();
            Err(CompileError::UnexpectedToken {
                line: t.line,
                message: format!("expected {:?}, got {:?}", kind, t.kind),
            })
        }
    }

    fn expect_ident(&mut self) -> Result<&'a str, CompileError> {
        let t = self.advance();
        match t.kind {
            TokenKind::Ident(s, e) => Ok(self.slice(s, e)),
            other => Err(CompileError::UnexpectedToken {
                line: t.line,
                message: format!("expected identifier, got {:?}", other),
            }),
        }
    }

    /// Resolves `name` in the current function or captures it as an upvalue from outer scopes.
    fn resolve_variable(&mut self, name: &str) -> Result<Reg, CompileError> {
        let h = fnv1a_64(name.as_bytes());
        if let Some(idx) = self.cur().lookup_local_index(name, h) {
            return Ok(self.cur().locals[idx].reg);
        }
        let depth = self.scopes.len();
        if depth > 1 {
            if let Some(up_idx) = self.resolve_upvalue_recursive(depth - 1, name, h) {
                return Ok(UPVALUE_REG_BASE + up_idx);
            }
        }
        Err(CompileError::UndefinedVariable(String::from(name)))
    }

    fn resolve_upvalue_recursive(&mut self, scope_idx: usize, name: &str, h: u64) -> Option<u16> {
        if scope_idx == 0 {
            return None;
        }
        // Check if already captured in `scopes[scope_idx]`.
        {
            let scope = &self.scopes[scope_idx];
            for (pos, (&uh, u)) in scope
                .upvalue_hashes
                .iter()
                .zip(scope.upvalues.iter())
                .enumerate()
            {
                if uh == h && u.name == name {
                    return Some(pos as u16);
                }
            }
        }
        // Check immediately enclosing scope's locals.
        if let Some(local_idx) = self.scopes[scope_idx - 1].lookup_local_index(name, h) {
            let local_reg = self.scopes[scope_idx - 1].locals[local_idx].reg;
            let up_idx = self.scopes[scope_idx].upvalues.len() as u16;
            self.scopes[scope_idx].upvalues.push(UpvalueDesc {
                is_local: true,
                index: local_reg,
                name: String::from(name),
            });
            self.scopes[scope_idx].upvalue_hashes.push(h);
            return Some(up_idx);
        }
        // Recursively chain from grandparent scope.
        let parent_up = self.resolve_upvalue_recursive(scope_idx - 1, name, h)?;
        let up_idx = self.scopes[scope_idx].upvalues.len() as u16;
        self.scopes[scope_idx].upvalues.push(UpvalueDesc {
            is_local: false,
            index: parent_up,
            name: String::from(name),
        });
        self.scopes[scope_idx].upvalue_hashes.push(h);
        Some(up_idx)
    }

    // -----------------------------------------------------------------------
    // Statements
    // -----------------------------------------------------------------------

    fn compile_stmt(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        match self.peek().kind {
            TokenKind::Const | TokenKind::Let | TokenKind::Var => self.compile_var_decl(vm),
            TokenKind::Function => self.compile_function_decl(vm),
            TokenKind::Class => self.compile_class_decl(vm),
            TokenKind::Return => self.compile_return_stmt(vm),
            TokenKind::If => self.compile_if_stmt(vm),
            TokenKind::While => self.compile_while_stmt(vm),
            TokenKind::For => self.compile_for_stmt(vm),
            TokenKind::Try => self.compile_try_stmt(vm),
            TokenKind::Throw => self.compile_throw_stmt(vm),
            TokenKind::LBrace => self.compile_block(vm),
            TokenKind::Semicolon => {
                self.advance();
                Ok(())
            }
            _ => {
                let _ = self.compile_expr(vm)?;
                self.consume_if(&TokenKind::Semicolon);
                Ok(())
            }
        }
    }

    fn compile_block(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::LBrace)?;
        self.cur_mut().begin_scope();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            self.compile_stmt(vm)?;
        }
        self.expect(&TokenKind::RBrace)?;
        self.cur_mut().end_scope();
        Ok(())
    }

    fn compile_var_decl(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.advance(); // const / let / var
        match self.peek().kind {
            TokenKind::LBrace => self.compile_object_destructuring(vm),
            TokenKind::LBracket => self.compile_array_destructuring(vm),
            TokenKind::Ident(s, e) => {
                self.advance();
                let name = self.slice(s, e);
                let reg = self.cur_mut().declare_local(name)?;
                if self.consume_if(&TokenKind::Assign) {
                    let rhs = self.compile_expr(vm)?;
                    if rhs.reg != reg {
                        self.cur_mut().emit(FastOp::Move {
                            dst: reg,
                            src: rhs.reg,
                        });
                    }
                    if let Some(binding) = self.cur_mut().lookup_local_mut(name) {
                        binding.known_array_len = rhs.known_array_len;
                        binding.known_object_keys = rhs.known_object_keys;
                    }
                } else {
                    let idx = self.cur_mut().add_const(VmValue::Undefined)?;
                    self.cur_mut().emit(FastOp::LoadConst { dst: reg, idx });
                }
                self.consume_if(&TokenKind::Semicolon);
                Ok(())
            }
            other => Err(CompileError::UnexpectedToken {
                line: self.peek().line,
                message: format!("expected variable binding, got {:?}", other),
            }),
        }
    }

    /// Compiles `const { a, b: alias, c = default, ...rest } = expr;`.
    fn compile_object_destructuring(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::LBrace)?;
        struct ObjFieldPat<'a> {
            prop_name: &'a str,
            local_name: &'a str,
            default_tokens: Option<(usize, usize)>,
        }
        let mut fields: Vec<ObjFieldPat<'a>> = Vec::new();
        let mut rest_name: Option<&'a str> = None;

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.consume_if(&TokenKind::Ellipsis) {
                rest_name = Some(self.expect_ident()?);
                self.consume_if(&TokenKind::Comma);
                break;
            }
            let prop_name = self.expect_ident()?;
            let local_name = if self.consume_if(&TokenKind::Colon) {
                self.expect_ident()?
            } else {
                prop_name
            };
            let default_tokens = if self.consume_if(&TokenKind::Assign) {
                let start = self.pos;
                let mut depth = 0usize;
                while !self.check(&TokenKind::Eof) {
                    match self.peek().kind {
                        TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                        TokenKind::RParen | TokenKind::RBracket => depth = depth.saturating_sub(1),
                        TokenKind::RBrace if depth == 0 => break,
                        TokenKind::RBrace => depth -= 1,
                        TokenKind::Comma if depth == 0 => break,
                        _ => {}
                    }
                    self.advance();
                }
                Some((start, self.pos))
            } else {
                None
            };
            fields.push(ObjFieldPat {
                prop_name,
                local_name,
                default_tokens,
            });
            if !self.consume_if(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        self.expect(&TokenKind::Assign)?;
        let src = self.compile_expr(vm)?;
        self.consume_if(&TokenKind::Semicolon);
        let resume_pos = self.pos;

        let mut extracted_keys: Vec<&'a str> = Vec::with_capacity(fields.len());
        for f in fields {
            extracted_keys.push(f.prop_name);
            let dst = self.cur_mut().declare_local(f.local_name)?;
            let key = vm.intern_key(f.prop_name);
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(FastOp::GetPropIc {
                dst,
                obj: src.reg,
                key,
                ic,
            });
            if let Some((d_start, _d_end)) = f.default_tokens {
                self.emit_default_fallback(vm, dst, d_start)?;
                self.pos = resume_pos;
            }
        }

        if let Some(rname) = rest_name {
            let rest_reg = self.cur_mut().declare_local(rname)?;
            self.cur_mut().emit(FastOp::NewObject { dst: rest_reg });
            let mut rest_keys: Vec<&'a str> = Vec::new();
            if let Some(src_keys) = src.known_object_keys {
                for k in src_keys {
                    if !extracted_keys.contains(&k) {
                        let key = vm.intern_key(k);
                        let tmp = self.cur_mut().alloc_reg()?;
                        let get_ic = self.cur_mut().alloc_ic();
                        let set_ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(FastOp::GetPropIc {
                            dst: tmp,
                            obj: src.reg,
                            key,
                            ic: get_ic,
                        });
                        self.cur_mut().emit(FastOp::SetPropIc {
                            obj: rest_reg,
                            key,
                            val: tmp,
                            ic: set_ic,
                        });
                        rest_keys.push(k);
                    }
                }
            }
            if let Some(b) = self.cur_mut().lookup_local_mut(rname) {
                b.known_object_keys = Some(rest_keys);
            }
        }

        Ok(())
    }

    /// Compiles `const [x, y = default, ...rest] = expr;`.
    fn compile_array_destructuring(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::LBracket)?;
        struct ArrElemPat<'a> {
            index: usize,
            local_name: Option<&'a str>,
            default_start: Option<usize>,
        }
        let mut elems: Vec<ArrElemPat<'a>> = Vec::new();
        let mut rest_pat: Option<(usize, &'a str)> = None;
        let mut idx = 0usize;

        while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
            if self.consume_if(&TokenKind::Comma) {
                // Elision: `const [, second] = arr;`
                elems.push(ArrElemPat {
                    index: idx,
                    local_name: None,
                    default_start: None,
                });
                idx += 1;
                continue;
            }
            if self.consume_if(&TokenKind::Ellipsis) {
                let rname = self.expect_ident()?;
                rest_pat = Some((idx, rname));
                self.consume_if(&TokenKind::Comma);
                break;
            }
            let local_name = self.expect_ident()?;
            let default_start = if self.consume_if(&TokenKind::Assign) {
                let start = self.pos;
                let mut depth = 0usize;
                while !self.check(&TokenKind::Eof) {
                    match self.peek().kind {
                        TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                        TokenKind::RParen | TokenKind::RBrace => depth = depth.saturating_sub(1),
                        TokenKind::RBracket if depth == 0 => break,
                        TokenKind::RBracket => depth -= 1,
                        TokenKind::Comma if depth == 0 => break,
                        _ => {}
                    }
                    self.advance();
                }
                Some(start)
            } else {
                None
            };
            elems.push(ArrElemPat {
                index: idx,
                local_name: Some(local_name),
                default_start,
            });
            idx += 1;
            if !self.consume_if(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Assign)?;
        let src = self.compile_expr(vm)?;
        self.consume_if(&TokenKind::Semicolon);
        let resume_pos = self.pos;

        let mut num_buf = [0u8; 24];
        for e in elems {
            if let Some(name) = e.local_name {
                let dst = self.cur_mut().declare_local(name)?;
                let key_str = fmt_usize_stack(e.index, &mut num_buf);
                let key = vm.intern_key(key_str);
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(FastOp::GetPropIc {
                    dst,
                    obj: src.reg,
                    key,
                    ic,
                });
                if let Some(d_start) = e.default_start {
                    self.emit_default_fallback(vm, dst, d_start)?;
                    self.pos = resume_pos;
                }
            }
        }

        if let Some((start_idx, rname)) = rest_pat {
            let rest_reg = self.cur_mut().declare_local(rname)?;
            self.cur_mut().emit(FastOp::NewObject { dst: rest_reg });
            let total_len = src.known_array_len.unwrap_or(0);
            let rest_len = total_len.saturating_sub(start_idx);
            let mut dst_buf = [0u8; 24];
            for offset in 0..rest_len {
                let src_key = vm.intern_key(fmt_usize_stack(start_idx + offset, &mut num_buf));
                let dst_key = vm.intern_key(fmt_usize_stack(offset, &mut dst_buf));
                let tmp = self.cur_mut().alloc_reg()?;
                let get_ic = self.cur_mut().alloc_ic();
                let set_ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(FastOp::GetPropIc {
                    dst: tmp,
                    obj: src.reg,
                    key: src_key,
                    ic: get_ic,
                });
                self.cur_mut().emit(FastOp::SetPropIc {
                    obj: rest_reg,
                    key: dst_key,
                    val: tmp,
                    ic: set_ic,
                });
            }
            let len_reg = self.cur_mut().alloc_reg()?;
            let len_const = self.cur_mut().add_const(VmValue::Int(rest_len as i64))?;
            self.cur_mut().emit(FastOp::LoadConst {
                dst: len_reg,
                idx: len_const,
            });
            let len_key = vm.intern_key("length");
            let len_ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(FastOp::SetPropIc {
                obj: rest_reg,
                key: len_key,
                val: len_reg,
                ic: len_ic,
            });
            if let Some(b) = self.cur_mut().lookup_local_mut(rname) {
                b.known_array_len = Some(rest_len);
            }
        }

        Ok(())
    }

    fn emit_default_fallback(
        &mut self,
        vm: &mut FastVm,
        dst: Reg,
        default_token_pos: usize,
    ) -> Result<(), CompileError> {
        let undef_reg = self.cur_mut().alloc_reg()?;
        let undef_idx = self.cur_mut().add_const(VmValue::Undefined)?;
        self.cur_mut().emit(FastOp::LoadConst {
            dst: undef_reg,
            idx: undef_idx,
        });
        let eq_reg = self.cur_mut().alloc_reg()?;
        self.cur_mut().emit(FastOp::Equal {
            dst: eq_reg,
            lhs: dst,
            rhs: undef_reg,
        });
        let jif_pc = self.cur_mut().emit(FastOp::JumpIfFalse {
            cond: eq_reg,
            target: 0,
        });
        self.pos = default_token_pos;
        let def_val = self.compile_expr(vm)?;
        self.cur_mut().emit(FastOp::Move {
            dst,
            src: def_val.reg,
        });
        let after_pc = self.cur().code.len() as u32;
        self.cur_mut().code[jif_pc as usize] = FastOp::JumpIfFalse {
            cond: eq_reg,
            target: after_pc,
        };
        Ok(())
    }

    fn compile_function_decl(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::Function)?;
        let is_gen = self.consume_if(&TokenKind::Star);
        let name = self.expect_ident()?;
        let local_reg = self.cur_mut().declare_local(name)?;
        let chunk_idx =
            self.compile_function_body(String::from(name), is_gen, false, None, None, vm)?;
        let const_idx = self.cur_mut().add_const(VmValue::Func(chunk_idx as u16))?;
        self.cur_mut().emit(FastOp::LoadConst {
            dst: local_reg,
            idx: const_idx,
        });
        Ok(())
    }

    fn compile_function_body(
        &mut self,
        name: String,
        is_generator: bool,
        bind_this: bool,
        enclosing_class: Option<&'a str>,
        enclosing_super: Option<&'a str>,
        vm: &mut FastVm,
    ) -> Result<usize, CompileError> {
        self.expect(&TokenKind::LParen)?;
        let mut params: Vec<&'a str> = Vec::new();
        let mut rest_param_name: Option<&'a str> = None;
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            if self.consume_if(&TokenKind::Ellipsis) {
                rest_param_name = Some(self.expect_ident()?);
                self.consume_if(&TokenKind::Comma);
                break;
            }
            params.push(self.expect_ident()?);
            if !self.consume_if(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let mut fstate = FunctionState::new(name, is_generator);
        fstate.enclosing_class = enclosing_class;
        fstate.enclosing_super = enclosing_super;
        if bind_this {
            let _ = fstate.declare_local("this")?;
        }
        for &p in &params {
            let _ = fstate.declare_local(p)?;
        }
        if let Some(rn) = rest_param_name {
            let r_reg = fstate.declare_local(rn)?;
            fstate.rest_param = Some((String::from(rn), r_reg));
        }
        fstate.param_count = fstate.next_reg as u8;

        self.scopes.push(fstate);
        self.expect(&TokenKind::LBrace)?;
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            self.compile_stmt(vm)?;
        }
        self.expect(&TokenKind::RBrace)?;

        let needs_ret = !matches!(self.cur().code.last(), Some(FastOp::Return { .. }));
        if needs_ret {
            let r = self.cur_mut().alloc_reg()?;
            let idx = self.cur_mut().add_const(VmValue::Undefined)?;
            self.cur_mut().emit(FastOp::LoadConst { dst: r, idx });
            self.cur_mut().emit(FastOp::Return { src: r });
        }

        let finished = self.scopes.pop().unwrap().finish();
        let chunk_idx = self.cur().nested_chunks.len();
        self.cur_mut().nested_chunks.push(finished);
        Ok(chunk_idx)
    }

    fn compile_class_decl(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::Class)?;
        let class_name = self.expect_ident()?;
        let super_class = if self.consume_if(&TokenKind::Extends) {
            Some(self.expect_ident()?)
        } else {
            None
        };

        let mut desc = ClassDescriptor {
            name: String::from(class_name),
            super_class: super_class.map(String::from),
            constructor_chunk: None,
            methods: BTreeMap::new(),
            static_methods: BTreeMap::new(),
            fields: Vec::new(),
        };

        self.expect(&TokenKind::LBrace)?;
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.consume_if(&TokenKind::Semicolon) {
                continue;
            }
            let is_static = self.consume_if(&TokenKind::Static);
            let is_gen = self.consume_if(&TokenKind::Star);
            let member_name = self.expect_ident()?;

            if self.check(&TokenKind::LParen) {
                let mut full_name = String::with_capacity(class_name.len() + 1 + member_name.len());
                full_name.push_str(class_name);
                full_name.push('.');
                full_name.push_str(member_name);
                let chunk_idx = self.compile_function_body(
                    full_name,
                    is_gen,
                    !is_static,
                    Some(class_name),
                    super_class,
                    vm,
                )?;
                if !is_static && member_name == "constructor" {
                    desc.constructor_chunk = Some(chunk_idx);
                } else if is_static {
                    desc.static_methods.insert(String::from(member_name), chunk_idx);
                } else {
                    desc.methods.insert(String::from(member_name), chunk_idx);
                }
            } else {
                // Class field declaration: `field = init;` or `field;`
                desc.fields.push(String::from(member_name));
                if self.consume_if(&TokenKind::Assign) {
                    let _ = self.compile_expr(vm)?;
                }
                self.consume_if(&TokenKind::Semicolon);
            }
        }
        self.expect(&TokenKind::RBrace)?;
        self.cur_mut().classes.push(desc);
        Ok(())
    }

    fn compile_return_stmt(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::Return)?;
        let reg = if self.check(&TokenKind::Semicolon) || self.check(&TokenKind::RBrace) {
            let r = self.cur_mut().alloc_reg()?;
            let idx = self.cur_mut().add_const(VmValue::Undefined)?;
            self.cur_mut().emit(FastOp::LoadConst { dst: r, idx });
            r
        } else {
            self.compile_expr(vm)?.reg
        };
        self.consume_if(&TokenKind::Semicolon);
        self.cur_mut().emit(FastOp::Return { src: reg });
        Ok(())
    }

    fn compile_if_stmt(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::If)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.compile_expr(vm)?;
        self.expect(&TokenKind::RParen)?;

        let jif_pc = self.cur_mut().emit(FastOp::JumpIfFalse {
            cond: cond.reg,
            target: 0,
        });
        self.compile_stmt(vm)?;

        if self.consume_if(&TokenKind::Else) {
            let jmp_end_pc = self.cur_mut().emit(FastOp::Jump { target: 0 });
            let else_pc = self.cur().code.len() as u32;
            self.cur_mut().code[jif_pc as usize] = FastOp::JumpIfFalse {
                cond: cond.reg,
                target: else_pc,
            };
            self.compile_stmt(vm)?;
            let end_pc = self.cur().code.len() as u32;
            self.cur_mut().code[jmp_end_pc as usize] = FastOp::Jump { target: end_pc };
        } else {
            let end_pc = self.cur().code.len() as u32;
            self.cur_mut().code[jif_pc as usize] = FastOp::JumpIfFalse {
                cond: cond.reg,
                target: end_pc,
            };
        }
        Ok(())
    }

    fn compile_while_stmt(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::While)?;
        let loop_start = self.cur().code.len() as u32;
        self.expect(&TokenKind::LParen)?;
        let cond = self.compile_expr(vm)?;
        self.expect(&TokenKind::RParen)?;
        let exit_jif = self.cur_mut().emit(FastOp::JumpIfFalse {
            cond: cond.reg,
            target: 0,
        });
        self.compile_stmt(vm)?;
        self.cur_mut().emit(FastOp::Jump { target: loop_start });
        let after_loop = self.cur().code.len() as u32;
        self.cur_mut().code[exit_jif as usize] = FastOp::JumpIfFalse {
            cond: cond.reg,
            target: after_loop,
        };
        Ok(())
    }

    fn compile_for_stmt(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::For)?;
        self.expect(&TokenKind::LParen)?;
        self.cur_mut().begin_scope();
        if !self.consume_if(&TokenKind::Semicolon) {
            if matches!(
                self.peek().kind,
                TokenKind::Let | TokenKind::Var | TokenKind::Const
            ) {
                self.compile_var_decl(vm)?;
            } else {
                let _ = self.compile_expr(vm)?;
                self.expect(&TokenKind::Semicolon)?;
            }
        }

        let cond_pc = self.cur().code.len() as u32;
        let exit_jif = if !self.check(&TokenKind::Semicolon) {
            let cond = self.compile_expr(vm)?;
            self.expect(&TokenKind::Semicolon)?;
            Some((
                cond.reg,
                self.cur_mut().emit(FastOp::JumpIfFalse {
                    cond: cond.reg,
                    target: 0,
                }),
            ))
        } else {
            self.advance();
            None
        };

        // Capture update expression token range to emit after body.
        let update_start = self.pos;
        let mut depth = 0usize;
        while !self.check(&TokenKind::Eof) {
            match self.peek().kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen if depth == 0 => break,
                TokenKind::RParen => depth -= 1,
                _ => {}
            }
            self.advance();
        }
        let update_end = self.pos;
        self.expect(&TokenKind::RParen)?;

        self.compile_stmt(vm)?;

        if update_start < update_end {
            let after_body_pos = self.pos;
            self.pos = update_start;
            let _ = self.compile_expr(vm)?;
            self.pos = after_body_pos;
        }

        self.cur_mut().emit(FastOp::Jump { target: cond_pc });
        let after_loop = self.cur().code.len() as u32;
        if let Some((cond_reg, jif_pc)) = exit_jif {
            self.cur_mut().code[jif_pc as usize] = FastOp::JumpIfFalse {
                cond: cond_reg,
                target: after_loop,
            };
        }
        self.cur_mut().end_scope();
        Ok(())
    }

    fn compile_try_stmt(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::Try)?;
        let try_start = self.cur().code.len() as u32;
        self.compile_block(vm)?;
        let try_end = self.cur().code.len() as u32;

        // Jump over catch block on normal completion of `try`.
        let jmp_after_try = self.cur_mut().emit(FastOp::Jump { target: 0 });

        let mut catch_pc = None;
        let mut catch_reg = None;
        let mut jmp_after_catch = None;

        if self.consume_if(&TokenKind::Catch) {
            catch_pc = Some(self.cur().code.len() as u32);
            self.cur_mut().begin_scope();
            if self.consume_if(&TokenKind::LParen) {
                let err_name = self.expect_ident()?;
                let r = self.cur_mut().declare_local(err_name)?;
                catch_reg = Some(r);
                self.expect(&TokenKind::RParen)?;
            }
            self.expect(&TokenKind::LBrace)?;
            while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                self.compile_stmt(vm)?;
            }
            self.expect(&TokenKind::RBrace)?;
            self.cur_mut().end_scope();
            jmp_after_catch = Some(self.cur_mut().emit(FastOp::Jump { target: 0 }));
        }

        let finally_pc = if self.consume_if(&TokenKind::Finally) {
            let fpc = self.cur().code.len() as u32;
            self.compile_block(vm)?;
            Some(fpc)
        } else {
            None
        };

        let end_pc = self.cur().code.len() as u32;
        let normal_target = finally_pc.unwrap_or(end_pc);
        self.cur_mut().code[jmp_after_try as usize] = FastOp::Jump {
            target: normal_target,
        };
        if let Some(jc) = jmp_after_catch {
            self.cur_mut().code[jc as usize] = FastOp::Jump {
                target: normal_target,
            };
        }

        self.cur_mut().exception_handlers.push(ExceptionHandler {
            try_start,
            try_end,
            catch_pc,
            catch_reg,
            finally_pc,
            end_pc,
        });
        Ok(())
    }

    fn compile_throw_stmt(&mut self, vm: &mut FastVm) -> Result<(), CompileError> {
        self.expect(&TokenKind::Throw)?;
        let val = self.compile_expr(vm)?;
        self.consume_if(&TokenKind::Semicolon);
        let pc = self.cur_mut().emit(FastOp::Return { src: val.reg });
        self.cur_mut().throw_sites.push(ThrowSite {
            pc,
            value_reg: val.reg,
        });
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    fn compile_expr(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        if self.consume_if(&TokenKind::Yield) {
            let yield_val = if self.check(&TokenKind::Semicolon)
                || self.check(&TokenKind::RBrace)
                || self.check(&TokenKind::RParen)
            {
                let r = self.cur_mut().alloc_reg()?;
                let idx = self.cur_mut().add_const(VmValue::Undefined)?;
                self.cur_mut().emit(FastOp::LoadConst { dst: r, idx });
                r
            } else {
                self.compile_expr(vm)?.reg
            };
            let resume_dst = self.cur_mut().alloc_reg()?;
            let pc = self.cur_mut().emit(FastOp::Return { src: yield_val });
            self.cur_mut().yield_sites.push(YieldSite {
                pc,
                yield_reg: yield_val,
                resume_dst,
                resume_pc: pc + 1,
            });
            return Ok(ExprMeta {
                reg: resume_dst,
                known_array_len: None,
                known_object_keys: None,
            });
        }
        self.compile_assignment(vm)
    }

    fn compile_assignment(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        // Detect arrow function: `(a, b) => ...` or `x => ...`
        if self.is_arrow_function() {
            return self.compile_arrow_function(vm);
        }

        // Check `ident = expr`, `ident += expr`, `ident -= expr`.
        if let TokenKind::Ident(s, e) = self.peek().kind {
            if matches!(
                self.peek_next().kind,
                TokenKind::Assign | TokenKind::PlusAssign | TokenKind::MinusAssign
            ) {
                self.advance();
                let op = self.advance().kind;
                let name = self.slice(s, e);
                let dst = self.resolve_variable(name)?;
                let rhs = self.compile_assignment(vm)?;
                match op {
                    TokenKind::Assign => {
                        self.cur_mut().emit(FastOp::Move { dst, src: rhs.reg });
                    }
                    TokenKind::PlusAssign => {
                        self.cur_mut().emit(FastOp::Add {
                            dst,
                            lhs: dst,
                            rhs: rhs.reg,
                        });
                    }
                    TokenKind::MinusAssign => {
                        self.cur_mut().emit(FastOp::Sub {
                            dst,
                            lhs: dst,
                            rhs: rhs.reg,
                        });
                    }
                    _ => unreachable!(),
                }
                return Ok(ExprMeta {
                    reg: dst,
                    known_array_len: rhs.known_array_len,
                    known_object_keys: rhs.known_object_keys,
                });
            }
        }

        // Check property assignment `this.x = expr` or `obj.x = expr`.
        let saved_pos = self.pos;
        if matches!(self.peek().kind, TokenKind::This | TokenKind::Ident(..))
            && self.peek_next().kind == TokenKind::Dot
        {
            let obj_tok = self.advance();
            self.advance(); // '.'
            if let TokenKind::Ident(ps, pe) = self.peek().kind {
                if self.peek_next().kind == TokenKind::Assign {
                    self.advance(); // prop
                    self.advance(); // '='
                    let prop_name = self.slice(ps, pe);
                    let obj_reg = match obj_tok.kind {
                        TokenKind::This => self.resolve_variable("this")?,
                        TokenKind::Ident(os, oe) => {
                            let oname = self.slice(os, oe);
                            self.resolve_variable(oname)?
                        }
                        _ => unreachable!(),
                    };
                    let val = self.compile_assignment(vm)?;
                    let key = vm.intern_key(prop_name);
                    let ic = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(FastOp::SetPropIc {
                        obj: obj_reg,
                        key,
                        val: val.reg,
                        ic,
                    });
                    return Ok(val);
                }
            }
            self.pos = saved_pos;
        }

        self.compile_logical_or(vm)
    }

    fn is_arrow_function(&self) -> bool {
        if matches!(self.peek().kind, TokenKind::Ident(..))
            && self.peek_next().kind == TokenKind::Arrow
        {
            return true;
        }
        if self.peek().kind == TokenKind::LParen {
            let mut i = self.pos + 1;
            let mut depth = 1usize;
            while i < self.tokens.len() && depth > 0 {
                match self.tokens[i].kind {
                    TokenKind::LParen => depth += 1,
                    TokenKind::RParen => depth -= 1,
                    TokenKind::Eof => return false,
                    _ => {}
                }
                i += 1;
            }
            return i < self.tokens.len() && self.tokens[i].kind == TokenKind::Arrow;
        }
        false
    }

    fn compile_arrow_function(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut params: Vec<&'a str> = Vec::new();
        let mut rest_param_name: Option<&'a str> = None;
        if let TokenKind::Ident(s, e) = self.peek().kind {
            self.advance();
            params.push(self.slice(s, e));
        } else {
            self.expect(&TokenKind::LParen)?;
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                if self.consume_if(&TokenKind::Ellipsis) {
                    rest_param_name = Some(self.expect_ident()?);
                    self.consume_if(&TokenKind::Comma);
                    break;
                }
                params.push(self.expect_ident()?);
                if !self.consume_if(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
        }
        self.expect(&TokenKind::Arrow)?;

        let mut fstate = FunctionState::new("<arrow>", false);
        for &p in &params {
            let _ = fstate.declare_local(p)?;
        }
        if let Some(rn) = rest_param_name {
            let r = fstate.declare_local(rn)?;
            fstate.rest_param = Some((String::from(rn), r));
        }
        fstate.param_count = fstate.next_reg as u8;
        self.scopes.push(fstate);

        if self.check(&TokenKind::LBrace) {
            self.expect(&TokenKind::LBrace)?;
            while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                self.compile_stmt(vm)?;
            }
            self.expect(&TokenKind::RBrace)?;
            if !matches!(self.cur().code.last(), Some(FastOp::Return { .. })) {
                let r = self.cur_mut().alloc_reg()?;
                let idx = self.cur_mut().add_const(VmValue::Undefined)?;
                self.cur_mut().emit(FastOp::LoadConst { dst: r, idx });
                self.cur_mut().emit(FastOp::Return { src: r });
            }
        } else {
            let expr = self.compile_expr(vm)?;
            self.cur_mut().emit(FastOp::Return { src: expr.reg });
        }

        let finished = self.scopes.pop().unwrap().finish();
        let chunk_idx = self.cur().nested_chunks.len();
        self.cur_mut().nested_chunks.push(finished);
        let dst = self.cur_mut().alloc_reg()?;
        let cidx = self.cur_mut().add_const(VmValue::Func(chunk_idx as u16))?;
        self.cur_mut().emit(FastOp::LoadConst { dst, idx: cidx });
        Ok(ExprMeta {
            reg: dst,
            known_array_len: None,
            known_object_keys: None,
        })
    }

    fn compile_logical_or(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut lhs = self.compile_logical_and(vm)?;
        while self.consume_if(&TokenKind::OrOr) {
            let dst = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::Move { dst, src: lhs.reg });
            // If lhs is falsy, evaluate rhs; otherwise skip rhs.
            let false_const = self.cur_mut().add_const(VmValue::Bool(false))?;
            let tmp_false = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::LoadConst {
                dst: tmp_false,
                idx: false_const,
            });
            let jif_eval_rhs = self.cur_mut().emit(FastOp::JumpIfFalse {
                cond: lhs.reg,
                target: 0,
            });
            let jmp_done = self.cur_mut().emit(FastOp::Jump { target: 0 });
            let rhs_pc = self.cur().code.len() as u32;
            self.cur_mut().code[jif_eval_rhs as usize] = FastOp::JumpIfFalse {
                cond: lhs.reg,
                target: rhs_pc,
            };
            let rhs = self.compile_logical_and(vm)?;
            self.cur_mut().emit(FastOp::Move { dst, src: rhs.reg });
            let done_pc = self.cur().code.len() as u32;
            self.cur_mut().code[jmp_done as usize] = FastOp::Jump { target: done_pc };
            lhs = ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            };
        }
        Ok(lhs)
    }

    fn compile_logical_and(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut lhs = self.compile_equality(vm)?;
        while self.consume_if(&TokenKind::AndAnd) {
            let dst = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::Move { dst, src: lhs.reg });
            let jif_done = self.cur_mut().emit(FastOp::JumpIfFalse {
                cond: lhs.reg,
                target: 0,
            });
            let rhs = self.compile_equality(vm)?;
            self.cur_mut().emit(FastOp::Move { dst, src: rhs.reg });
            let done_pc = self.cur().code.len() as u32;
            self.cur_mut().code[jif_done as usize] = FastOp::JumpIfFalse {
                cond: lhs.reg,
                target: done_pc,
            };
            lhs = ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            };
        }
        Ok(lhs)
    }

    fn compile_equality(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut lhs = self.compile_comparison(vm)?;
        loop {
            let is_eq = match self.peek().kind {
                TokenKind::EqEq | TokenKind::EqEqEq => {
                    self.advance();
                    true
                }
                TokenKind::BangEq | TokenKind::BangEqEq => {
                    self.advance();
                    false
                }
                _ => break,
            };
            let rhs = self.compile_comparison(vm)?;
            let dst = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::Equal {
                dst,
                lhs: lhs.reg,
                rhs: rhs.reg,
            });
            if !is_eq {
                let false_reg = self.cur_mut().alloc_reg()?;
                let fidx = self.cur_mut().add_const(VmValue::Bool(false))?;
                self.cur_mut().emit(FastOp::LoadConst {
                    dst: false_reg,
                    idx: fidx,
                });
                self.cur_mut().emit(FastOp::Equal {
                    dst,
                    lhs: dst,
                    rhs: false_reg,
                });
            }
            lhs = ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            };
        }
        Ok(lhs)
    }

    fn compile_comparison(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut lhs = self.compile_additive(vm)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Lt | TokenKind::Le | TokenKind::Gt | TokenKind::Ge => {
                    self.advance().kind
                }
                _ => break,
            };
            let rhs = self.compile_additive(vm)?;
            let dst = self.cur_mut().alloc_reg()?;
            match op {
                TokenKind::Lt => {
                    self.cur_mut().emit(FastOp::LessThan {
                        dst,
                        lhs: lhs.reg,
                        rhs: rhs.reg,
                    });
                }
                TokenKind::Gt => {
                    self.cur_mut().emit(FastOp::LessThan {
                        dst,
                        lhs: rhs.reg,
                        rhs: lhs.reg,
                    });
                }
                TokenKind::Le => {
                    // a <= b  <=>  !(b < a)
                    self.cur_mut().emit(FastOp::LessThan {
                        dst,
                        lhs: rhs.reg,
                        rhs: lhs.reg,
                    });
                    let f_reg = self.cur_mut().alloc_reg()?;
                    let f_idx = self.cur_mut().add_const(VmValue::Bool(false))?;
                    self.cur_mut().emit(FastOp::LoadConst {
                        dst: f_reg,
                        idx: f_idx,
                    });
                    self.cur_mut().emit(FastOp::Equal {
                        dst,
                        lhs: dst,
                        rhs: f_reg,
                    });
                }
                TokenKind::Ge => {
                    // a >= b  <=>  !(a < b)
                    self.cur_mut().emit(FastOp::LessThan {
                        dst,
                        lhs: lhs.reg,
                        rhs: rhs.reg,
                    });
                    let f_reg = self.cur_mut().alloc_reg()?;
                    let f_idx = self.cur_mut().add_const(VmValue::Bool(false))?;
                    self.cur_mut().emit(FastOp::LoadConst {
                        dst: f_reg,
                        idx: f_idx,
                    });
                    self.cur_mut().emit(FastOp::Equal {
                        dst,
                        lhs: dst,
                        rhs: f_reg,
                    });
                }
                _ => unreachable!(),
            }
            lhs = ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            };
        }
        Ok(lhs)
    }

    fn compile_additive(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut lhs = self.compile_multiplicative(vm)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus | TokenKind::Minus => self.advance().kind,
                _ => break,
            };
            let rhs = self.compile_multiplicative(vm)?;
            let dst = self.cur_mut().alloc_reg()?;
            match op {
                TokenKind::Plus => {
                    self.cur_mut().emit(FastOp::Add {
                        dst,
                        lhs: lhs.reg,
                        rhs: rhs.reg,
                    });
                }
                TokenKind::Minus => {
                    self.cur_mut().emit(FastOp::Sub {
                        dst,
                        lhs: lhs.reg,
                        rhs: rhs.reg,
                    });
                }
                _ => unreachable!(),
            }
            lhs = ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            };
        }
        Ok(lhs)
    }

    fn compile_multiplicative(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut lhs = self.compile_unary(vm)?;
        while self.consume_if(&TokenKind::Star) {
            let rhs = self.compile_unary(vm)?;
            let dst = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::Mul {
                dst,
                lhs: lhs.reg,
                rhs: rhs.reg,
            });
            lhs = ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            };
        }
        Ok(lhs)
    }

    fn compile_unary(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        if self.consume_if(&TokenKind::Minus) {
            let val = self.compile_unary(vm)?;
            let zero = self.cur_mut().alloc_reg()?;
            let zidx = self.cur_mut().add_const(VmValue::Int(0))?;
            self.cur_mut().emit(FastOp::LoadConst {
                dst: zero,
                idx: zidx,
            });
            let dst = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::Sub {
                dst,
                lhs: zero,
                rhs: val.reg,
            });
            return Ok(ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            });
        }
        if self.consume_if(&TokenKind::Bang) {
            let val = self.compile_unary(vm)?;
            let f_reg = self.cur_mut().alloc_reg()?;
            let f_idx = self.cur_mut().add_const(VmValue::Bool(false))?;
            self.cur_mut().emit(FastOp::LoadConst {
                dst: f_reg,
                idx: f_idx,
            });
            let dst = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::Equal {
                dst,
                lhs: val.reg,
                rhs: f_reg,
            });
            return Ok(ExprMeta {
                reg: dst,
                known_array_len: None,
                known_object_keys: None,
            });
        }
        self.compile_postfix(vm)
    }

    fn compile_postfix(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let mut expr = self.compile_primary(vm)?;
        let mut num_buf = [0u8; 24];
        loop {
            if self.consume_if(&TokenKind::Dot) {
                let prop = self.expect_ident()?;
                let key = vm.intern_key(prop);
                let dst = self.cur_mut().alloc_reg()?;
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(FastOp::GetPropIc {
                    dst,
                    obj: expr.reg,
                    key,
                    ic,
                });
                expr = ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                };
            } else if self.consume_if(&TokenKind::LBracket) {
                let idx_tok = self.advance();
                let key = match idx_tok.kind {
                    TokenKind::Int(n) => vm.intern_key(fmt_i64_stack(n, &mut num_buf)),
                    TokenKind::StrSlice(s, e) => vm.intern_key(self.slice(s, e)),
                    TokenKind::StrEscaped(idx) => vm.intern_key(&self.escaped[idx as usize]),
                    other => {
                        return Err(CompileError::UnexpectedToken {
                            line: idx_tok.line,
                            message: format!("expected constant index, got {:?}", other),
                        });
                    }
                };
                self.expect(&TokenKind::RBracket)?;
                let dst = self.cur_mut().alloc_reg()?;
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(FastOp::GetPropIc {
                    dst,
                    obj: expr.reg,
                    key,
                    ic,
                });
                expr = ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                };
            } else if self.consume_if(&TokenKind::LParen) {
                let mut arg_regs = Vec::new();
                while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                    if self.consume_if(&TokenKind::Ellipsis) {
                        let spread = self.compile_expr(vm)?;
                        let len = spread.known_array_len.unwrap_or(0);
                        for i in 0..len {
                            let key = vm.intern_key(fmt_usize_stack(i, &mut num_buf));
                            let r = self.cur_mut().alloc_reg()?;
                            let ic = self.cur_mut().alloc_ic();
                            self.cur_mut().emit(FastOp::GetPropIc {
                                dst: r,
                                obj: spread.reg,
                                key,
                                ic,
                            });
                            arg_regs.push(r);
                        }
                    } else {
                        arg_regs.push(self.compile_expr(vm)?.reg);
                    }
                    if !self.consume_if(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen)?;

                // Place call arguments into contiguous registers starting at `arg_base`.
                let arg_base = self.cur().next_reg;
                for &ar in &arg_regs {
                    let slot = self.cur_mut().alloc_reg()?;
                    self.cur_mut().emit(FastOp::Move { dst: slot, src: ar });
                }
                let dst = self.cur_mut().alloc_reg()?;
                self.cur_mut().emit(FastOp::Call {
                    dst,
                    func: expr.reg,
                    arg_base,
                    argc: arg_regs.len() as u8,
                });
                expr = ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn compile_primary(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        let tok = self.peek();
        match tok.kind {
            TokenKind::Int(n) => {
                self.advance();
                let dst = self.cur_mut().alloc_reg()?;
                let idx = self.cur_mut().add_const(VmValue::Int(n))?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::Float(f) => {
                self.advance();
                let dst = self.cur_mut().alloc_reg()?;
                let idx = self.cur_mut().add_const(VmValue::Float(f))?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::StrSlice(s, e) => {
                self.advance();
                let dst = self.cur_mut().alloc_reg()?;
                let sid = vm.intern_str(self.slice(s, e));
                let idx = self.cur_mut().add_const(VmValue::Str(sid))?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::StrEscaped(idx_s) => {
                self.advance();
                let dst = self.cur_mut().alloc_reg()?;
                let sid = vm.intern_str(&self.escaped[idx_s as usize]);
                let idx = self.cur_mut().add_const(VmValue::Str(sid))?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::True | TokenKind::False => {
                let b = tok.kind == TokenKind::True;
                self.advance();
                let dst = self.cur_mut().alloc_reg()?;
                let idx = self.cur_mut().add_const(VmValue::Bool(b))?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::Null => {
                self.advance();
                let dst = self.cur_mut().alloc_reg()?;
                let idx = self.cur_mut().add_const(VmValue::Null)?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::Undefined => {
                self.advance();
                let dst = self.cur_mut().alloc_reg()?;
                let idx = self.cur_mut().add_const(VmValue::Undefined)?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::This => {
                self.advance();
                let reg = self.resolve_variable("this")?;
                Ok(ExprMeta {
                    reg,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            TokenKind::Super => self.compile_super_expr(vm),
            TokenKind::Ident(s, e) => {
                self.advance();
                let name = self.slice(s, e);
                let reg = self.resolve_variable(name)?;
                let (known_array_len, known_object_keys) = self
                    .cur()
                    .lookup_local(name)
                    .map(|l| (l.known_array_len, l.known_object_keys.clone()))
                    .unwrap_or((None, None));
                Ok(ExprMeta {
                    reg,
                    known_array_len,
                    known_object_keys,
                })
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.compile_expr(vm)?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::LBracket => self.compile_array_literal(vm),
            TokenKind::LBrace => self.compile_object_literal(vm),
            TokenKind::Function => {
                self.advance();
                let is_gen = self.consume_if(&TokenKind::Star);
                let name = if let TokenKind::Ident(s, e) = self.peek().kind {
                    self.advance();
                    String::from(self.slice(s, e))
                } else {
                    String::from("<anon>")
                };
                let chunk_idx = self.compile_function_body(name, is_gen, false, None, None, vm)?;
                let dst = self.cur_mut().alloc_reg()?;
                let cidx = self.cur_mut().add_const(VmValue::Func(chunk_idx as u16))?;
                self.cur_mut().emit(FastOp::LoadConst { dst, idx: cidx });
                Ok(ExprMeta {
                    reg: dst,
                    known_array_len: None,
                    known_object_keys: None,
                })
            }
            other => Err(CompileError::UnexpectedToken {
                line: tok.line,
                message: format!("unexpected token in expression: {:?}", other),
            }),
        }
    }

    fn compile_super_expr(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        self.expect(&TokenKind::Super)?;
        let super_name = self.cur().enclosing_super.ok_or_else(|| {
            CompileError::InvalidSyntax {
                line: self.peek().line,
                message: String::from("'super' used outside a derived class"),
            }
        })?;
        let this_reg = self.resolve_variable("this")?;

        // Find the superclass descriptor in the parent scope's classes.
        let parent_scope_idx = self.scopes.len().saturating_sub(2);
        let super_desc = self.scopes[parent_scope_idx]
            .classes
            .iter()
            .find(|c| c.name == super_name)
            .cloned()
            .ok_or_else(|| CompileError::UndefinedVariable(String::from(super_name)))?;

        let target_chunk_idx = if self.consume_if(&TokenKind::Dot) {
            let method = self.expect_ident()?;
            *super_desc
                .methods
                .get(method)
                .ok_or_else(|| CompileError::UndefinedVariable(String::from(method)))?
        } else {
            super_desc
                .constructor_chunk
                .ok_or_else(|| CompileError::UndefinedVariable(String::from("constructor")))?
        };

        self.expect(&TokenKind::LParen)?;
        let mut arg_regs = vec![this_reg];
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            arg_regs.push(self.compile_expr(vm)?.reg);
            if !self.consume_if(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let func_reg = self.cur_mut().alloc_reg()?;
        let fidx = self
            .cur_mut()
            .add_const(VmValue::Func(target_chunk_idx as u16))?;
        self.cur_mut().emit(FastOp::LoadConst {
            dst: func_reg,
            idx: fidx,
        });

        let arg_base = self.cur().next_reg;
        for &ar in &arg_regs {
            let slot = self.cur_mut().alloc_reg()?;
            self.cur_mut().emit(FastOp::Move { dst: slot, src: ar });
        }
        let dst = self.cur_mut().alloc_reg()?;
        self.cur_mut().emit(FastOp::Call {
            dst,
            func: func_reg,
            arg_base,
            argc: arg_regs.len() as u8,
        });
        Ok(ExprMeta {
            reg: dst,
            known_array_len: None,
            known_object_keys: None,
        })
    }

    fn compile_array_literal(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        self.expect(&TokenKind::LBracket)?;
        let dst = self.cur_mut().alloc_reg()?;
        self.cur_mut().emit(FastOp::NewObject { dst });
        let mut out_len = 0usize;
        let mut src_buf = [0u8; 24];
        let mut dst_buf = [0u8; 24];

        while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
            if self.consume_if(&TokenKind::Ellipsis) {
                let spread = self.compile_expr(vm)?;
                let spread_len = spread.known_array_len.unwrap_or(0);
                for i in 0..spread_len {
                    let src_key = vm.intern_key(fmt_usize_stack(i, &mut src_buf));
                    let dst_key = vm.intern_key(fmt_usize_stack(out_len, &mut dst_buf));
                    let tmp = self.cur_mut().alloc_reg()?;
                    let get_ic = self.cur_mut().alloc_ic();
                    let set_ic = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(FastOp::GetPropIc {
                        dst: tmp,
                        obj: spread.reg,
                        key: src_key,
                        ic: get_ic,
                    });
                    self.cur_mut().emit(FastOp::SetPropIc {
                        obj: dst,
                        key: dst_key,
                        val: tmp,
                        ic: set_ic,
                    });
                    out_len += 1;
                }
            } else {
                let elem = self.compile_expr(vm)?;
                let key = vm.intern_key(fmt_usize_stack(out_len, &mut dst_buf));
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(FastOp::SetPropIc {
                    obj: dst,
                    key,
                    val: elem.reg,
                    ic,
                });
                out_len += 1;
            }
            if !self.consume_if(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;

        let len_reg = self.cur_mut().alloc_reg()?;
        let len_idx = self.cur_mut().add_const(VmValue::Int(out_len as i64))?;
        self.cur_mut().emit(FastOp::LoadConst {
            dst: len_reg,
            idx: len_idx,
        });
        let len_key = vm.intern_key("length");
        let len_ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(FastOp::SetPropIc {
            obj: dst,
            key: len_key,
            val: len_reg,
            ic: len_ic,
        });

        Ok(ExprMeta {
            reg: dst,
            known_array_len: Some(out_len),
            known_object_keys: None,
        })
    }

    fn compile_object_literal(&mut self, vm: &mut FastVm) -> Result<ExprMeta<'a>, CompileError> {
        self.expect(&TokenKind::LBrace)?;
        let dst = self.cur_mut().alloc_reg()?;
        self.cur_mut().emit(FastOp::NewObject { dst });
        let mut keys: Vec<&'a str> = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.consume_if(&TokenKind::Ellipsis) {
                let spread = self.compile_expr(vm)?;
                if let Some(spread_keys) = spread.known_object_keys {
                    for k in spread_keys {
                        let key = vm.intern_key(k);
                        let tmp = self.cur_mut().alloc_reg()?;
                        let get_ic = self.cur_mut().alloc_ic();
                        let set_ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(FastOp::GetPropIc {
                            dst: tmp,
                            obj: spread.reg,
                            key,
                            ic: get_ic,
                        });
                        self.cur_mut().emit(FastOp::SetPropIc {
                            obj: dst,
                            key,
                            val: tmp,
                            ic: set_ic,
                        });
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                }
            } else {
                let prop_name: &'a str = match self.advance().kind {
                    TokenKind::Ident(s, e) | TokenKind::StrSlice(s, e) => self.slice(s, e),
                    TokenKind::StrEscaped(idx) => &self.escaped[idx as usize],
                    other => {
                        return Err(CompileError::UnexpectedToken {
                            line: self.peek().line,
                            message: format!("expected object property key, got {:?}", other),
                        });
                    }
                };
                let val_reg = if self.consume_if(&TokenKind::Colon) {
                    self.compile_expr(vm)?.reg
                } else {
                    // Shorthand property: `{ a }`
                    self.resolve_variable(prop_name)?
                };
                let key = vm.intern_key(prop_name);
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(FastOp::SetPropIc {
                    obj: dst,
                    key,
                    val: val_reg,
                    ic,
                });
                if !keys.contains(&prop_name) {
                    keys.push(prop_name);
                }
            }
            if !self.consume_if(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;

        Ok(ExprMeta {
            reg: dst,
            known_array_len: None,
            known_object_keys: Some(keys),
        })
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closure_upvalue_capture_single_and_multi_level_executes_on_fast_vm() {
        let mut vm = FastVm::new();
        let mut compiler = Es2022Compiler::new();
        let src = r#"
            function outer(base) {
                const scale = 10;
                function middle(offset) {
                    function inner(x) {
                        return (base + offset + x) * scale;
                    }
                    return inner;
                }
                return middle;
            }
        "#;
        let program = compiler.compile(src, &mut vm).expect("compile closures");
        assert_eq!(program.nested_chunks.len(), 1);
        let outer = &program.nested_chunks[0];
        assert_eq!(outer.name, "outer");
        assert_eq!(outer.nested_chunks.len(), 1);

        let middle = &outer.nested_chunks[0];
        assert_eq!(middle.name, "middle");
        // middle captures `base` (reg 0) and `scale` (reg 1) directly from outer.
        assert_eq!(middle.upvalues.len(), 2);
        assert!(middle.upvalues.iter().all(|u| u.is_local));

        let inner = &middle.nested_chunks[0];
        assert_eq!(inner.name, "inner");
        // inner captures `base` (non-local via middle), `offset` (local in middle), `scale` (non-local via middle).
        assert_eq!(inner.upvalues.len(), 3);
        assert_eq!(
            inner.upvalues[0],
            UpvalueDesc {
                is_local: false,
                index: 0,
                name: String::from("base"),
            }
        );
        assert_eq!(
            inner.upvalues[1],
            UpvalueDesc {
                is_local: true,
                index: 0,
                name: String::from("offset"),
            }
        );
        assert_eq!(
            inner.upvalues[2],
            UpvalueDesc {
                is_local: false,
                index: 1,
                name: String::from("scale"),
            }
        );

        // Execute `inner(5)` on FastVm with captured upvalues (base=2, offset=3, scale=10).
        let res = inner
            .call_closure(
                &mut vm,
                &[VmValue::Int(5)],
                &[VmValue::Int(2), VmValue::Int(3), VmValue::Int(10)],
            )
            .expect("closure execution on FastVm");
        assert_eq!(res, VmValue::Int(100));
    }

    #[test]
    fn class_extends_super_prototype_chain_and_method_dispatch() {
        let mut vm = FastVm::new();
        let mut compiler = Es2022Compiler::new();
        let src = r#"
            class Animal {
                constructor(name) {
                    this.name = name;
                }
                speak() {
                    return this.name;
                }
                static category() {
                    return "mammal";
                }
            }
            class Dog extends Animal {
                constructor(name, breed) {
                    super(name);
                    this.breed = breed;
                }
                speak() {
                    return super.speak() + ":" + this.breed;
                }
            }
        "#;
        let program = compiler.compile(src, &mut vm).expect("compile classes");
        assert_eq!(program.classes.len(), 2);
        assert!(program.is_subclass_of("Dog", "Animal"));
        assert!(!program.is_subclass_of("Animal", "Dog"));

        // Verify prototype & super method resolution.
        let (owner, _) = program.resolve_super_method("Dog", "speak").unwrap();
        assert_eq!(owner.name, "Animal");
        let (stat_owner, _) = program.resolve_static_method("Dog", "category").unwrap();
        assert_eq!(stat_owner.name, "Animal");

        // Instantiate Dog("Rex", "Husky") and call Dog.prototype.speak() on FastVm.
        let rex = vm.intern_str("Rex");
        let husky = vm.intern_str("Husky");
        let dog = program
            .instantiate_class(&mut vm, "Dog", &[VmValue::Str(rex), VmValue::Str(husky)])
            .expect("instantiate Dog");

        let spoke = program
            .invoke_method(&mut vm, dog, "Dog", "speak", &[])
            .expect("Dog.speak()");
        assert_eq!(vm.resolve_str(spoke.as_str().unwrap()), Some("Rex:Husky"));

        let cat = program
            .invoke_static_method(&mut vm, "Dog", "category", &[])
            .expect("Dog.category()");
        assert_eq!(vm.resolve_str(cat.as_str().unwrap()), Some("mammal"));
    }

    #[test]
    fn destructuring_rest_and_spread_execute_on_fast_vm() {
        let mut vm = FastVm::new();
        let mut compiler = Es2022Compiler::new();
        let src = r#"
            const base = { a: 10, b: 20, c: 30 };
            const merged = { ...base, d: 40 };
            const { a, b: second, missing = 5, ...objRest } = merged;

            const arr1 = [1, 2];
            const arr2 = [...arr1, 3, 4, 5];
            const [first, , third, ...tail] = arr2;

            return a + second + missing + objRest.c + objRest.d + first + third + tail[0] + tail[1] + tail.length;
        "#;
        let program = compiler.compile(src, &mut vm).expect("compile destructuring");
        let fid = program.register_on_vm(&mut vm);
        let result = vm.call(fid, &[]).expect("run destructuring on FastVm");
        // a(10) + second(20) + missing(5) + objRest.c(30) + objRest.d(40)
        // + first(1) + third(3) + tail[0](4) + tail[1](5) + tail.length(2) = 120
        assert_eq!(result, VmValue::Int(120));
    }

    #[test]
    fn try_catch_finally_exception_unwinding() {
        let mut vm = FastVm::new();
        let mut compiler = Es2022Compiler::new();
        let src = r#"
            let out = 0;
            try {
                out = 10;
                throw 32;
                out = 999;
            } catch (e) {
                out = out + e;
            } finally {
                out = out + 100;
            }
            return out;
        "#;
        let program = compiler.compile(src, &mut vm).expect("compile try/catch/finally");
        assert_eq!(program.exception_handlers.len(), 1);
        assert_eq!(program.throw_sites.len(), 1);

        let outcome = execute_chunk_with_exceptions(&mut vm, &program, &[])
            .expect("unwind execution");
        assert_eq!(outcome, ExecOutcome::Returned(VmValue::Int(142)));

        // Uncaught throw returns ExecOutcome::UncaughtThrow.
        let uncaught_src = r#"
            let x = 1;
            throw 77;
            return x;
        "#;
        let uncaught_prog = compiler.compile(uncaught_src, &mut vm).expect("compile throw");
        let uncaught_out = execute_chunk_with_exceptions(&mut vm, &uncaught_prog, &[])
            .expect("uncaught throw");
        assert_eq!(uncaught_out, ExecOutcome::UncaughtThrow(VmValue::Int(77)));
    }

    #[test]
    fn generator_yield_resume_return_and_throw_state_machine() {
        let mut vm = FastVm::new();
        let mut compiler = Es2022Compiler::new();
        let src = r#"
            function* counter(start) {
                const a = yield start;
                const b = yield start + a;
                return b * 2;
            }
        "#;
        let program = compiler.compile(src, &mut vm).expect("compile generator");
        let gen_chunk = program.nested_chunks[0].clone();
        assert!(gen_chunk.is_generator);
        assert_eq!(gen_chunk.yield_sites.len(), 2);

        // 1. Full next(val) resume sequence.
        let mut gen = GeneratorState::new(gen_chunk.clone(), &[VmValue::Int(10)]);
        assert_eq!(gen.status(), GeneratorStatus::SuspendedStart);

        let r1 = gen.next(&mut vm, VmValue::Undefined).unwrap();
        assert_eq!(r1, GeneratorResult { value: VmValue::Int(10), done: false });
        assert_eq!(gen.status(), GeneratorStatus::SuspendedYield);

        let r2 = gen.next(&mut vm, VmValue::Int(5)).unwrap();
        assert_eq!(r2, GeneratorResult { value: VmValue::Int(15), done: false });
        assert_eq!(gen.status(), GeneratorStatus::SuspendedYield);

        let r3 = gen.next(&mut vm, VmValue::Int(21)).unwrap();
        assert_eq!(r3, GeneratorResult { value: VmValue::Int(42), done: true });
        assert_eq!(gen.status(), GeneratorStatus::Completed);

        // Subsequent .next() on Completed generator returns { undefined, done: true }.
        let r4 = gen.next(&mut vm, VmValue::Int(99)).unwrap();
        assert_eq!(r4, GeneratorResult { value: VmValue::Undefined, done: true });

        // 2. Early termination via return_val().
        let mut gen_ret = GeneratorState::new(gen_chunk, &[VmValue::Int(1)]);
        let _ = gen_ret.next(&mut vm, VmValue::Undefined).unwrap();
        let early = gen_ret.r#return(&mut vm, VmValue::Int(777)).unwrap();
        assert_eq!(early, GeneratorResult { value: VmValue::Int(777), done: true });
        assert_eq!(gen_ret.status(), GeneratorStatus::Completed);

        // 3. Exception injection via throw() caught inside generator try/catch.
        let try_gen_src = r#"
            function* safeGen() {
                try {
                    yield 1;
                } catch (e) {
                    yield e + 10;
                }
                return 99;
            }
        "#;
        let try_prog = compiler.compile(try_gen_src, &mut vm).expect("compile try gen");
        let mut gen_throw = GeneratorState::new(try_prog.nested_chunks[0].clone(), &[]);
        assert_eq!(
            gen_throw.next(&mut vm, VmValue::Undefined).unwrap(),
            GeneratorResult { value: VmValue::Int(1), done: false }
        );
        let caught_yield = gen_throw.throw(&mut vm, VmValue::Int(5)).unwrap().unwrap();
        assert_eq!(
            caught_yield,
            GeneratorResult { value: VmValue::Int(15), done: false }
        );
        let fin = gen_throw.next(&mut vm, VmValue::Undefined).unwrap();
        assert_eq!(fin, GeneratorResult { value: VmValue::Int(99), done: true });
        assert_eq!(gen_throw.status(), GeneratorStatus::Completed);
    }
}
