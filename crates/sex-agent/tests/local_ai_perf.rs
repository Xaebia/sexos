// SPDX-License-Identifier: GPL-3.0-only
//! Parity fuzz tests and `--release` micro-benchmarks for `LocalAiDispatcher`.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use sex_agent::local_ai::{
    AiError, AiJob, AiJobStatus, AiTaskKind, ComputeBackend, ComputeDevice, LocalAiDispatcher,
};

// ---------------------------------------------------------------------------
// Reference oracle: exact copy of the original clone+sort `LocalAiDispatcher`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ReferenceDispatcher {
    devices: BTreeMap<ComputeBackend, ComputeDevice>,
    jobs: BTreeMap<String, AiJob>,
    next_seq: u64,
}

impl Default for ReferenceDispatcher {
    fn default() -> Self {
        let mut d = Self {
            devices: BTreeMap::new(),
            jobs: BTreeMap::new(),
            next_seq: 0,
        };
        d.register_device(ComputeDevice {
            backend: ComputeBackend::CpuFallback,
            name: String::from("SexOS Host CPU (AVX2/NEON)"),
            total_vram_mb: 0,
            reserved_vram_mb: 0,
            used_vram_mb: 0,
            healthy: true,
            temperature_c: 42,
        });
        d
    }
}

impl ReferenceDispatcher {
    fn new() -> Self {
        Self::default()
    }

    fn register_device(&mut self, device: ComputeDevice) {
        self.devices.insert(device.backend, device);
    }

    fn set_device_health(&mut self, backend: ComputeBackend, healthy: bool) {
        if let Some(dev) = self.devices.get_mut(&backend) {
            dev.healthy = healthy;
        }
    }

    fn submit_job(
        &mut self,
        kind: AiTaskKind,
        vram_override_mb: Option<u32>,
        priority: u8,
        allow_cpu_fallback: bool,
        now_ms: u64,
    ) -> String {
        self.next_seq += 1;
        let id = format!("ai-job-{}", self.next_seq);
        let vram_required_mb = vram_override_mb.unwrap_or_else(|| kind.default_vram_mb());
        let job = AiJob {
            id: id.clone(),
            kind,
            vram_required_mb,
            priority,
            allow_cpu_fallback,
            assigned_backend: None,
            status: AiJobStatus::Queued,
            created_ms: now_ms,
            started_ms: None,
            completed_ms: None,
            output_summary: None,
        };
        self.jobs.insert(id.clone(), job);
        id
    }

    fn select_backend(&self, vram_req: u32, allow_cpu: bool) -> Option<ComputeBackend> {
        let order = [
            ComputeBackend::SexGpuNv,
            ComputeBackend::SexCuda,
            ComputeBackend::CpuFallback,
        ];
        for backend in order {
            if backend == ComputeBackend::CpuFallback && !allow_cpu {
                continue;
            }
            if let Some(dev) = self.devices.get(&backend) {
                if dev.can_fit(vram_req) {
                    return Some(backend);
                }
            }
        }
        None
    }

    fn dispatch_next(&mut self, now_ms: u64) -> Option<(String, ComputeBackend)> {
        let mut candidates: Vec<(u8, u64, String, u32, bool)> = self
            .jobs
            .values()
            .filter(|j| j.status == AiJobStatus::Queued)
            .map(|j| {
                (
                    j.priority,
                    u64::MAX - j.created_ms,
                    j.id.clone(),
                    j.vram_required_mb,
                    j.allow_cpu_fallback,
                )
            })
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        for (_, _, job_id, vram_req, allow_cpu) in candidates {
            if let Some(backend) = self.select_backend(vram_req, allow_cpu) {
                if backend != ComputeBackend::CpuFallback {
                    if let Some(dev) = self.devices.get_mut(&backend) {
                        dev.used_vram_mb = dev.used_vram_mb.saturating_add(vram_req);
                    }
                }
                if let Some(job) = self.jobs.get_mut(&job_id) {
                    job.assigned_backend = Some(backend);
                    job.status = AiJobStatus::Dispatched;
                    job.started_ms = Some(now_ms);
                }
                return Some((job_id, backend));
            }
        }
        None
    }

    fn finish_job(
        &mut self,
        job_id: &str,
        succeeded: bool,
        output_summary: impl Into<String>,
        now_ms: u64,
    ) -> Result<(), AiError> {
        let (backend, vram) = {
            let job = self.jobs.get_mut(job_id).ok_or(AiError::JobNotFound)?;
            if job.status != AiJobStatus::Dispatched {
                return Err(AiError::InvalidState);
            }
            job.status = if succeeded {
                AiJobStatus::Completed
            } else {
                AiJobStatus::Failed
            };
            job.completed_ms = Some(now_ms);
            job.output_summary = Some(output_summary.into());
            (job.assigned_backend, job.vram_required_mb)
        };

        if let Some(b) = backend {
            if b != ComputeBackend::CpuFallback {
                if let Some(dev) = self.devices.get_mut(&b) {
                    dev.used_vram_mb = dev.used_vram_mb.saturating_sub(vram);
                }
            }
        }
        Ok(())
    }

    fn device(&self, backend: ComputeBackend) -> Option<&ComputeDevice> {
        self.devices.get(&backend)
    }

    fn job(&self, job_id: &str) -> Option<&AiJob> {
        self.jobs.get(job_id)
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (xorshift64)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_range(&mut self, upper: u64) -> u64 {
        self.next_u64() % upper
    }
}

fn make_task(rng: &mut Rng) -> AiTaskKind {
    match rng.next_range(3) {
        0 => AiTaskKind::WhisperStt {
            model: "whisper-v3".into(),
            audio_ms: (rng.next_range(60_000) + 1) as u32,
            language: Some("en".into()),
        },
        1 => AiTaskKind::ClipEmbedding {
            model: "clip-vit-l14".into(),
            vault_asset_id: format!("gaze:{}", rng.next_range(10_000)),
            dimensions: 512,
        },
        _ => AiTaskKind::LlmCompletion {
            model: "qwen-7b".into(),
            prompt_tokens: 256,
            max_tokens: (rng.next_range(8) * 1024) as u32,
        },
    }
}

fn assert_device_parity(dut: &LocalAiDispatcher, oracle: &ReferenceDispatcher, step: usize) {
    for backend in [
        ComputeBackend::SexGpuNv,
        ComputeBackend::SexCuda,
        ComputeBackend::CpuFallback,
    ] {
        assert_eq!(
            dut.device(backend),
            oracle.device(backend),
            "device mismatch for {backend:?} at step {step}"
        );
    }
}

fn assert_job_parity(dut: &LocalAiDispatcher, oracle: &ReferenceDispatcher, id: &str, step: usize) {
    assert_eq!(
        dut.job(id),
        oracle.job(id),
        "job mismatch for {id} at step {step}"
    );
}

fn run_fuzz_scenario(seed: u64, ops: usize, allow_cpu_toggle: bool, heavy_ties: bool) {
    let mut rng = Rng(seed);
    let mut dut = LocalAiDispatcher::new();
    let mut oracle = ReferenceDispatcher::new();

    let nv = ComputeDevice {
        backend: ComputeBackend::SexGpuNv,
        name: "sexgpu-nv".into(),
        total_vram_mb: 8_192,
        reserved_vram_mb: 1_024,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 50,
    };
    let cuda = ComputeDevice {
        backend: ComputeBackend::SexCuda,
        name: "sex-cuda".into(),
        total_vram_mb: 4_096,
        reserved_vram_mb: 512,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 48,
    };
    dut.register_device(nv.clone());
    oracle.register_device(nv);
    dut.register_device(cuda.clone());
    oracle.register_device(cuda);

    let mut all_ids: Vec<String> = Vec::new();
    let mut dispatched_ids: Vec<String> = Vec::new();
    let mut now_ms: u64 = 1_000;

    for step in 0..ops {
        now_ms = now_ms.saturating_add(rng.next_range(5));
        let action = rng.next_range(100);
        if action < 42 {
            // Submit a job with varied priorities, timestamps, VRAM sizes, and CPU fallback flags.
            let priority = if heavy_ties {
                (rng.next_range(3) * 10) as u8
            } else {
                rng.next_range(256) as u8
            };
            let created_ms = if heavy_ties {
                1_000 + rng.next_range(2)
            } else {
                match rng.next_range(10) {
                    0 => 0,
                    1 => u64::MAX,
                    _ => now_ms,
                }
            };
            let vram = match rng.next_range(12) {
                0 => Some(0),
                1 => Some(u32::MAX),
                2 => Some(7_168), // exact fit on fresh SexGpuNv
                3 => Some(7_169), // 1 MiB over fresh SexGpuNv
                4 => Some(3_584), // exact fit on fresh SexCuda
                5 => Some(4_000),
                6 => None, // default_vram_mb()
                _ => Some((rng.next_range(10_000)) as u32),
            };
            let allow_cpu = rng.next_range(2) == 0;
            let task = make_task(&mut rng);
            let id_d = dut.submit_job(task.clone(), vram, priority, allow_cpu, created_ms);
            let id_o = oracle.submit_job(task, vram, priority, allow_cpu, created_ms);
            assert_eq!(id_d, id_o, "submitted id mismatch at step {step}");
            assert_job_parity(&dut, &oracle, &id_d, step);
            all_ids.push(id_d);
        } else if action < 74 {
            // Dispatch next job.
            let d = dut.dispatch_next(now_ms);
            let o = oracle.dispatch_next(now_ms);
            assert_eq!(d, o, "dispatch_next mismatch at step {step}");
            if let Some((ref id, _)) = d {
                assert_job_parity(&dut, &oracle, id, step);
                dispatched_ids.push(id.clone());
            }
            assert_device_parity(&dut, &oracle, step);
        } else if action < 90 {
            // Finish a job (sometimes invalid: queued, already finished, or missing).
            let target = match rng.next_range(10) {
                0 => String::from("ai-job-nonexistent"),
                1 if !all_ids.is_empty() => all_ids[rng.next_range(all_ids.len() as u64) as usize].clone(),
                _ if !dispatched_ids.is_empty() => {
                    let idx = rng.next_range(dispatched_ids.len() as u64) as usize;
                    dispatched_ids.swap_remove(idx)
                }
                _ => continue,
            };
            let succeeded = rng.next_range(4) != 0;
            let d = dut.finish_job(&target, succeeded, "done", now_ms);
            let o = oracle.finish_job(&target, succeeded, "done", now_ms);
            assert_eq!(d, o, "finish_job mismatch for {target} at step {step}");
            assert_job_parity(&dut, &oracle, &target, step);
            assert_device_parity(&dut, &oracle, step);
        } else if action < 96 {
            // Toggle device health.
            let backend = match rng.next_range(if allow_cpu_toggle { 3 } else { 2 }) {
                0 => ComputeBackend::SexGpuNv,
                1 => ComputeBackend::SexCuda,
                _ => ComputeBackend::CpuFallback,
            };
            let healthy = rng.next_range(3) != 0;
            dut.set_device_health(backend, healthy);
            oracle.set_device_health(backend, healthy);
            assert_device_parity(&dut, &oracle, step);
        } else {
            // Re-register a GPU with adjusted VRAM limits (preserving current used_vram_mb in test).
            let backend = if rng.next_range(2) == 0 {
                ComputeBackend::SexGpuNv
            } else {
                ComputeBackend::SexCuda
            };
            let cur_used = dut.device(backend).map(|d| d.used_vram_mb).unwrap_or(0);
            let total = match rng.next_range(5) {
                0 => 0,
                1 => 2_048,
                2 => 8_192,
                3 => 24_576,
                _ => (rng.next_range(16_384)) as u32,
            };
            let reserved = match rng.next_range(4) {
                0 => 0,
                1 => total.saturating_add(512), // reserved > total edge case
                _ => (rng.next_range(2_048)) as u32,
            };
            let dev = ComputeDevice {
                backend,
                name: format!("dev-{}", backend.as_str()),
                total_vram_mb: total,
                reserved_vram_mb: reserved,
                used_vram_mb: cur_used,
                healthy: rng.next_range(5) != 0,
                temperature_c: 55,
            };
            dut.register_device(dev.clone());
            oracle.register_device(dev);
            assert_device_parity(&dut, &oracle, step);
        }
    }

    // Drain everything remaining that can possibly fit.
    for drain_step in 0..all_ids.len() + 4 {
        let d = dut.dispatch_next(now_ms + drain_step as u64);
        let o = oracle.dispatch_next(now_ms + drain_step as u64);
        assert_eq!(d, o, "drain dispatch mismatch at drain_step {drain_step}");
        if d.is_none() {
            break;
        }
        assert_device_parity(&dut, &oracle, ops + drain_step);
    }

    // Check every job matches identically.
    for id in &all_ids {
        assert_job_parity(&dut, &oracle, id, ops);
    }
}

#[test]
fn oracle_parity_randomized_fuzz() {
    // Scenario 1: standard mixed GPU/CPU
    run_fuzz_scenario(0x5EED_0001_CAFE_BABEu64, 4_000, false, false);
    // Scenario 2: CPU fallback toggled unhealthy/healthy mid-stream
    run_fuzz_scenario(0x5EED_0002_DEAD_BEEFu64, 4_000, true, false);
    // Scenario 3: heavy priority + created_ms ties (exercises "ai-job-10" < "ai-job-2")
    run_fuzz_scenario(0x5EED_0003_1234_5678u64, 3_000, true, true);
    // Scenario 4: another seed with distinct balance
    run_fuzz_scenario(0x5EED_0004_9999_AAAAu64, 3_000, false, true);
}

#[test]
fn edge_cases_vram_and_lifecycle() {
    let mut ai = LocalAiDispatcher::new();
    let mut oracle = ReferenceDispatcher::new();

    // Empty queue
    assert_eq!(ai.dispatch_next(0), None);
    assert_eq!(oracle.dispatch_next(0), None);

    // GPU with 0 available VRAM (reserved > total)
    let tiny_gpu = ComputeDevice {
        backend: ComputeBackend::SexGpuNv,
        name: "tiny".into(),
        total_vram_mb: 512,
        reserved_vram_mb: 1_024,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 40,
    };
    ai.register_device(tiny_gpu.clone());
    oracle.register_device(tiny_gpu);
    assert_eq!(ai.device(ComputeBackend::SexGpuNv).unwrap().available_vram_mb(), 0);

    // 0-VRAM GPU-only job still fits on healthy GPU with 0 available VRAM.
    let task = AiTaskKind::ClipEmbedding {
        model: "clip-tiny".into(),
        vault_asset_id: "gaze:0".into(),
        dimensions: 64,
    };
    let z1 = ai.submit_job(task.clone(), Some(0), 5, false, 10);
    let oz1 = oracle.submit_job(task.clone(), Some(0), 5, false, 10);
    assert_eq!(z1, oz1);

    // u32::MAX GPU-only job must be skipped.
    let huge_gpu = ai.submit_job(task.clone(), Some(u32::MAX), 255, false, 1);
    let ohuge_gpu = oracle.submit_job(task.clone(), Some(u32::MAX), 255, false, 1);
    assert_eq!(huge_gpu, ohuge_gpu);

    // u32::MAX job with CPU fallback fits on CPU.
    let huge_cpu = ai.submit_job(task.clone(), Some(u32::MAX), 200, true, 2);
    let ohuge_cpu = oracle.submit_job(task, Some(u32::MAX), 200, true, 2);
    assert_eq!(huge_cpu, ohuge_cpu);

    // First dispatch: huge_cpu wins over z1 (priority 200 > 5) on CpuFallback.
    assert_eq!(ai.dispatch_next(20), oracle.dispatch_next(20));
    // Second dispatch: z1 fits on SexGpuNv (0 >= 0); huge_gpu skipped.
    assert_eq!(ai.dispatch_next(21), oracle.dispatch_next(21));
    // Third dispatch: only huge_gpu left, cannot fit.
    assert_eq!(ai.dispatch_next(22), None);
    assert_eq!(oracle.dispatch_next(22), None);

    // Lifecycle error checks
    assert_eq!(
        ai.finish_job(&huge_gpu, true, "nope", 23),
        Err(AiError::InvalidState)
    );
    assert_eq!(
        ai.finish_job("ai-job-9999", true, "nope", 23),
        Err(AiError::JobNotFound)
    );
    assert_eq!(ai.finish_job(&z1, true, "ok", 24), Ok(()));
    assert_eq!(
        ai.finish_job(&z1, true, "double", 25),
        Err(AiError::InvalidState)
    );
    assert_eq!(ai.finish_job(&huge_cpu, false, "oom", 26), Ok(()));
    assert_eq!(
        ai.finish_job(&huge_cpu, false, "double-fail", 27),
        Err(AiError::InvalidState)
    );
    assert_eq!(
        ai.device(ComputeBackend::SexGpuNv).unwrap().used_vram_mb,
        0
    );
}

#[test]
fn lexicographic_tie_break_ai_job_10_before_2() {
    let mut ai = LocalAiDispatcher::new();
    let mut oracle = ReferenceDispatcher::new();
    let gpu = ComputeDevice {
        backend: ComputeBackend::SexGpuNv,
        name: "gpu".into(),
        total_vram_mb: 100_000,
        reserved_vram_mb: 0,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 50,
    };
    ai.register_device(gpu.clone());
    oracle.register_device(gpu);

    for _ in 0..25 {
        let task = AiTaskKind::ClipEmbedding {
            model: "clip".into(),
            vault_asset_id: "x".into(),
            dimensions: 512,
        };
        ai.submit_job(task.clone(), Some(100), 7, false, 42);
        oracle.submit_job(task, Some(100), 7, false, 42);
    }

    for i in 0..25 {
        let d = ai.dispatch_next(100 + i);
        let o = oracle.dispatch_next(100 + i);
        assert_eq!(d, o, "tie-break mismatch at index {i}");
    }
    // Verify "ai-job-1", "ai-job-10", "ai-job-11", ..., "ai-job-2" exact order was preserved.
    assert_eq!(ai.job("ai-job-1").unwrap().started_ms, Some(100));
    assert_eq!(ai.job("ai-job-10").unwrap().started_ms, Some(101));
    assert_eq!(ai.job("ai-job-2").unwrap().started_ms, Some(111));
}

#[test]
fn oscillating_vram_distinct_sizes_parity() {
    let mut dut = LocalAiDispatcher::new();
    let mut oracle = ReferenceDispatcher::new();
    let gpu = ComputeDevice {
        backend: ComputeBackend::SexGpuNv,
        name: "gpu".into(),
        total_vram_mb: 4_000,
        reserved_vram_mb: 0,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 50,
    };
    dut.register_device(gpu.clone());
    oracle.register_device(gpu);

    // 200 jobs all size 4000 (same bucket) + 200 jobs spanning 3000..=5000 (distinct sizes)
    for i in 0..200u32 {
        let task = AiTaskKind::ClipEmbedding {
            model: "clip".into(),
            vault_asset_id: "x".into(),
            dimensions: 512,
        };
        dut.submit_job(task.clone(), Some(4_000), (i % 50) as u8, false, i as u64);
        oracle.submit_job(task.clone(), Some(4_000), (i % 50) as u8, false, i as u64);
        let size = 3_000 + i * 10;
        dut.submit_job(task.clone(), Some(size), ((i * 7) % 100) as u8, false, 1000 + i as u64);
        oracle.submit_job(task, Some(size), ((i * 7) % 100) as u8, false, 1000 + i as u64);
    }

    for step in 0..250u64 {
        let d = dut.dispatch_next(2_000 + step);
        let o = oracle.dispatch_next(2_000 + step);
        assert_eq!(d, o, "oscillating dispatch mismatch at step {step}");
        if let Some((id, _)) = d {
            assert_eq!(
                dut.finish_job(&id, true, "ok", 2_001 + step),
                oracle.finish_job(&id, true, "ok", 2_001 + step)
            );
        }
        assert_device_parity(&dut, &oracle, step as usize);
    }
}

// ---------------------------------------------------------------------------
// Release micro-benchmarks (run with `--release -- --ignored --nocapture`)
// ---------------------------------------------------------------------------

fn median_ns(mut samples: Vec<u128>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn bench_submit_and_dispatch(n: usize, mixed_skip: bool, trials: usize) {
    let mut rng = Rng(0xB34C_1234_5678_0000u64 ^ (n as u64) ^ (mixed_skip as u64));
    let mut submit_samples = Vec::with_capacity(trials);
    let mut dispatch_samples = Vec::with_capacity(trials);
    let mut burst_samples = Vec::with_capacity(trials);

    let burst_k = n.min(200);

    let mut jobs_spec = Vec::with_capacity(n);
    for i in 0..n {
        let (vram, prio, allow_cpu) = if mixed_skip {
            if i < (n * 9) / 10 {
                // 90% high-priority un-fittable GPU-only
                (16_000u32, (200 + (rng.next_range(56) as u8)), false)
            } else {
                // 10% low-priority fittable GPU-only
                (512u32, rng.next_range(50) as u8, false)
            }
        } else {
            (512u32, rng.next_range(256) as u8, false)
        };
        let ts = rng.next_range(10_000);
        jobs_spec.push((vram, prio, allow_cpu, ts));
    }

    // Build reusable pre-populated dispatcher for dispatch timing
    let make_disp = || {
        let mut d = LocalAiDispatcher::new();
        d.register_device(ComputeDevice {
            backend: ComputeBackend::SexGpuNv,
            name: "gpu".into(),
            total_vram_mb: if mixed_skip { 8_192 } else { (n as u32) * 1_024 },
            reserved_vram_mb: 0,
            used_vram_mb: 0,
            healthy: true,
            temperature_c: 50,
        });
        d
    };

    let task = AiTaskKind::ClipEmbedding {
        model: "clip-vit-b32".into(),
        vault_asset_id: "gaze:bench".into(),
        dimensions: 512,
    };

    // Warmup
    {
        let mut d = make_disp();
        for &(vram, prio, allow_cpu, ts) in &jobs_spec {
            black_box(d.submit_job(task.clone(), Some(vram), prio, allow_cpu, ts));
        }
        black_box(d.dispatch_next(20_000));
    }

    for _ in 0..trials {
        let mut d = make_disp();
        let t0 = Instant::now();
        for &(vram, prio, allow_cpu, ts) in &jobs_spec {
            black_box(d.submit_job(task.clone(), Some(vram), prio, allow_cpu, ts));
        }
        let dt_submit = t0.elapsed();
        submit_samples.push(dt_submit.as_nanos());

        let t1 = Instant::now();
        let first = black_box(d.dispatch_next(20_000));
        let dt_one = t1.elapsed();
        dispatch_samples.push(dt_one.as_nanos());
        if let Some((id, _)) = first {
            let _ = d.finish_job(&id, true, "ok", 20_001);
        }

        let t2 = Instant::now();
        for k in 0..burst_k {
            if let Some((id, _)) = black_box(d.dispatch_next(20_100 + k as u64)) {
                let _ = d.finish_job(&id, true, "ok", 20_101 + k as u64);
            }
        }
        let dt_burst = t2.elapsed();
        burst_samples.push(dt_burst.as_nanos());
    }

    let label = if mixed_skip { "mixed-skip-90%" } else { "all-vram-fit" };
    let sub_ns = median_ns(submit_samples);
    let one_ns = median_ns(dispatch_samples);
    let burst_ns = median_ns(burst_samples);
    println!(
        "BENCH {:14} N={:5} | submit={:8.1} us ({:6.1} ns/job) | dispatch_1={:8.2} us | dispatch+finish x{:3}={:9.2} us ({:7.2} us/op)",
        label,
        n,
        sub_ns as f64 / 1_000.0,
        sub_ns as f64 / n as f64,
        one_ns as f64 / 1_000.0,
        burst_k,
        burst_ns as f64 / 1_000.0,
        burst_ns as f64 / (burst_k as f64 * 1_000.0),
    );
}

fn bench_oscillating_distinct_vram(n: usize, trials: usize) {
    let mut rng = Rng(0x05C1_0000u64 ^ n as u64);
    let burst_k = n.min(200);
    let mut samples = Vec::with_capacity(trials);
    let task = AiTaskKind::ClipEmbedding {
        model: "clip-vit-b32".into(),
        vault_asset_id: "gaze:osc".into(),
        dimensions: 512,
    };

    let specs: Vec<(u32, u8, u64)> = (0..n)
        .map(|i| {
            // Distinct VRAM sizes spanning 100..=100+n*2; GPU holds 4000
            let vram = 100 + (i as u32) * 2;
            let prio = if vram > 4_000 {
                (180 + rng.next_range(76)) as u8
            } else {
                rng.next_range(180) as u8
            };
            (vram, prio, rng.next_range(10_000))
        })
        .collect();

    for t in 0..=trials {
        let mut d = LocalAiDispatcher::new();
        d.register_device(ComputeDevice {
            backend: ComputeBackend::SexGpuNv,
            name: "gpu".into(),
            total_vram_mb: 4_000,
            reserved_vram_mb: 0,
            used_vram_mb: 0,
            healthy: true,
            temperature_c: 50,
        });
        for &(vram, prio, ts) in &specs {
            d.submit_job(task.clone(), Some(vram), prio, false, ts);
        }
        let t0 = Instant::now();
        for k in 0..burst_k {
            if let Some((id, _)) = black_box(d.dispatch_next(20_000 + k as u64)) {
                let _ = d.finish_job(&id, true, "ok", 20_001 + k as u64);
            }
        }
        let dt = t0.elapsed();
        if t > 0 {
            samples.push(dt.as_nanos());
        }
    }

    let med = median_ns(samples);
    println!(
        "BENCH {:14} N={:5} | osc_distinct x{:3}={:9.2} us ({:7.2} us/op)",
        "osc-distinct",
        n,
        burst_k,
        med as f64 / 1_000.0,
        med as f64 / (burst_k as f64 * 1_000.0),
    );
}

#[test]
#[ignore]
fn bench_dispatch_release() {
    println!(
        "HOST: os={} arch={} (caveat: host macOS arm64 timings, NOT x17 Tiger Lake bare-metal)",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    for &n in &[100usize, 1_000, 10_000] {
        let trials = if n == 10_000 { 5 } else { 9 };
        bench_submit_and_dispatch(n, false, trials);
        bench_submit_and_dispatch(n, true, trials);
        bench_oscillating_distinct_vram(n, trials);
    }
}
