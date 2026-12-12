//! Per-sample exponential one-pole parameter smoothers.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use symp_model::{ParamId, ParamValues, PARAM_COUNT, PARAM_DESCS};

#[derive(Debug, Clone, Copy)]
pub struct Smoother {
    current: f32,
    target: f32,
    coeff: f32,
}

impl Smoother {
    pub fn new(initial: f32, time_ms: f32, sample_rate: f32) -> Self {
        let coeff = Self::calc_coeff(time_ms, sample_rate);
        Self {
            current: initial,
            target: initial,
            coeff,
        }
    }

    #[inline]
    pub fn calc_coeff(time_ms: f32, sample_rate: f32) -> f32 {
        let tau = (time_ms * 0.001 * sample_rate).max(1.0);
        1.0 - (-1.0 / tau).exp()
    }

    #[inline]
    pub fn set_time_ms(&mut self, time_ms: f32, sample_rate: f32) {
        self.coeff = Self::calc_coeff(time_ms, sample_rate);
    }

    #[inline]
    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    #[inline]
    pub fn reset(&mut self, value: f32) {
        self.current = value;
        self.target = value;
    }

    #[inline]
    pub fn next(&mut self) -> f32 {
        self.current += self.coeff * (self.target - self.current);
        self.current
    }

    #[inline]
    pub fn current(&self) -> f32 {
        self.current
    }
}

#[derive(Debug, Clone)]
pub struct ParamBank {
    smoothers: [Smoother; PARAM_COUNT],
}

impl ParamBank {
    pub fn new(initial: &ParamValues, sample_rate: f32) -> Self {
        let mut smoothers = [Smoother::new(0.0, 5.0, sample_rate); PARAM_COUNT];
        for i in 0..PARAM_COUNT {
            smoothers[i] = Smoother::new(
                initial.values[i],
                PARAM_DESCS[i].smooth_ms,
                sample_rate,
            );
        }
        Self { smoothers }
    }

    #[inline]
    pub fn set_target(&mut self, id: ParamId, norm: f32) {
        self.smoothers[id.index()].set_target(norm.clamp(0.0, 1.0));
    }

    #[inline]
    pub fn apply_values(&mut self, vals: &ParamValues) {
        for i in 0..PARAM_COUNT {
            self.smoothers[i].set_target(vals.values[i]);
        }
    }

    #[inline]
    pub fn reset_values(&mut self, vals: &ParamValues) {
        for i in 0..PARAM_COUNT {
            self.smoothers[i].reset(vals.values[i]);
        }
    }

    #[inline]
    pub fn next(&mut self, id: ParamId) -> f32 {
        self.smoothers[id.index()].next()
    }

    #[inline]
    pub fn current(&self, id: ParamId) -> f32 {
        self.smoothers[id.index()].current()
    }
}
