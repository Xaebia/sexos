//! Unified zero-dependency effect trait and parameter schema for VOLT.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlGroup {
    Amp,
    Pedal,
    Cabinet,
    Dynamics,
    Eq,
    Modulation,
    Time,
    Space,
    Global,
    Wear,
}

#[derive(Debug, Clone, Copy)]
pub struct ControlSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub group: ControlGroup,
    pub default: f32,
    pub bipolar: bool,
    pub unit: &'static str,
}

impl ControlSpec {
    pub const fn new(
        id: &'static str,
        name: &'static str,
        group: ControlGroup,
        default: f32,
        bipolar: bool,
        unit: &'static str,
    ) -> Self {
        Self {
            id,
            name,
            group,
            default,
            bipolar,
            unit,
        }
    }
}

/// Core real-time stereo effect trait implemented by every VOLT processor.
/// All methods called during `process()` must perform zero heap allocations.
pub trait VoltEffect: Send {
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;
    fn family(&self) -> &'static str;
    fn controls(&self) -> &'static [ControlSpec];
    fn set_control(&mut self, id: &str, norm: f32) -> bool;
    fn get_control(&self, id: &str) -> Option<f32>;
    fn set_sample_rate(&mut self, sr: f32);
    fn reset(&mut self);
    fn process(&mut self, left: &mut [f32], right: &mut [f32]);

    fn latency_samples(&self) -> usize {
        0
    }

    fn bypassed(&self) -> bool {
        false
    }

    fn set_bypassed(&mut self, _bypassed: bool) {}
}
