// Take a look at the license at the top of the repository in the LICENSE file.
// SexOS: one core's busy share between two refreshes, from its idle cycles (mesh_stats).

pub(crate) struct CpuInner {
    pub(crate) name: String,
    pub(crate) usage: f32,
    pub(crate) idle: u64,
}

impl CpuInner {
    pub(crate) fn cpu_usage(&self) -> f32 {
        self.usage
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn frequency(&self) -> u64 {
        0
    }

    pub(crate) fn vendor_id(&self) -> &str {
        ""
    }

    pub(crate) fn brand(&self) -> &str {
        ""
    }
}
