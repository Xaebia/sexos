//! Real-time telemetry snapshot for VOLT visualizers:
//! - Dual VU & Peak meters (Pulsar VM-COMP)
//! - Scrolling Gain Reduction waveform history (Pulsar VM-COMP)
//! - Pre/Post Oscilloscope (u-he Hive 2)
//! - Dynamic EQ & Sidechain EQ response curves (FabFilter Pro-Q 4 / Blue Cat Triple EQ)
//! - Pre/Post Log-Spectrum FFT bins (Blue Cat FreqAnalyst Pro / Serum 3D Waterfall)

pub const GR_HISTORY_LEN: usize = 256;
pub const SCOPE_LEN: usize = 256;
pub const EQ_CURVE_LEN: usize = 128;
pub const SC_CURVE_LEN: usize = 64;
pub const SPECTRUM_LEN: usize = 128;

#[derive(Debug, Clone)]
pub struct VoltTelemetry {
    pub in_peak_l: f32,
    pub in_peak_r: f32,
    pub out_peak_l: f32,
    pub out_peak_r: f32,
    pub in_rms_l: f32,
    pub in_rms_r: f32,
    pub out_rms_l: f32,
    pub out_rms_r: f32,
    pub gr_db_l: f32,
    pub gr_db_r: f32,
    pub gr_history: [f32; GR_HISTORY_LEN],
    pub gr_write_idx: usize,
    pub scope_pre: [f32; SCOPE_LEN],
    pub scope_post: [f32; SCOPE_LEN],
    pub scope_write_idx: usize,
    pub eq_curve_db: [f32; EQ_CURVE_LEN],
    pub sc_curve_db: [f32; SC_CURVE_LEN],
    pub spectrum_pre_db: [f32; SPECTRUM_LEN],
    pub spectrum_post_db: [f32; SPECTRUM_LEN],
}

impl Default for VoltTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl VoltTelemetry {
    pub fn new() -> Self {
        Self {
            in_peak_l: 0.0,
            in_peak_r: 0.0,
            out_peak_l: 0.0,
            out_peak_r: 0.0,
            in_rms_l: 0.0,
            in_rms_r: 0.0,
            out_rms_l: 0.0,
            out_rms_r: 0.0,
            gr_db_l: 0.0,
            gr_db_r: 0.0,
            gr_history: [0.0; GR_HISTORY_LEN],
            gr_write_idx: 0,
            scope_pre: [0.0; SCOPE_LEN],
            scope_post: [0.0; SCOPE_LEN],
            scope_write_idx: 0,
            eq_curve_db: [0.0; EQ_CURVE_LEN],
            sc_curve_db: [0.0; SC_CURVE_LEN],
            spectrum_pre_db: [-120.0; SPECTRUM_LEN],
            spectrum_post_db: [-120.0; SPECTRUM_LEN],
        }
    }

    pub fn push_gr(&mut self, gr_l: f32, gr_r: f32) {
        self.gr_db_l = gr_l;
        self.gr_db_r = gr_r;
        let avg = 0.5 * (gr_l + gr_r);
        self.gr_history[self.gr_write_idx] = avg;
        self.gr_write_idx = (self.gr_write_idx + 1) % GR_HISTORY_LEN;
    }

    pub fn update_io_meters(&mut self, in_l: &[f32], in_r: &[f32], out_l: &[f32], out_r: &[f32]) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if n == 0 {
            return;
        }
        let mut ip_l = 0.0_f32;
        let mut ip_r = 0.0_f32;
        let mut op_l = 0.0_f32;
        let mut op_r = 0.0_f32;
        let mut is_l = 0.0_f32;
        let mut is_r = 0.0_f32;
        let mut os_l = 0.0_f32;
        let mut os_r = 0.0_f32;

        for i in 0..n {
            let il = in_l[i];
            let ir = in_r[i];
            let ol = out_l[i];
            let or = out_r[i];
            ip_l = ip_l.max(il.abs());
            ip_r = ip_r.max(ir.abs());
            op_l = op_l.max(ol.abs());
            op_r = op_r.max(or.abs());
            is_l += il * il;
            is_r += ir * ir;
            os_l += ol * ol;
            os_r += or * or;

            let idx = self.scope_write_idx;
            self.scope_pre[idx] = 0.5 * (il + ir);
            self.scope_post[idx] = 0.5 * (ol + or);
            self.scope_write_idx = (idx + 1) % SCOPE_LEN;
        }
        let inv_n = 1.0 / n as f32;
        let decay = 0.82;
        self.in_peak_l = ip_l.max(self.in_peak_l * decay);
        self.in_peak_r = ip_r.max(self.in_peak_r * decay);
        self.out_peak_l = op_l.max(self.out_peak_l * decay);
        self.out_peak_r = op_r.max(self.out_peak_r * decay);
        self.in_rms_l = (is_l * inv_n).sqrt();
        self.in_rms_r = (is_r * inv_n).sqrt();
        self.out_rms_l = (os_l * inv_n).sqrt();
        self.out_rms_r = (os_r * inv_n).sqrt();
    }
}
