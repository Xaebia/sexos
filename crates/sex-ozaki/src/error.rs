// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
/// Why an Ozaki step refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Bad input or a result outside what the schedule can represent.
    Invalid(&'static str),
    /// An output buffer is shorter than the step needs.
    BufferTooSmall { need: usize, have: usize },
}
