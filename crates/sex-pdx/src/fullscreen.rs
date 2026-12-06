// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! An application requests fullscreen for its own window. Shell identifies the
//! requesting task, sets Display's exclusive surface, and reports actual state.
/// 0x10C/0x10D, the numbers Codex's apps, Stream Tube and the x17 tree already
/// send. The Save/Open picker (`file_chooser`) moved to 0x1A0/0x1A1 so Shell no
/// longer takes a picker question for a full-screen request.
pub const OP_REQUEST: u64 = 0x10C;
/// Shell to Display: selected surface (zero restores the desktop), then two zero words.
pub const DISPLAY_SET: u64 = 0x10D;
/// Shell to application using the ordinary 0x202 input envelope.
pub const STATE_CLASS: u64 = 0x4655_4c4c;

pub fn decode_state(arg0: u64, arg1: u64, class: u64) -> Option<bool> {
    (arg0 <= 1 && arg1 == 0 && class == STATE_CLASS).then_some(arg0 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn state_requires_exact_envelope() {
        assert_eq!(decode_state(1, 0, STATE_CLASS), Some(true));
        assert_eq!(decode_state(0, 0, STATE_CLASS), Some(false));
        for args in [(2, 0, STATE_CLASS), (0, 1, STATE_CLASS), (1, 0, 0)] {
            assert_eq!(decode_state(args.0, args.1, args.2), None);
        }
    }
}
