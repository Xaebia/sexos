/// Boot-log progress for one listener peer, across its TCP connections.
pub(super) struct Replay {
    peer: Option<[u8; 17]>,
    confirmed: usize,
    pub(super) start: usize,
    pub(super) header_len: usize,
    pub(super) filled: usize,
    checked_at: u64,
}

impl Replay {
    pub(super) const NEW: Self = Self {
        peer: None,
        confirmed: 0,
        start: 0,
        header_len: 0,
        filled: 0,
        checked_at: 0,
    };

    /// Returns whether this peer previously joined the same running listener.
    pub(super) fn accept(&mut self, peer: Option<[u8; 17]>) -> bool {
        let same_peer = peer.is_some() && self.peer == peer;
        if !same_peer {
            self.confirmed = 0;
        }
        self.peer = peer;
        self.start = self.confirmed;
        self.header_len = 0;
        self.filled = self.start;
        self.checked_at = 0;
        same_peer
    }

    pub(super) fn checkpoint_due(&self, sent: u64, interval: u64) -> bool {
        self.filled > self.confirmed && sent - self.checked_at >= interval
    }

    pub(super) fn checkpoint(&mut self, sent: u64, queued: Option<usize>) {
        self.checked_at = sent;
        if let Some(queued) = queued {
            // SEND replies count bytes accepted by sexnet, including bytes still in
            // its TCP queue. Ignore framing and never advance beyond the boot log.
            let acked = sent.saturating_sub(queued as u64).saturating_sub(self.header_len as u64);
            let offset = self.start.saturating_add(acked as usize).min(self.filled);
            self.confirmed = self.confirmed.max(offset);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Replay;

    #[test]
    fn reconnect_replays_unsent_and_unacknowledged_boot_bytes() {
        let mut replay = Replay::NEW;
        let peer = Some([4; 17]);
        assert!(!replay.accept(peer));
        replay.header_len = 40;
        replay.filled = 24_576;
        assert!(replay.checkpoint_due(16_040, 4_096));
        replay.checkpoint(16_040, Some(2_000));
        assert!(!replay.checkpoint_due(16_040, 4_096));
        assert!(replay.accept(peer));
        assert_eq!(replay.start, 14_000);
        replay.header_len = 90;
        replay.filled = 40_000;
        replay.checkpoint(16_090, Some(410));
        assert!(replay.accept(peer));
        assert_eq!(replay.start, 29_590);
    }

    #[test]
    fn uncertain_delivery_and_framing_do_not_advance_the_cursor() {
        let mut replay = Replay::NEW;
        let peer = Some([4; 17]);
        replay.accept(peer);
        replay.header_len = 40;
        replay.filled = 10_000;
        replay.checkpoint(8_000, None);
        replay.checkpoint(4_000, Some(4_050)); // a prior SEND reply was lost
        replay.checkpoint(4_000, Some(3_980)); // only part of the header was acknowledged
        assert!(replay.accept(peer));
        assert_eq!(replay.start, 0);
        replay.header_len = 90;
        replay.filled = 10_000;
        replay.checkpoint(40_000, Some(0)); // includes scrollback
        assert!(!replay.checkpoint_due(50_000, 4_096));
        assert!(replay.accept(peer));
        assert_eq!(replay.start, 10_000);
        assert!(!replay.accept(Some([6; 17])));
        assert_eq!(replay.start, 0);
        let mut new_listener = Replay::NEW;
        assert!(!new_listener.accept(peer));
    }
}
