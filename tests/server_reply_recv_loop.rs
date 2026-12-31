// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host test for the `pending: Option<(u32, u64)>` `pdx_reply_recv`
//! coalescing state machine used by `servers/sexstore` and `servers/collar`.
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Msg {
    caller_pd: u32,
    op: u64,
    arg: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecvEvent {
    Msg(Msg),
    WakeEmpty,
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Reply(u64),
    NoReply,
    EarlyReply(u64),
    MultiReply { first: u64, final_reply: u64 },
}

#[derive(Default)]
struct MockTransport {
    listen_queue: VecDeque<Msg>,
    reply_recv_outcomes: VecDeque<RecvEvent>,
    replies: Vec<(u32, u64)>,
    listen_calls: usize,
    reply_recv_calls: usize,
    plain_reply_calls: usize,
    calls_trace: Vec<&'static str>,
}

impl MockTransport {
    fn syscalls(&self) -> usize {
        self.listen_calls + self.reply_recv_calls + self.plain_reply_calls
    }

    fn ring0_crossings(&self) -> usize {
        // Each syscall instruction incurs 2 Ring-0 crossings (enter + return).
        self.syscalls() * 2
    }

    fn pdx_listen_raw(&mut self, slot: u64) -> Option<Msg> {
        assert_eq!(slot, 0, "servers must always listen on slot 0");
        self.listen_calls += 1;
        self.calls_trace.push("listen");
        self.listen_queue.pop_front()
    }

    fn pdx_reply(&mut self, pd: u32, val: u64) {
        self.plain_reply_calls += 1;
        self.calls_trace.push("reply");
        self.replies.push((pd, val));
    }

    fn pdx_reply_recv(&mut self, pd: u32, val: u64) -> Result<Option<Msg>, ()> {
        self.reply_recv_calls += 1;
        self.calls_trace.push("reply_recv");
        match self.reply_recv_outcomes.pop_front() {
            Some(RecvEvent::Msg(next)) => {
                self.replies.push((pd, val));
                Ok(Some(next))
            }
            Some(RecvEvent::WakeEmpty) => {
                self.replies.push((pd, val));
                Ok(None)
            }
            Some(RecvEvent::Refused) => Err(()),
            None => {
                self.replies.push((pd, val));
                Ok(None)
            }
        }
    }
}

fn recv_next(pending: &mut Option<(u32, u64)>, t: &mut MockTransport) -> Option<Msg> {
    match pending.take() {
        Some((pd, val)) => match t.pdx_reply_recv(pd, val) {
            Ok(Some(msg)) => Some(msg),
            Ok(None) | Err(()) => t.pdx_listen_raw(0),
        },
        None => t.pdx_listen_raw(0),
    }
}

fn run_loop(t: &mut MockTransport, mut handle: impl FnMut(Msg) -> Action) {
    let mut pending: Option<(u32, u64)> = None;
    while let Some(msg) = recv_next(&mut pending, t) {
        match handle(msg) {
            Action::NoReply => {}
            Action::EarlyReply(val) => {
                pending = Some((msg.caller_pd, val));
                continue;
            }
            Action::MultiReply { first, final_reply } => {
                t.pdx_reply(msg.caller_pd, first);
                pending = Some((msg.caller_pd, final_reply));
            }
            Action::Reply(val) => {
                pending = Some((msg.caller_pd, val));
            }
        }
    }
}

#[test]
fn steady_state_burst_uses_two_crossings_per_ipc() {
    let mut t = MockTransport::default();
    let n = 16u64;
    t.listen_queue.push_back(Msg { caller_pd: 3, op: 0xB0, arg: 0 });
    for i in 1..n {
        t.reply_recv_outcomes.push_back(RecvEvent::Msg(Msg {
            caller_pd: 3,
            op: 0xB0,
            arg: i,
        }));
    }
    t.reply_recv_outcomes.push_back(RecvEvent::WakeEmpty);

    run_loop(&mut t, |m| Action::Reply(100 + m.arg));

    let expected: Vec<(u32, u64)> = (0..n).map(|i| (3, 100 + i)).collect();
    assert_eq!(t.replies, expected);
    assert_eq!(t.plain_reply_calls, 0);
    assert_eq!(t.reply_recv_calls, n as usize);
    // Initial listen + final listen after WakeEmpty = 2; all n steady-state replies
    // coalesced into n reply_recv calls (2 * n Ring-0 crossings vs 4 * n before).
    assert_eq!(t.listen_calls, 2);
    assert_eq!(t.reply_recv_calls * 2, (n as usize) * 2);
    assert_eq!(t.ring0_crossings(), ((n as usize) + 2) * 2);
}

#[test]
fn no_reply_branches_leave_pending_empty() {
    let mut t = MockTransport::default();
    t.listen_queue.extend([
        Msg { caller_pd: 0, op: 0xDEAD, arg: 1 }, // OP_APP_EXIT -> NoReply
        Msg { caller_pd: 3, op: 1, arg: 10 },     // normal -> Reply(10)
        Msg { caller_pd: 9, op: 0xFFFF, arg: 3 }, // _ => continue -> NoReply
        Msg { caller_pd: 4, op: 1, arg: 20 },     // normal -> Reply(20)
    ]);
    t.reply_recv_outcomes.extend([
        RecvEvent::Msg(Msg { caller_pd: 9, op: 0xFFFF, arg: 2 }),
        RecvEvent::WakeEmpty,
    ]);

    run_loop(&mut t, |m| match m.op {
        1 => Action::Reply(m.arg),
        _ => Action::NoReply,
    });

    assert_eq!(t.replies, vec![(3, 10), (4, 20)]);
    assert_eq!(
        t.calls_trace,
        vec![
            "listen",     // receives OP_APP_EXIT (no reply)
            "listen",     // receives req 1 (replies 10)
            "reply_recv", // replies 10, receives unknown op arg=2 (no reply)
            "listen",     // receives unknown op arg=3 (no reply)
            "listen",     // receives req 2 (replies 20)
            "reply_recv", // replies 20, wakes empty
            "listen",     // drains empty -> stop
        ]
    );
}

#[test]
fn early_reply_continue_coalesces_without_double_reply() {
    let mut t = MockTransport::default();
    t.listen_queue.push_back(Msg { caller_pd: 7, op: 0xC1, arg: 99 }); // invalid session
    t.reply_recv_outcomes.extend([
        RecvEvent::Msg(Msg { caller_pd: 8, op: 0xC2, arg: 88 }), // invalid session
        RecvEvent::Msg(Msg { caller_pd: 3, op: 0x01, arg: 42 }), // normal op
        RecvEvent::WakeEmpty,
    ]);

    run_loop(&mut t, |m| match m.op {
        0xC1 | 0xC2 => Action::EarlyReply(0xBAD_0000 | m.arg),
        _ => Action::Reply(m.arg),
    });

    assert_eq!(
        t.replies,
        vec![(7, 0xBAD_0000 | 99), (8, 0xBAD_0000 | 88), (3, 42)]
    );
    assert_eq!(t.plain_reply_calls, 0);
    assert_eq!(t.reply_recv_calls, 3);
    assert_eq!(
        t.calls_trace,
        vec!["listen", "reply_recv", "reply_recv", "reply_recv", "listen"]
    );
}

#[test]
fn multi_reply_defers_only_final_reply() {
    let mut t = MockTransport::default();
    t.listen_queue.push_back(Msg { caller_pd: 5, op: 7, arg: 1 });
    t.reply_recv_outcomes.extend([
        RecvEvent::Msg(Msg { caller_pd: 6, op: 1, arg: 2 }),
        RecvEvent::WakeEmpty,
    ]);

    run_loop(&mut t, |m| match m.op {
        7 => Action::MultiReply { first: 11, final_reply: 12 },
        _ => Action::Reply(22),
    });

    assert_eq!(t.replies, vec![(5, 11), (5, 12), (6, 22)]);
    assert_eq!(t.plain_reply_calls, 1);
    assert_eq!(t.reply_recv_calls, 2);
    assert_eq!(
        t.calls_trace,
        vec!["listen", "reply", "reply_recv", "reply_recv", "listen"]
    );
}

#[test]
fn spurious_wake_and_refused_reply_never_double_send() {
    let mut t = MockTransport::default();
    t.listen_queue.extend([
        Msg { caller_pd: 3, op: 1, arg: 10 },
        Msg { caller_pd: 4, op: 1, arg: 20 },
        Msg { caller_pd: 5, op: 1, arg: 30 },
    ]);
    t.reply_recv_outcomes.extend([
        RecvEvent::WakeEmpty, // req 1 reply landed; inbox empty -> listen
        RecvEvent::Refused,   // req 2 reply refused -> do NOT retry, listen
        RecvEvent::WakeEmpty, // req 3 reply landed; inbox empty -> listen
    ]);

    run_loop(&mut t, |m| Action::Reply(m.arg));

    assert_eq!(t.replies, vec![(3, 10), (5, 30)]);
    assert_eq!(t.plain_reply_calls, 0);
    assert_eq!(t.reply_recv_calls, 3);
    assert_eq!(t.listen_calls, 4);
}

#[test]
fn sexstore_and_collar_sources_use_reply_recv_contract() {
    let sexstore = include_str!("../servers/sexstore/src/main.rs");
    let collar = include_str!("../servers/collar/src/main.rs");

    for (name, src) in [("sexstore", sexstore), ("collar", collar)] {
        assert!(
            src.contains("use sex_pdx::ipc_recv::pdx_reply_recv;"),
            "{name} must import sex_pdx::ipc_recv::pdx_reply_recv"
        );
        assert!(
            !src.contains("pdx_reply(") && !src.contains("pdx_reply,"),
            "{name} must not retain unused pdx_reply imports or calls"
        );
        assert!(
            src.contains("let mut pending: Option<(u32, u64)> = None;"),
            "{name} must initialize pending reply state"
        );
        assert!(
            src.contains("pdx_reply_recv(pd, val)"),
            "{name} must coalesce replies via pdx_reply_recv(pd, val)"
        );
        assert!(
            src.contains("Ok(None) | Err(()) => pdx_listen_raw(0),"),
            "{name} must fall back to pdx_listen_raw(0) on Ok(None) or Err(())"
        );
    }

    assert_eq!(
        sexstore.matches("pending = Some(").count(),
        1,
        "sexstore must set pending exactly once at the tail of its dispatch loop"
    );
    assert_eq!(
        collar.matches("pending = Some(").count(),
        3,
        "collar must set pending on taint early-deny, check early-deny, and dispatch tail"
    );
}
