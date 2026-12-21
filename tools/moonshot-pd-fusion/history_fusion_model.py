#!/usr/bin/env python3
"""Host-side differential model for the smallest PD-fusion experiment.

Pair:        spindle (PD 12) -> sexfiles (PD 11), opcode 0x4B (spindle_history)
Operation:   the boot-time history LOAD, exactly as
             apps/spindle/src/history_persistence.rs does it:
               OPEN_LOAD -> STAT -> READ(min(4, remaining))... -> CLOSE
             For the 3,085-byte history the four x17 logs record, that is
               1 + 1 + ceil(3085/4) + 1 = 775 synchronous round trips.

The model ports the *wire* codec verbatim from
crates/sex-pdx/src/spindle_history.rs and the load half of the client and
server state machines.  It is a model, not the real kernel or image.

Two transports run the same client over two independent copies of the same
server:

    BoundaryTransport  (the oracle: a capability-checked request/reply call)
    FusedTransport     (the probe: a direct call behind a route witness)

The tests in test_history_fusion_model.py compare the two transcripts and
also show three ways a naive fusion fails.
"""
from __future__ import annotations

from dataclasses import dataclass

# --- constants, copied from crates/sex-pdx/src/spindle_history.rs ----------
OP = 0x4B
OPEN_SAVE, OPEN_LOAD, WRITE, COMMIT, STAT, READ, CLOSE, ABORT = range(1, 9)
MAX = 4096
HEADER = 24
SEQ_MAX = 0xFFFFFF
INVALID, DENIED, STALE, MISSING, BUSY, CORRUPT = 1, 2, 3, 4, 5, 6
OK, ERROR = 0x53, 0xE3
OWNER = 12  # spindle's fixed BOOT domain id
ERR_CAP_INVALID = 0xFFFF_FFFF_FFFF_FFFC


# --- wire codec: a line-for-line port of spindle_history.rs ----------------
@dataclass(frozen=True)
class Request:
    seq: int
    kind: int
    a: int
    b: int

    def header(self) -> int:
        return self.seq | (self.kind << 24)

    @staticmethod
    def decode(header, a, b):
        seq = header & 0xFF_FFFF
        kind = (header >> 24) & 0xFF
        if header >> 32 != 0 or seq == 0 or not (OPEN_SAVE <= kind <= ABORT):
            return None
        return Request(seq, kind, a, b)


def reply(seq, result):
    """result is (True, value) or (False, error)."""
    ok, value = result
    tag = OK if ok else ERROR
    return (tag << 56) | (seq << 32) | (value & 0xFFFF_FFFF)


def decode_reply(value, seq):
    if ((value >> 32) & 0xFF_FFFF) != seq:
        return None
    tag = value >> 56
    if tag == OK:
        return (True, value & 0xFFFF_FFFF)
    if tag == ERROR:
        return (False, value & 0xFFFF_FFFF)
    return None


def io_word(handle, offset, length):
    return (handle & 0xFFFF_FFFF) | ((offset & 0xFFFF) << 32) | ((length & 0xFFFF) << 48)


def split_io(arg):
    return (arg & 0xFFFF_FFFF, (arg >> 32) & 0xFFFF, (arg >> 48) & 0xFFFF)


def fnv1a(buf):
    h = 0xCBF29CE484222325
    for b in buf:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFF_FFFF_FFFF_FFFF
    return h


def seal(buf, owner, count, total):
    if total < HEADER or total > MAX or len(buf) < total or count > 128:
        return False
    buf[0:4] = b"SHI1"
    buf[4:8] = owner.to_bytes(4, "little")
    buf[8:10] = count.to_bytes(2, "little")
    buf[10:12] = total.to_bytes(2, "little")
    buf[12:24] = b"\0" * 12
    h = fnv1a(buf[:total])
    buf[16:24] = h.to_bytes(8, "little")
    return True


def validate(buf, owner):
    """Returns entry count or raises ValueError with the wire error code."""
    if len(buf) < HEADER or len(buf) > MAX or buf[:4] != b"SHI1" \
            or int.from_bytes(buf[4:8], "little") != owner or buf[12:16] != b"\0" * 4:
        raise ValueError(CORRUPT)
    count = int.from_bytes(buf[8:10], "little")
    total = int.from_bytes(buf[10:12], "little")
    if total != len(buf) or count > 128:
        raise ValueError(CORRUPT)
    h = 0xCBF29CE484222325
    for i, b in enumerate(buf):
        if 16 <= i < 24:
            b = 0
        h = ((h ^ b) * 0x100000001B3) & 0xFFFF_FFFF_FFFF_FFFF
    if h != int.from_bytes(buf[16:24], "little"):
        raise ValueError(CORRUPT)
    off = HEADER
    for _ in range(count):
        if off + 2 > total:
            raise ValueError(CORRUPT)
        n = int.from_bytes(buf[off:off + 2], "little")
        off += 2
        if n == 0 or n > 256 or off + n > total or any(not (32 <= b <= 126) for b in buf[off:off + n]):
            raise ValueError(CORRUPT)
        off += n
    if off != total:
        raise ValueError(CORRUPT)
    return count


def make_history_blob(entries=22, total_bytes=3085, owner=OWNER):
    """A valid SHI1 blob with the cardinally recorded 22 entries / 3,085 bytes.

    The real bytes are not in any log, so the words are synthetic printable
    text of exactly the recorded length.  Only the framing is load-bearing.
    """
    assert entries >= 1
    payload = total_bytes - HEADER - 2 * entries
    assert payload >= entries
    lengths = [payload // entries] * entries
    for i in range(payload % entries):
        lengths[i] += 1
    assert all(1 <= n <= 256 for n in lengths)
    buf = bytearray(total_bytes)
    off = HEADER
    for i, n in enumerate(lengths):
        buf[off:off + 2] = n.to_bytes(2, "little")
        off += 2
        text = (("entry %02d " % i).encode() * (n // 9 + 1))[:n]
        buf[off:off + n] = text
        off += n
    assert off == total_bytes
    assert seal(buf, owner, entries, total_bytes)
    assert validate(buf, owner) == entries
    return bytes(buf)


# --- server: the load path of servers/sexfiles/src/spindle_history.rs -----
class ServerFault(RuntimeError):
    """A fault inside the server handler (injected by the fault test)."""


class PeerFailure(Exception):
    """What the boundary shows the caller when the server died mid-call."""


class Server:
    def __init__(self, blob):
        self.blob = bytearray(blob)
        self.handle = 0
        self.mode = "idle"
        self.len = 0
        self.last_seq = 0
        self.last_reply = None
        self.fault_at = None  # seq at which to raise if fault injection is on

    def handle_request(self, caller, seq, kind, a, b):
        if caller != OWNER:
            return reply(seq, (False, DENIED))
        # The model skips the server's receipt/replay queue (`pending`/`last`)
        # and answers every fresh sequence immediately; it only enforces the
        # monotonic sequence check the client relies on.
        if seq <= self.last_seq:
            return reply(seq, (False, STALE))
        if self.fault_at is not None and seq == self.fault_at:
            raise ServerFault("injected sexfiles fault in 0x4B handler")
        if kind == OPEN_LOAD:
            if a != 0 or b != 0 or self.handle != 0:
                return reply(seq, (False, INVALID if self.handle == 0 else BUSY))
            self.handle, self.mode, self.len = 1, "load", 0
            out = (True, self.handle)
        elif kind == STAT:
            h, off, n = split_io(a)
            if self.mode != "load" or h != self.handle or off != 0 or n != 0 or b != 0:
                return reply(seq, (False, INVALID))
            self.len = len(self.blob)   # server: STAT sets s.len = len as usize
            out = (True, self.len)
        elif kind == READ:
            h, off, n = split_io(a)
            if self.mode != "load" or h != self.handle or n == 0 or n > 4 \
                    or off + n > self.len or b != 0:
                return reply(seq, (False, INVALID))
            word = int.from_bytes(self.blob[off:off + n] + b"\0" * (4 - n), "little")
            out = (True, word)
        elif kind == CLOSE:
            h, off, n = split_io(a)
            if self.mode != "load" or h != self.handle or off != 0 or n != 0 or b != 0:
                return reply(seq, (False, INVALID))
            self.handle, self.mode, self.len = 0, "idle", 0
            out = (True, 0)
        else:
            return reply(seq, (False, INVALID))
        self.last_seq = seq
        self.last_reply = (kind, a, b, seq, reply(seq, out))
        return self.last_reply[4]


class IpcError(Exception):
    pass


class RouteWitness:
    """What a fused stub must still carry: the right to call this route.

    It is a frozen snapshot of the served capability, checked by the stub.
    A route that is absent (or revoked) fails in both transports.
    """

    def __init__(self, valid):
        self.valid = valid


class BoundaryTransport:
    """The oracle: one capability-checked request/reply per call."""

    name = "boundary"

    def __init__(self, server, route_present=True):
        self.server = server
        self.route_present = route_present
        self.calls = 0

    def send(self, req):
        self.calls += 1
        if not self.route_present:
            raise IpcError(ERR_CAP_INVALID)
        try:
            return self.server.handle_request(OWNER, req.seq, req.kind, req.a, req.b)
        except ServerFault:
            # The kernel notices the dead server; the caller survives and the
            # scheduler/service-restart machinery resets the peer.
            raise PeerFailure("peer died mid-call")


class FusedTransport:
    """The probe: the same handler called directly, behind a route witness.

    The witness models the capability check that fusion must not delete.  A
    naive fusion that just calls the handler is `FusedTransport(server,
    RouteWitness(True))` even when the route was never granted -- the
    revoked-route test catches exactly that.
    """

    name = "fused"

    def __init__(self, server, witness):
        self.server = server
        self.witness = witness
        self.calls = 0
        self.kernel_entries = 0

    def send(self, req):
        self.calls += 1
        if not self.witness.valid:
            raise IpcError(ERR_CAP_INVALID)
        return self.server.handle_request(OWNER, req.seq, req.kind, req.a, req.b)


class LoadClient:
    """`history_persistence::Client` restricted to the load sequence.

    Phases and checks are copied from apps/spindle/src/history_persistence.rs
    (Phase::OpenLoad, Stat, Read, CloseLoad and the `receive` arms that move
    between them).
    """

    def __init__(self, expected_len):
        self.phase = "open_load"
        self.seq = 0
        self.awaiting = False
        self.handle = 0
        self.offset = 0
        self.length = expected_len
        self.buf = bytearray()
        self.done = False
        self.error = None
        self.entries = 0
        self.transcript = []  # (seq, kind, a, b, reply)

    def next_request(self):
        assert not self.awaiting and not self.done
        if self.seq == SEQ_MAX:
            raise RuntimeError("seq exhausted")
        self.seq += 1
        if self.phase == "open_load":
            return Request(self.seq, OPEN_LOAD, 0, 0)
        if self.phase == "stat":
            return Request(self.seq, STAT, io_word(self.handle, 0, 0), 0)
        if self.phase == "read":
            n = min(4, self.length - self.offset)
            return Request(self.seq, READ, io_word(self.handle, self.offset, n), 0)
        if self.phase == "close_load":
            return Request(self.seq, CLOSE, io_word(self.handle, 0, 0), 0)
        raise AssertionError(self.phase)

    def receive(self, value):
        self.awaiting = False
        r = decode_reply(value, self.seq)
        if r is None:
            self.error = "bad reply"
            self.done = True
            return
        ok, v = r
        if not ok:
            self.error = v
            self.done = True
            return
        if self.phase == "open_load":
            if v == 0:
                self.error = INVALID
                self.done = True
                return
            self.handle = v
            self.phase = "stat"
        elif self.phase == "stat":
            if v < HEADER or v > MAX:
                self.error = CORRUPT
                self.done = True
                return
            self.length = v
            self.offset = 0
            self.buf = bytearray()
            self.phase = "read"
        elif self.phase == "read":
            n = min(4, self.length - self.offset)
            if n < 4 and (v >> (n * 8)) != 0:
                self.error = CORRUPT
                self.done = True
                return
            self.buf += v.to_bytes(4, "little")[:n]
            self.offset += n
            if self.offset == self.length:
                try:
                    self.entries = validate(self.buf[:self.length], OWNER)
                except ValueError as e:
                    self.error = int(e.args[0])
                    self.done = True
                    return
                self.phase = "close_load"
        elif self.phase == "close_load":
            if v != 0:
                self.error = INVALID
                self.done = True
                return
            self.done = True
        else:
            raise AssertionError(self.phase)

    def run(self, transport):
        while not self.done:
            req = self.next_request()
            try:
                value = transport.send(req)
            except PeerFailure:
                # boundary path: the caller is still alive; it records the
                # failure and its retry state machine decides what to do next.
                self.error = "peer_failed"
                self.done = True
                break
            self.transcript.append((req.seq, req.kind, req.a, req.b, value))
            self.awaiting = True
            self.receive(value)
        return self.transcript


# --- helpers for the costs and the fault-containment gap ----------------
def predicted_load_calls(history_bytes):
    reads = (history_bytes + 3) // 4
    return {"open_load": 1, "stat": 1, "read": reads, "close": 1,
            "total": 2 + reads + 1}


def load_once(transport_factory):
    """Run ONE history load through a transport and return a result record."""
    blob = make_history_blob()
    server = Server(blob)
    transport = transport_factory(server)
    client = LoadClient(len(blob))
    client.run(transport)
    return dict(client=client, transport=transport, server=server, blob=blob)


def run_crash_probe(fused):
    """One READ faults.  Boundary isolates it; a fused direct call does not."""
    blob = make_history_blob()
    server = Server(blob)
    server.fault_at = 3  # the first READ after OPEN_LOAD(1) and STAT(2)
    transport = (FusedTransport(server, RouteWitness(True)) if fused
                 else BoundaryTransport(server, route_present=True))
    client = LoadClient(len(blob))
    caller_alive = True
    try:
        client.run(transport)
    except ServerFault:
        # only the fused direct call carries the server's fault into caller code
        caller_alive = False
    return dict(caller_alive=caller_alive, client_done=client.done,
                client_error=client.error, calls=transport.calls)


if __name__ == "__main__":
    got = load_once(lambda s: BoundaryTransport(s))
    print("boundary: calls=%d entries=%d error=%r" % (
        got["transport"].calls, got["client"].entries, got["client"].error))
    fused = load_once(lambda s: FusedTransport(s, RouteWitness(True)))
    print("fused:    calls=%d entries=%d error=%r" % (
        fused["transport"].calls, fused["client"].entries, fused["client"].error))
    print("transcripts equal:", got["client"].transcript == fused["client"].transcript)
    print("crash: boundary alive=%s fused alive=%s" % (
        run_crash_probe(False)["caller_alive"], run_crash_probe(True)["caller_alive"]))
