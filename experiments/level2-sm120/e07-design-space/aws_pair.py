#!/usr/bin/env python3
"""Static pair-gate checks. One frame is one issue opportunity per SM.

Serialize the primer into the same stream as later issues to check its credits.
The separate timing model charges setup and starts with six resident slots.
"""

from collections import defaultdict, deque

SLOTS, REPORT, LIMIT, RESUME = 6, 16, 192, 128


class Reader:
    """Each SM owns an independent FIFO of (logical group, earliest stage frame)."""

    def __init__(self, length, epoch):
        self.length, self.epoch = length, epoch
        self.issued = self.staged = self.observed = 0
        self.pending = deque()
        self.final_sent = self.peer_final = self.held = False
        self.blocked = 0
        self.failed = False

    def receive(self, epoch, count, final):
        if epoch == self.epoch:
            self.observed = max(self.observed, count)
            self.peer_final |= final

    def step(self, frame, stage_ready):
        if self.failed:
            # Discard accepted traffic without publishing false stage progress.
            if self.pending and self.pending[0][1] <= frame and stage_ready:
                self.pending.popleft()
            return None

        # Test capacity before staging. Even the six primer requests pay credit.
        if self.issued < self.length and len(self.pending) < SLOTS:
            lead = self.issued - self.observed
            if self.peer_final or lead <= RESUME:
                self.held = False
            elif lead + 1 > LIMIT:
                self.held = True
            if self.held:
                self.blocked += 1
            else:
                self.pending.append((self.issued, frame + 5))
                self.issued += 1

        # Returns and all local reads of the oldest group may finish under hold.
        progress = False
        if self.pending and self.pending[0][1] <= frame and stage_ready:
            group, _ = self.pending.popleft()
            assert group == self.staged
            self.staged += 1
            progress = self.staged % REPORT == 0
        assert 0 <= self.issued - self.staged == len(self.pending) <= SLOTS
        assert self.issued <= self.length
        if not self.final_sent and (progress or self.staged == self.length):
            self.final_sent = self.staged == self.length
            return self.epoch, self.staged, self.final_sent


def scan(lengths, starts=(0, 0), stalls=(range(0), range(0)), delay=1, trace=None):
    """Assume finite stage stalls and reliable control independent of Key traffic."""
    assert delay >= 1
    pair = [Reader(n, epoch=1) for n in lengths]
    if trace is not None:
        # Start after setup. All primer slots are live before the first stage.
        for i, reader in enumerate(pair):
            reader.issued = min(reader.length, SLOTS)
            reader.pending.extend((g, starts[i]) for g in range(reader.issued))
    mail = defaultdict(list)
    for frame in range(30000):  # Watchdog for the directed tests below.
        for target, message in mail.pop(frame, ()):
            pair[target].receive(*message)
        for i, local in enumerate(pair):
            peer = pair[1 - i]
            assert local.observed <= peer.staged
            assert not local.peer_final or peer.staged == peer.length
            if frame < starts[i]:
                continue
            issued, staged = local.issued, local.staged
            message = local.step(frame, frame not in stalls[i])
            if trace is not None:
                if local.issued != issued:
                    trace[i]["requests"].append(frame)
                if local.staged != staged:
                    trace[i]["compute"].append(frame + 1)
            if message:
                mail[frame + delay].append((1 - i, message))
            # The last observed count is a lower bound on real peer progress.
            if not local.peer_final:
                assert local.issued <= local.observed + LIMIT <= peer.staged + LIMIT
        if all(r.peer_final and r.final_sent for r in pair):
            assert all(r.issued == r.staged == r.length for r in pair)
            return tuple(r.blocked for r in pair)
    raise AssertionError("pair failed to drain")


def check_boundary():
    fast = Reader(512, epoch=2)
    for frame in range(LIMIT + SLOTS):
        fast.step(frame, True)
    assert fast.held and fast.issued == fast.staged == LIMIT
    # A delayed final from an old pair must not open the current gate.
    fast.receive(1, 512, True)
    fast.receive(2, 48, False)
    fast.receive(2, 16, False)
    fast.step(frame + 1, True)
    assert fast.observed == 48 and fast.held and fast.issued == LIMIT
    fast.receive(2, LIMIT - RESUME, False)
    fast.step(frame + 2, True)
    assert fast.issued == LIMIT + 1 and not fast.held


def check_abort():
    pair = [Reader(512, epoch=1) for _ in range(2)]
    for frame in range(SLOTS):
        for r in pair:
            r.step(frame, False)
    # A pair fault has priority over new issues. One return path stays blocked.
    for r in pair:
        r.failed = True
    for frame in range(SLOTS, 2 * SLOTS):
        for i, r in enumerate(pair):
            assert r.step(frame, i == 0) is None
    assert not pair[0].pending and len(pair[1].pending) == SLOTS
    for frame in range(2 * SLOTS, 3 * SLOTS):
        assert pair[1].step(frame, True) is None
    assert all(not r.pending and r.issued == SLOTS and r.staged == 0
               and not r.final_sent for r in pair)


def main():
    check_boundary()
    check_abort()
    for n in (0, 1, 6, 15, 16, 17, 63):
        # The short side cannot reach the resume threshold. Its final must unlock.
        assert scan((512, n), starts=(0, 240))[0] > 0
    assert scan((0, 0)) == (0, 0)
    assert min(scan((512, 512), delay=220)) > 0  # Both held with reports in flight.
    nominal = scan((8192, 8192), starts=(0, 32))
    assert nominal == (0, 0)
    # Stop B's staging, then A's, so the leader reverses in a single scan.
    stressed = scan((1024, 1024), stalls=(range(400, 912), range(32, 288)))
    assert min(stressed) > 0
    print("Pair checks passed. Gate-blocked issue frames per SM, nominal and stressed",
          nominal, stressed)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    main()
