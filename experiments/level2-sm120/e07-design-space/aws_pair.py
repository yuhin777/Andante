#!/usr/bin/env python3
"""Static pair-gate checks. One frame is one issue opportunity per SM.

Serialize the primer into the same stream as later issues to check its credits.
The separate timing model charges setup and starts with the configured resident slots.
"""

from collections import defaultdict, deque

from aws_schedule import RING as SLOTS, ROWS, check_config

REPORT, LIMIT, RESUME = 16, 192, 128


class Reader:
    """Each SM owns an independent FIFO of (logical group, earliest stage frame)."""

    def __init__(self, length, epoch, slots=SLOTS):
        check_config(ROWS, slots)
        self.slots = slots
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

        # Test capacity before staging. Every primer consumes credit.
        if self.issued < self.length and len(self.pending) < self.slots:
            # The peer can be ahead. Compare counts without unsigned subtraction.
            if self.peer_final or self.issued <= self.observed + RESUME:
                self.held = False
            elif self.issued + 1 > self.observed + LIMIT:
                self.held = True
            if self.held:
                self.blocked += 1
            else:
                self.pending.append((self.issued, frame + self.slots - 1))
                self.issued += 1

        # Returns and all local reads of the oldest group may finish under hold.
        progress = False
        if self.pending and self.pending[0][1] <= frame and stage_ready:
            group, _ = self.pending.popleft()
            assert group == self.staged
            self.staged += 1
            progress = self.staged % REPORT == 0
        assert 0 <= self.issued - self.staged == len(self.pending) <= self.slots
        assert self.issued <= self.length
        if not self.final_sent and (progress or self.staged == self.length):
            self.final_sent = self.staged == self.length
            return self.epoch, self.staged, self.final_sent


def scan(lengths, starts=(0, 0), stalls=(range(0), range(0)), delay=1, trace=None, *, slots=SLOTS):
    """Assume finite stage stalls and reliable control independent of Key traffic."""
    assert delay >= 1
    pair = [Reader(n, epoch=1, slots=slots) for n in lengths]
    if trace is not None:
        # Start after setup. All primer slots are live before the first stage.
        for i, reader in enumerate(pair):
            reader.issued = min(reader.length, slots)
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


def check_boundary(slots):
    follower = Reader(512, epoch=2, slots=slots)
    follower.receive(2, REPORT, False)
    follower.step(0, True)
    assert follower.issued == 1 and not follower.held
    fast = Reader(512, epoch=2, slots=slots)
    for frame in range(LIMIT + slots):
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


def check_abort(slots):
    pair = [Reader(512, epoch=1, slots=slots) for _ in range(2)]
    for frame in range(slots):
        for r in pair:
            r.step(frame, False)
    # A pair fault has priority over new issues. One return path stays blocked.
    for r in pair:
        r.failed = True
    for frame in range(slots, 2 * slots):
        for i, r in enumerate(pair):
            assert r.step(frame, i == 0) is None
    assert not pair[0].pending and len(pair[1].pending) == slots
    for frame in range(2 * slots, 3 * slots):
        assert pair[1].step(frame, True) is None
    assert all(not r.pending and r.issued == slots and r.staged == 0
               and not r.final_sent for r in pair)


def main():
    for slots in range(4, SLOTS + 1):
        check_boundary(slots)
        check_abort(slots)
        for n in (0, 1, slots, 15, 16, 17, 63):
            # The 240-frame start injects a scheduling stall beyond the normal starts.
            assert scan((512, n), starts=(0, 240), slots=slots)[0] > 0
        assert scan((0, 0), slots=slots) == (0, 0)
        assert min(scan((512, 512), delay=220, slots=slots)) > 0
        for delay in (0, 32, 128):
            assert scan((8192, 8192), starts=(0, delay), slots=slots) == (0, 0)
        # Stop B's staging, then A's, so the leader reverses in a single scan.
        stressed = scan((1024, 1024), stalls=(range(400, 912), range(32, 288)), slots=slots)
        assert min(stressed) > 0
        print("Active slots and stressed gate-blocked frames per SM", slots, stressed)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    main()
