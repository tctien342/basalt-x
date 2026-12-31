"""First-come slot admission among eligible requests, with backfill while the head waits for KV room."""
from __future__ import annotations

import itertools
from collections.abc import Callable, Set

class Waiter:
    __slots__ = ("ticket", "pinned_session", "blocked", "own")

    def __init__(self, ticket: int, pinned_session: str | None, blocked: Callable[[], bool] | None = None, own: bool = False):
        self.ticket, self.own = ticket, own         # own: a call of the server's own, no request of the owner
        self.pinned_session = pinned_session
        self.blocked = blocked


class RoomWaiter:
    """A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count when it last asked."""
    __slots__ = ("arrival", "ends", "own")

    def __init__(self, arrival: int, own: bool = False):
        self.arrival, self.ends, self.own = arrival, None, own


class AdmissionQueue:
    """The oldest eligible request takes the next free slot. All calls are made under the caller's lock."""

    def __init__(self):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()

    def join(self, pinned_session: str | None = None, blocked: Callable[[], bool] | None = None, own: bool = False) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session, blocked, own)
        self.waiters.append(w)
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset()) -> bool:
        """Waiters pinned to a busy session keep their place without blocking free slots, and so do those whose prompt
        waits for a read that gave way. Recheck eligibility as cached prefix lengths change."""
        if not self.waiters:
            return True
        first = next((waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions and
                      not (waiter.blocked and waiter.blocked())), None)
        return first is w

    def asked_for(self) -> bool:
        """Whether a request of the owner waits for a slot that any end may give it, or for KV room."""
        return any(not w.own and w.pinned_session is None for w in self.waiters) or any(not w.own for w in self.room)

    def arrive(self, own: bool = False) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: older requests are served first."""
        return RoomWaiter(next(self._arrivals), own)

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: x.arrival)

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """The head gets the first probe after a slot ends. If it is blocked, each later waiter gets
        one probe per slot-end count, in arrival order."""
        if not self.room:
            return True
        self._room_enter(w)
        head = self.room[0]
        if idle or head.ends != ends:
            return w is head
        return next((p for p in self.room[1:] if p.ends != ends), None) is w

    def room_is_backfill(self, w: RoomWaiter) -> bool:
        return bool(self.room and self.room[0] is not w)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next oldest asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
