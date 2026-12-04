"""Translate simulation ticket events into persistent on-screen guest routes."""
from dataclasses import dataclass
from environment import ARRIVAL_LIMIT, SHIFTS

@dataclass(frozen=True)
class GuestRoute:
    guest_id: int
    from_queue: str
    from_slot: int
    to_queue: str
    to_slot: int
    ordered: bool
    outcome: str
    seat_slot: int | None

class GuestFlow:
    def __init__(self):
        self.ordering = []
        self.paying = []
        self.routes = []
        self.seats = {}

    def step(self, info):
        index = (info["day"] - 1) * SHIFTS + info["shift"]
        order = self.ordering + list(range(index * ARRIVAL_LIMIT, index * ARRIVAL_LIMIT + info["arrivals_today"]))
        ordered = set(info["ordered_ids"])
        paid = set(info["paid_ids"])
        lost_order = set(info["expired_order_ids"])
        lost_pay = set(info["expired_payment_ids"])
        new_ordering = [guest for guest in order if guest not in ordered | lost_order]
        ready = self.paying + info["ordered_ids"]
        new_paying = [guest for guest in ready if guest not in paid | lost_pay]
        order_slots = {guest: i for i, guest in enumerate(new_ordering)}
        active_seats = self.seats.copy()
        available = iter(slot for slot in range(24) if slot not in active_seats.values())
        for guest in info["ordered_ids"]:
            active_seats[guest] = next(available)
        origins = [(guest, "lobby" if i < len(self.ordering) else "door", i)
                   for i, guest in enumerate(order)]
        origins += [(guest, "seat", self.seats[guest]) for guest in self.paying]
        routes = []
        for guest, origin, start in origins:
            if guest in paid:
                destination, slot, outcome = "door", 0, "paid"
            elif guest in lost_order | lost_pay:
                destination, slot = "door", 0
                outcome = "unpaid" if guest in lost_pay else "unserved"
            elif guest in active_seats:
                destination, slot, outcome = "seat", active_seats[guest], "waiting"
            else:
                destination, slot, outcome = "lobby", order_slots[guest], "waiting"
            routes.append(GuestRoute(guest, origin, start, destination, slot, guest in ordered,
                                     outcome, active_seats.get(guest)))
        assert len(new_ordering) == info["waited"] and len(new_paying) == info["checkout_waiting"]
        self.ordering, self.paying, self.routes = new_ordering, new_paying, routes
        self.seats = {guest: active_seats[guest] for guest in new_paying}

