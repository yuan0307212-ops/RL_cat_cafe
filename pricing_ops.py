"""Shared operations policy for all isolated pricing policies."""
from environment import (BOTH_ORDER, BUY_FEED, CAPACITY, CARE, CASH_CARE, CHECKOUT, CLEAN,
                         DAYS, FEED_CAPACITY, HIRE, MAX_STAFF, ORDER_CASH, QUEUE_LIMIT, SERVE)

def operate(state, *, manage_resources=True, capacity=CAPACITY):
    cash = round(100 * state[0] / (1 - state[0]))
    stock = round(state[1] * capacity)
    staff = round(state[9] * MAX_STAFF)
    queue = round(state[3] * QUEUE_LIMIT)
    due = round(state[17] * QUEUE_LIMIT)
    feed = round(state[8] * FEED_CAPACITY)
    day = round(state[10] * DAYS)
    evening = state[12] == 1
    # Recover sales before opening a new expense when liquidity is tight.
    if due and (evening or cash < 25 or due >= 4):
        return CHECKOUT
    if manage_resources and stock <= 3 and cash >= 2 and (queue or stock == 0):
        return 2 if cash >= 48 and day < 27 else 1 if cash >= 30 and day < 29 else 0
    if manage_resources and staff < 2 and day < 24 and cash >= (40 if staff == 0 else 57) and stock >= 4:
        return HIRE
    if state[20] < .37 and cash >= 17 and staff and due <= 2 and queue <= 4:
        return CLEAN
    if feed <= 2 and cash >= 27 and day < 29 and due <= 2:
        return BUY_FEED
    if state[5] < .76 and feed and queue <= 3 and due <= 2:
        return CASH_CARE if staff >= 2 else CARE
    if staff >= 2 and queue >= 6 and due <= 1 and not evening:
        return BOTH_ORDER
    if due and (not queue or staff == 0):
        return CHECKOUT
    if staff >= 2 and due and queue:
        return ORDER_CASH
    return SERVE

