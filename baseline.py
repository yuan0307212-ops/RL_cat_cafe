import random
from functools import partial
from environment import (BOTH_ORDER, BUY_FEED, CAPACITY, CARE, CASH_CARE, CHECKOUT, CLEAN, DAYS,
                         FEED_CAPACITY, HIRE, MAX_STAFF, ORDER_CASH, QUEUE_LIMIT, SERVE)

class RandomPolicy:
    def __init__(self, actions, seed):
        self.actions = actions
        self.rng = random.Random(seed)

    def __call__(self, state):
        return self.rng.randrange(self.actions)

def rule_based(state, *, adaptive=True):
    cash, stock, _, queue, _, happiness, hunger, fatigue, feed, staff, day, _, shift, _, _, age, pay_age, due, *_ = state
    cash = round(100 * cash / (1 - cash))
    stock, queue, due = (round(stock * CAPACITY), round(queue * QUEUE_LIMIT),
                         round(due * QUEUE_LIMIT))
    feed, staff, day = round(feed * FEED_CAPACITY), round(staff * MAX_STAFF), round(day * DAYS)
    cleanliness = state[20]
    if staff < MAX_STAFF and day < 23 and cash >= (32 if staff == 0 else 43):
        return HIRE
    if stock < 5 and cash >= 13:
        return 2 if cash >= 43 and day < 27 else 1 if cash >= 28 else 0
    if feed < 3 and cash >= 20 and day < 29:
        return BUY_FEED
    if cleanliness < .47 and cash >= 16 and staff and (due <= 3 or cleanliness < .22):
        return CLEAN
    if staff < 2:
        if due >= 2 or (due and not queue):
            return CHECKOUT
        return CARE if not queue and (happiness < .80 or fatigue > .42) else SERVE
    if not adaptive:
        return CARE if feed and (happiness < .78 or hunger > .48) else ORDER_CASH
    if due >= 4 or (pay_age and due >= 3):
        return CHECKOUT
    if queue >= 5 and due <= 2 and (age or shift < 1):
        return BOTH_ORDER
    if feed and (happiness < .85 or hunger > .39) and queue <= 2:
        return CASH_CARE
    return ORDER_CASH

fixed_policy = partial(rule_based, adaptive=False)

