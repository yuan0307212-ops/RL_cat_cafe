"""A three-shift cafe. Customers order, wait to pay, then leave."""
from dataclasses import dataclass
import gymnasium as gym
from gymnasium import spaces
import numpy as np

DAYS, SHIFTS = 30, 3
SHIFT_NAMES = ("Morning", "Afternoon", "Evening")
STEPS = DAYS * SHIFTS
SCENARIOS = ("normal", "lunch-rush", "checkout-rush")
ARRIVAL_LIMIT = 8
QUEUE_LIMIT = ARRIVAL_LIMIT * SHIFTS
CAPACITY = 36
START_CASH = 75
FEED_CAPACITY = 24
FEED_PACK, FEED_PRICE = 9, 12
MAX_STAFF, HIRE_COST, WAGE = 2, 18, 4
DAILY_OVERHEAD, CLEANING_COST = 10, 2
PRICES = (4, 5, 6, 7, 8)
DEMAND_LABELS = ("Quiet", "Normal", "Busy")
ACCEPTANCE = ((.98, .89, .72, .46, .24), (.99, .96, .87, .72, .52),
              (1., .99, .98, .94, .86))
ACTIONS = ("Small restock", "Normal restock", "Large restock", "Serve customers",
           "Care for cats", "Hold", "Buy cat food", "Hire employee",
           "Release employee", "Split staff duties", "Checkout",
           "Two staff on orders", "Order + cashier", "Cashier + cat care", "Clean the cafe")
SERVE, CARE, HOLD, BUY_FEED, HIRE, RELEASE, SPLIT, CHECKOUT, BOTH_ORDER, ORDER_CASH, CASH_CARE, CLEAN = range(3, len(ACTIONS))
ASSIGNMENTS = {BOTH_ORDER: ("service", "service"), ORDER_CASH: ("service", "checkout"),
               CASH_CARE: ("checkout", "care")}
MANAGER_SERVICE = {SERVE: 3, SPLIT: 2, ORDER_CASH: 1, CASH_CARE: 2}
MANAGER_CHECKOUT = {CHECKOUT: 4, BOTH_ORDER: 2}
SERVICE_PULSES = 4
OBS_SIZE = 23
WEIGHTS = dict(profit=0.12, service=0.55, happiness=4.0 / SHIFTS, stockout=-0.30,
               overspending=-0.07, reviews=2.0, abandoned=-0.60, waiting=-0.12,
               cleanliness=0.65)

@dataclass(frozen=True)
class Ticket:
    id: int
    joined: int
    order_limit: int
    pay_limit: int
    ready: int = -1

@dataclass
class Cat:
    happiness: float = 0.82
    hunger: float = 0.21
    fatigue: float = 0.18

class CafeEnv(gym.Env):
    starting_cash = START_CASH
    starting_stock = 13
    starting_food = 6
    stock_capacity = CAPACITY
    daily_overhead = DAILY_OVERHEAD
    wage = WAGE

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(0, 1, (OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        scenario = options.get("scenario", "normal")
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        self.scenario = scenario
        self.arrivals = self.np_random.integers(0, 5, size=(DAYS, SHIFTS))
        if scenario == "lunch-rush":
            self.arrivals[:, 1] += self.np_random.integers(2, 5, size=DAYS)
        if scenario == "checkout-rush":
            self.arrivals[:, 0] += 2
        self.patience = self.np_random.integers(1, 4, size=(STEPS, ARRIVAL_LIMIT, 2))
        self.needs = self.np_random.uniform(0.015, 0.045, size=(DAYS, SHIFTS, 3, 2))
        self.daily_pricing = bool(options.get("pricing", False))
        self.reputation_feedback = self.daily_pricing and bool(options.get("reputation_feedback", True))
        self.hidden_market = self.reputation_feedback and bool(options.get("hidden_market", True))
        self.lounge_control = self.hidden_market and bool(options.get("lounge_control", True))
        self.lounge_resting = False
        self.rest_days = 0
        self.rest_disappointed = 0
        self.market_change_day = None
        self.recent_rating = 4.0
        self.daily_review_points = 0.0
        self.daily_review_count = 0
        self.day_demand_multiplier = 1.0
        self.day_potential_after_reputation = 0
        self.previous_arrivals, self.previous_day_profit = 0, 0
        self.market_price_sensitivity = 0.0
        self.market_reputation_sensitivity = .15
        self.price = 6
        self.price_pending = self.daily_pricing
        self.today = 0
        if self.daily_pricing:
            self.demand_levels = self.np_random.integers(0, 3, size=DAYS)
            forecast_error = self.np_random.choice([-1, 0, 1], size=DAYS, p=[.19, .62, .19])
            self.forecasts = np.clip(self.demand_levels + forecast_error, 0, 2)
            self.potential = np.clip(self.arrivals + (self.demand_levels - 1)[:, None], 0, ARRIVAL_LIMIT)
            self.acceptance_draws = self.np_random.random((DAYS, SHIFTS, ARRIVAL_LIMIT))
            self.reputation_draws = self.np_random.random((DAYS, SHIFTS))
            if self.hidden_market:
                self.market_price_sensitivity = float(self.np_random.uniform(-.20, .20))
                self.market_reputation_sensitivity = float(self.np_random.uniform(.08, .24))
                if self.lounge_control:
                    self.market_change_day = int(self.np_random.integers(9, 20))
                    direction = 1 if self.market_price_sensitivity < 0 else -1
                    self.market_price_change = direction * float(self.np_random.uniform(.16, .23))
                    self.market_reputation_change = -.06 if self.market_reputation_sensitivity > .16 else .06
            self.arrivals = np.zeros_like(self.potential)
        self.day = self.shift = 0
        self.cash, self.stock, self.feed = self.starting_cash, self.starting_stock, self.starting_food
        self.debt, self.cleanliness, self.cleanliness_sum = 0, .90, 0.0
        self.staff = self.on_duty = 0
        self.orders, self.payments = [], []
        self.lost_orders = self.lost_payments = self.wait_sum = 0
        self.total_cat_visits = 0
        self.satisfaction = 0.75
        self.review_points, self.review_count = 20.0, 5
        self.cats = [Cat() for _ in range(3)]
        self.total_arrivals = self.total_served = self.total_abandoned = 0
        self.total_short = self.total_demand = 0
        self.happiness_sum = self.total_reward = 0.0
        if not self.price_pending:
            self._open_shift()
        return self._obs(), self.metrics()

    def set_price(self, price, *, rest=False):
        if not self.price_pending or self.day >= DAYS or price not in PRICES:
            raise ValueError("Set one supported price before the first shift of each day.")
        if rest and not self.lounge_control:
            raise ValueError("Lounge rest requires the current market mode.")
        self.price = price
        self.lounge_resting = bool(rest)
        self.rest_days += int(rest)
        if self.day == self.market_change_day:
            self.market_price_sensitivity = float(np.clip(
                self.market_price_sensitivity + self.market_price_change, -.24, .24))
            self.market_reputation_sensitivity = float(np.clip(
                self.market_reputation_sensitivity + self.market_reputation_change, .08, .24))
        self.day_opening_profit = self.profit
        level = int(self.demand_levels[self.day])
        premium = (price - PRICES[0]) / (PRICES[-1] - PRICES[0])
        threshold = min(1, max(.05, ACCEPTANCE[level][PRICES.index(price)]
                               - self.market_price_sensitivity * premium))
        self.day_demand_multiplier = self.reputation_multiplier
        expected = self.potential[self.day] * self.day_demand_multiplier
        whole = np.floor(expected).astype(int)
        adjusted = np.minimum(ARRIVAL_LIMIT, whole + (self.reputation_draws[self.day] < expected - whole))
        self.day_potential_after_reputation = int(adjusted.sum())
        pool = np.arange(ARRIVAL_LIMIT)[None, :] < adjusted[:, None]
        self.arrivals[self.day] = np.sum(pool & (self.acceptance_draws[self.day] < threshold), axis=1)
        self.price_pending = False
        self._open_shift()
        return self._obs()

    def _open_shift(self):
        self.today = int(self.arrivals[self.day, self.shift])
        self.total_arrivals += self.today
        for i, (order, pay) in enumerate(self.patience[self.tick, :self.today]):
            self.orders.append(Ticket(self.tick * ARRIVAL_LIMIT + i, self.tick, int(order), int(pay)))
        for cat, (hunger, fatigue) in zip(self.cats, self.needs[self.day, self.shift]):
            cat.hunger = min(1.0, cat.hunger + float(hunger))
            cat.fatigue = min(1.0, cat.fatigue + float(fatigue))

    def averages(self):
        return [sum(getattr(cat, key) for cat in self.cats) / len(self.cats)
                for key in ("happiness", "hunger", "fatigue")]

    @property
    def rating(self):
        return self.review_points / self.review_count

    @property
    def reputation_multiplier(self):
        if not self.reputation_feedback:
            return 1.0
        lower, upper = (.60, 1.24) if self.hidden_market else (.65, 1.15)
        return min(upper, max(lower, 1 + self.market_reputation_sensitivity * (self.recent_rating - 4)))

    @property
    def tick(self):
        return self.day * SHIFTS + self.shift

    @property
    def queue(self):
        return len(self.orders)

    @property
    def checkout(self):
        return len(self.payments)

    def oldest(self, tickets, field):
        return max((self.tick - getattr(ticket, field) for ticket in tickets), default=0)

    def _interaction_cats(self):
        return range(len(self.cats))

    @property
    def profit(self):
        return self.cash - self.debt - self.starting_cash

    def _settle_overhead(self):
        payment = min(self.cash, self.debt)
        self.cash -= payment
        self.debt -= payment
        return payment

    def _obs(self):
        return np.array([self.cash / (self.cash + 100), self.stock / self.stock_capacity,
                         self.today / ARRIVAL_LIMIT, self.queue / QUEUE_LIMIT, self.satisfaction,
                         *self.averages(), self.feed / FEED_CAPACITY,
                         self.staff / MAX_STAFF, self.day / DAYS, self.checkout / QUEUE_LIMIT,
                         self.shift / (SHIFTS - 1), self.rating / 5,
                         self.on_duty / MAX_STAFF,
                         min(2, self.oldest(self.orders, "joined")) / 2,
                         min(2, self.oldest([t for t in self.payments if t.ready <= self.tick], "ready")) / 2,
                         sum(t.ready <= self.tick for t in self.payments) / QUEUE_LIMIT,
                         float(self.scenario == "lunch-rush"), float(self.scenario == "checkout-rush"),
                         self.cleanliness, self.debt / (self.debt + 100),
                         sum(t.id % 3 == 1 for t in self.orders) / QUEUE_LIMIT],
                        dtype=np.float32)

    def metrics(self):
        return dict(total_profit=self.profit,
                    service_rate=self.total_served / max(1, self.total_arrivals),
                    average_pet_happiness=self.happiness_sum / max(1, self.day),
                    stockout_rate=self.total_short / max(1, self.total_demand),
                    cumulative_reward=self.total_reward, store_rating=self.rating,
                    average_wait=self.wait_sum / max(1, self.total_arrivals),
                    unserved_lost=self.lost_orders, unpaid_lost=self.lost_payments,
                    average_cleanliness=self.cleanliness_sum / max(1, min(STEPS, self.tick)),
                    cat_visits=self.total_cat_visits, rest_days=self.rest_days,
                    rest_disappointed=self.rest_disappointed)

    def _serve_in_sequence(self, roles, order_manager, pay_manager, manager_job):
        order_limits = [2 for role in roles if role == "service"]
        pay_limits = [3 for role in roles if role == "checkout"]
        if manager_job == "service":
            order_limits.append(order_manager)
        if manager_job == "checkout":
            pay_limits.append(pay_manager)
        demand = min(self.queue, sum(order_limits))
        ordered, paid, order_events, pay_events = [], [], {}, {}
        for pulse in range(SERVICE_PULSES):
            for station, limit in enumerate(order_limits):
                if pulse >= limit or not self.orders or not self.stock:
                    continue
                ticket = self.orders.pop(0)
                self.stock -= 1
                ordered.append(ticket)
                order_events[ticket.id] = (pulse, station)
                ready = self.tick
                if self.scenario == "checkout-rush" and ticket.id % 2 == 0:
                    ready += SHIFTS - 1 - self.shift
                self.payments.append(Ticket(ticket.id, ticket.joined, ticket.order_limit, ticket.pay_limit, ready))
            for station, limit in enumerate(pay_limits):
                if pulse >= limit:
                    continue
                eligible = next((i for i, ticket in enumerate(self.payments) if ticket.ready <= self.tick), None)
                if eligible is not None:
                    ticket = self.payments.pop(eligible)
                    paid.append(ticket)
                    pay_events[ticket.id] = (pulse, station)
        return demand, ordered, paid, order_events, pay_events

    def _staff_roles(self, action):
        if action in ASSIGNMENTS:
            return list(ASSIGNMENTS[action][:self.on_duty])
        if action == SPLIT:
            return ["care", "checkout"][:self.on_duty]
        if action == CARE:
            return ["service", "checkout"][:self.on_duty]
        if action == SERVE:
            return (["checkout", "service"] if self.checkout else ["service", "checkout"])[:self.on_duty]
        if action == CHECKOUT:
            return (["service", "checkout"] if self.queue else ["checkout", "service"])[:self.on_duty]
        return (["checkout", "service"] if self.checkout else ["service", "checkout"])[:self.on_duty]

    def step(self, action):
        if self.price_pending:
            raise ValueError("Set today's price before operating the cafe.")
        if self.day >= DAYS or not self.action_space.contains(action):
            raise ValueError("Reset after day 30 and choose a valid action.")
        opening_cash, opening_queue, opening_checkout = self.cash, self.queue, self.checkout
        opening_stock = self.stock
        opening_profit = self.profit
        opening_cleanliness = self.cleanliness
        opening_due = sum(t.ready <= self.tick for t in self.payments)
        order_status = {t.id: (self.tick - t.joined, t.order_limit) for t in self.orders}
        payroll = purchase = 0
        overhead = self.daily_overhead if self.shift == 0 else 0
        self.debt += overhead
        overhead_paid = self._settle_overhead()
        if action == RELEASE and self.staff:
            self.staff -= 1
            self.on_duty = min(self.on_duty, self.staff)
        if self.shift == 0:
            self.on_duty = min(self.staff, self.cash // self.wage)
            payroll = self.on_duty * self.wage
        available = self.cash - payroll
        if action == HIRE and self.staff < MAX_STAFF and available >= HIRE_COST + self.wage:
            self.staff += 1
            self.on_duty += 1
            payroll += self.wage
            purchase = HIRE_COST
        elif action < 3:
            amount = min((5, 11, 19)[action], self.stock_capacity - self.stock, available // 2)
            self.stock += amount
            purchase = amount * 2
        elif action == BUY_FEED and available >= FEED_PRICE and self.feed + FEED_PACK <= FEED_CAPACITY:
            self.feed += FEED_PACK
            purchase = FEED_PRICE

        roles = self._staff_roles(action)
        manager_job = {SERVE: "service", CHECKOUT: "checkout", CARE: "care", SPLIT: "service",
                       BOTH_ORDER: "checkout", ORDER_CASH: "service", CASH_CARE: "service"}.get(action)
        order_manager = MANAGER_SERVICE.get(action, 0)
        cleaned = action == CLEAN and available >= CLEANING_COST
        if cleaned:
            purchase = CLEANING_COST
            self.cleanliness = min(1.0, self.cleanliness + .56)
            roles = ["clean", "checkout"][:self.on_duty]
            manager_job = "service" if self.on_duty else "clean"
            order_manager = 2 if self.on_duty else 0
        demand, ordered, paid_tickets, order_events, pay_events = self._serve_in_sequence(
            roles, order_manager, MANAGER_CHECKOUT.get(action, 0), manager_job)
        pay_status = {t.id: (self.tick - t.ready, t.pay_limit) for t in self.payments + paid_tickets}
        served = len(ordered)
        paid = len(paid_tickets)
        interactions = {}
        candidates = [ticket for ticket in ordered if ticket.id % 3 == 1]
        for cat_index, ticket in zip(self._interaction_cats(), candidates if not self.lounge_resting else ()):
            cat = self.cats[cat_index]
            interactions[ticket.id] = cat_index
            cat.happiness = max(0.0, cat.happiness - .09)
            cat.fatigue = min(1.0, cat.fatigue + .12)
        self.total_cat_visits += len(interactions)

        care_slots = 2 * (int(action == CARE) + roles.count("care"))
        cared = sorted(range(len(self.cats)),
                       key=lambda i: self.cats[i].hunger + self.cats[i].fatigue,
                       reverse=True)[:care_slots]
        fed = []
        for i in cared:
            cat = self.cats[i]
            if self.feed:
                self.feed -= 1
                fed.append(i)
                cat.hunger = max(0.0, cat.hunger - 0.68)
                cat.happiness = min(1.0, cat.happiness + 0.36)
            else:
                cat.happiness = min(1.0, cat.happiness + 0.04)
            cat.fatigue = max(0.0, cat.fatigue - 0.58)

        spent = payroll + purchase
        self.cash += self.price * paid - spent
        overhead_paid += self._settle_overhead()
        self.total_served += paid
        shortage = demand - served
        self.total_demand += demand
        self.total_short += shortage
        self.cleanliness = max(0.0, self.cleanliness - .018 - .018 * self.today - .015 * served)
        self.cleanliness_sum += self.cleanliness
        for cat in self.cats:
            cat.happiness = max(0.0, cat.happiness
                                - (0.018 + 0.13 * cat.hunger + 0.09 * cat.fatigue) / SHIFTS)
            if self.lounge_resting:
                cat.happiness = min(1.0, cat.happiness + .044)
                cat.fatigue = max(0.0, cat.fatigue - .12)

        closing = self.shift == SHIFTS - 1
        expired_orders = [t for t in self.orders if closing or self.tick - t.joined + 1 >= t.order_limit]
        expired_payments = [t for t in self.payments if closing or self.tick - t.ready + 1 >= t.pay_limit]
        self.orders = [t for t in self.orders if t not in expired_orders]
        self.payments = [t for t in self.payments if t not in expired_payments]
        missed_service, missed_checkout = len(expired_orders), len(expired_payments)
        self.lost_orders += missed_service
        self.lost_payments += missed_checkout
        abandoned = missed_service + missed_checkout
        self.total_abandoned += abandoned
        waiting = opening_queue - served + sum(t.ready <= self.tick for t in self.payments + expired_payments)
        self.wait_sum += waiting
        happiness = self.averages()[0]
        # Successful checkout contributes 2.5–5 stars depending on comfort and cleanliness.
        disappointed = sum(t.id % 3 == 1 for t in paid_tickets) if self.lounge_resting else 0
        self.rest_disappointed += disappointed
        review_points = paid * (2.5 + happiness + 1.5 * self.cleanliness) + abandoned - .65 * disappointed
        self.review_points += review_points
        self.review_count += paid + abandoned
        self.daily_review_points += review_points
        self.daily_review_count += paid + abandoned
        if paid + abandoned:
            self.satisfaction = 0.85 * self.satisfaction + 0.15 * paid / (paid + abandoned)

        profit = self.profit - opening_profit
        overspend = max(0, purchase - 22) + max(0, spent - 0.45 * opening_cash)
        quantities = dict(profit=profit, service=paid, happiness=happiness, stockout=shortage,
                          overspending=overspend, reviews=paid * (happiness + self.cleanliness) / 8,
                          abandoned=abandoned, waiting=waiting, cleanliness=self.cleanliness)
        components = {key: WEIGHTS[key] * value for key, value in quantities.items()}
        reward = sum(components.values())
        self.total_reward += reward
        info = dict(reward_components=components, served=served, paid=paid,
                    abandoned=abandoned, missed_service=missed_service, shortage=shortage, waiting=waiting,
                    missed_checkout=missed_checkout, opening_queue=opening_queue,
                    opening_checkout=opening_checkout, opening_due=opening_due, waited=self.queue,
                    checkout_waiting=self.checkout, arrivals_today=self.today,
                    ordered_ids=[t.id for t in ordered], paid_ids=[t.id for t in paid_tickets],
                    order_events=order_events, pay_events=pay_events, interactions=interactions,
                    expired_order_ids=[t.id for t in expired_orders],
                    expired_payment_ids=[t.id for t in expired_payments],
                    order_status=order_status, pay_status=pay_status, closing=closing,
                    day=self.day + 1, shift=self.shift, action=int(action), fed=fed, cared=cared,
                    staff_roles=roles, manager_job=manager_job, payroll=payroll,
                    purchase=purchase, revenue=self.price * paid, price=self.price, shift_profit=profit,
                    stock_at_open=opening_stock, stock_after_shift=self.stock, cash_at_open=opening_cash,
                    lounge_resting=self.lounge_resting, rest_disappointed_shift=disappointed,
                    cleaned=cleaned, opening_cleanliness=opening_cleanliness,
                    overhead=overhead, overhead_paid=overhead_paid,
                    demand_multiplier=self.day_demand_multiplier, recent_rating=self.recent_rating)
        if closing:
            if self.daily_pricing:
                self.previous_arrivals = int(self.arrivals[self.day].sum())
                self.previous_day_profit = self.profit - self.day_opening_profit
            if self.daily_review_count:
                today_rating = self.daily_review_points / self.daily_review_count
                weight = .35 * min(1, self.daily_review_count / 5)
                self.recent_rating += weight * (today_rating - self.recent_rating)
            self.daily_review_points = self.daily_review_count = 0
            info.update(recent_rating=self.recent_rating,
                        next_demand_multiplier=self.reputation_multiplier)
            self.happiness_sum += happiness
            self.day += 1
            self.shift = 0
            self.price_pending = self.daily_pricing and self.day < DAYS
        else:
            self.shift += 1
        done = self.day == DAYS
        info.update(self.metrics())
        if not done and not self.price_pending:
            self._open_shift()
        return self._obs(), reward, done, False, info

