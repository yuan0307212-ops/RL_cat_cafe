"""Daily DQN experiment built on the existing shift simulator."""
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from environment import ARRIVAL_LIMIT, DAYS, HIRE, PRICES, RELEASE, SHIFTS, CafeEnv
from pricing import price_state
from pricing_ops import operate

CONFIG = json.loads(Path(__file__).with_name("management_config.json").read_text(encoding="utf-8-sig"))
VERSIONS = ("V1", "V2", "V3")
HOLDOUT = CONFIG["held_out_scenario"]
FEATURES = (
    "forecast_quiet", "forecast_normal", "forecast_busy", "cash", "stock", "staff",
    "debt", "rating", "cat_happiness", "cleanliness", "day", "previous_price",
    "lunch_rush", "checkout_rush", "recent_rating", "previous_arrivals", "previous_profit",
    "previous_rest", "cat_fatigue", "pending_inventory", "previous_revenue",
    "previous_wait", "previous_lost", "previous_service_rate", "cat_hunger", "previous_roster",
)
COSTS = ("payroll", "restock_cost", "holding_cost", "other_cost")
FORECAST_PRICE = (6, 7, 8)
FORBIDDEN = {0, 1, 2, HIRE, RELEASE}

@dataclass(frozen=True)
class DailyPlan:
    price: int
    rest: bool
    staff: int
    order: int

def cases(namespace, seed, count, scenarios):
    rng = np.random.default_rng(seed)
    return [(scenario, namespace * 2**60 + int(rng.integers(2**60)))
            for scenario in scenarios for _ in range(count)]

class ManagedCafe(CafeEnv):
    starting_cash = CONFIG["starting_cash"]
    starting_stock = CONFIG["starting_stock"]
    starting_food = CONFIG["starting_food"]
    stock_capacity = CONFIG["stock_capacity"]
    daily_overhead = CONFIG["daily_overhead"]
    wage = CONFIG["daily_wage"]

    def _interaction_cats(self):
        return [i for i, cat in enumerate(self.cats)
                if cat.happiness - .09 >= CONFIG["welfare_min_happiness"]
                and cat.fatigue + .12 <= CONFIG["welfare_max_fatigue"]]

    def step(self, action):
        if action in FORBIDDEN:
            raise ValueError("Roster and stock belong to the daily plan.")
        return super().step(action)

class ManagementEnv(gym.Env):
    def __init__(self, version="V3"):
        self.version = version.upper()
        if self.version not in VERSIONS:
            raise ValueError(f"Unknown version: {version}")
        self.cafe = ManagedCafe()
        staff_options = range(3) if self.version != "V1" else (None,)
        order_options = range(3) if self.version == "V3" else (None,)
        self.actions = tuple(product(PRICES, (False, True), staff_options, order_options))
        self.action_space = gym.spaces.Discrete(len(self.actions))
        low = np.zeros(len(FEATURES), dtype=np.float32)
        low[FEATURES.index("previous_profit")] = -1
        self.observation_space = gym.spaces.Box(low, np.ones_like(low))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.scenario = (options or {}).get("scenario", "normal")
        scenario = "checkout-rush" if self.scenario == HOLDOUT else self.scenario
        self.cafe.reset(seed=seed, options={"scenario": scenario, "pricing": True})
        if self.scenario == HOLDOUT:
            # Out-of-distribution combined rush. Normal scenario indicators stay neutral.
            potential = self.cafe.potential
            schedule = slice(None, None, CONFIG["held_out_evening_interval"])
            potential[:, 1] = np.minimum(ARRIVAL_LIMIT, potential[:, 1] + CONFIG["held_out_lunch_extra"])
            potential[schedule, 2] = np.minimum(ARRIVAL_LIMIT, potential[schedule, 2] + CONFIG["held_out_evening_extra"])
        self.pending = self.order_cost = self.opening_profit = self.arrived_stock = 0
        self.forced_rest = False
        self.episode_reward = 0.0
        self.plan = None
        self.previous = dict(revenue=0, lost=0, waiting=0, arrivals=0, served=0)
        self.totals = dict.fromkeys(("revenue", "arrivals", "lost", "waiting", "served", "shortages", *COSTS), 0)
        return self.observation(), {}

    def observation(self):
        cafe = self.cafe
        base = price_state(cafe)
        base[4] = cafe.stock / cafe.stock_capacity
        if self.scenario == HOLDOUT:
            base[12:14] = 0
        p = self.previous
        return np.asarray([*base, self.pending / cafe.stock_capacity,
                           p["revenue"] / (p["revenue"] + 80),
                           p["waiting"] / max(1, 2 * SHIFTS * p["arrivals"]),
                           p["lost"] / (ARRIVAL_LIMIT * SHIFTS),
                           p["served"] / max(1, p["arrivals"]), cafe.averages()[1],
                           self.plan.staff / 2 if self.plan else 0], dtype=np.float32)

    def rule_plan(self, *, price=None, rest=None, staff=None, order=None):
        cafe = self.cafe
        forecast = int(cafe.forecasts[cafe.day])
        price = FORECAST_PRICE[forecast] if price is None else price
        if rest is None:
            rest = cafe.averages()[0] < .72 or cafe.averages()[2] > .52
        demand = (5, 9, 13)[forecast] + (6 - price)
        if staff is None:
            available = cafe.cash - cafe.debt - cafe.daily_overhead
            effective_stock = cafe.stock + self.pending
            staff = (2 if available >= 26 and demand >= 8 and effective_stock >= 6 else
                     1 if available >= 9 and demand >= 3 and effective_stock >= 2 else 0)
        if order is None:
            effective_stock = cafe.stock + self.pending
            runway = effective_stock - demand
            order = 0 if cafe.day == DAYS - 1 else 2 if runway <= 2 else 1 if runway <= 10 else 0
        return DailyPlan(price, bool(rest), staff, order)

    def decode(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Invalid daily action.")
        price, rest, staff, order = self.actions[action]
        return self.rule_plan(price=price, rest=rest, staff=staff, order=order)

    def begin(self, plan):
        cafe = self.cafe
        if not cafe.price_pending or cafe.day >= DAYS:
            raise ValueError("A plan may only be set before the morning shift.")
        if (plan.price not in PRICES or plan.staff not in range(len(CONFIG["staff_counts"]))
                or plan.order not in range(len(CONFIG["restock_units"]))):
            raise ValueError("Invalid price, roster or replenishment.")
        self.plan = plan
        self.opening_profit = cafe.profit
        self.arrived_stock = self.pending
        cafe.stock += self.arrived_stock
        budget = max(0, cafe.cash - cafe.debt - cafe.daily_overhead)
        cafe.staff = min(CONFIG["staff_counts"][plan.staff], budget // cafe.wage)
        self.forced_rest = not bool(cafe._interaction_cats())
        cafe.set_price(plan.price, rest=plan.rest or self.forced_rest)
        available = max(0, cafe.cash - cafe.debt - cafe.daily_overhead - cafe.staff * cafe.wage)
        self.pending = min(CONFIG["restock_units"][plan.order], cafe.stock_capacity - cafe.stock,
                           available // CONFIG["unit_cost"])
        self.order_cost = self.pending * CONFIG["unit_cost"]
        cafe.cash -= self.order_cost
        self.realized = dict.fromkeys(("revenue", "arrivals", "lost", "waiting", "served", "shortages", *COSTS), 0)
        self.realized["restock_cost"] = self.order_cost
        return cafe._obs()

    def advance_shift(self, observation):
        cafe = self.cafe
        observation, _, done, _, info = cafe.step(operate(observation, manage_resources=False,
                                                        capacity=cafe.stock_capacity))
        realized = self.realized
        for key, value in (("revenue", info["revenue"]), ("payroll", info["payroll"]),
                           ("other_cost", info["overhead"] + info["purchase"]),
                           ("arrivals", info["arrivals_today"]), ("lost", info["abandoned"]),
                           ("waiting", info["waiting"]), ("served", info["paid"]),
                           ("shortages", info["shortage"])):
            realized[key] += value
        reward = 0.0
        if info["closing"]:
            holding = int(np.ceil(cafe.stock * CONFIG["holding_cost_per_unit"] - 1e-9))
            cafe.debt += holding
            cafe._settle_overhead()
            realized["holding_cost"] = holding
            profit = cafe.profit - self.opening_profit
            if profit != realized["revenue"] - sum(realized[k] for k in COSTS):
                raise RuntimeError("Daily ledger is out of balance.")
            cafe.previous_day_profit = profit
            self.previous = realized.copy()
            for key, value in realized.items():
                self.totals[key] += value
            reward = self.reward(profit, done)
            self.episode_reward += reward
        info.update(management=self.version, planned_staff=self.plan.staff, actual_staff=cafe.on_duty,
                    inventory_decision=self.plan.order, pending_stock=self.pending, arrived_stock=self.arrived_stock,
                    arrivals_day=realized["arrivals"], lost_day=realized["lost"], waiting_day=realized["waiting"],
                    daily_profit=cafe.profit-self.opening_profit, total_profit=cafe.profit,
                    holding_cost=realized["holding_cost"], planned_rest=int(self.plan.rest),
                    forced_rest=int(self.forced_rest), market_changed=int(info["day"] - 1 == cafe.market_change_day),
                    stock=cafe.stock)
        return observation, reward, done, info

    def reward(self, profit, done):
        parameters = CONFIG["reward"]
        cafe = self.cafe
        value = (parameters["profit"] * profit
                 + parameters["daily_happiness"] * (cafe.averages()[0] - parameters["happiness_target"]))
        if done:
            value -= parameters["rating_penalty"] * max(0, parameters["rating_target"] - cafe.rating)
            value -= parameters["happiness_penalty"] * max(0, parameters["happiness_target"]
                                                          - cafe.metrics()["average_pet_happiness"])
        return value

    def run_day(self, plan):
        observation = self.begin(plan)
        for _ in range(SHIFTS):
            observation, reward, done, info = self.advance_shift(observation)
        info.update(self.realized, cat_happiness=self.cafe.averages()[0], rating=self.cafe.rating,
                    daily_reward=reward, forecast=int(self.cafe.forecasts[info["day"]-1]),
                    potential_demand=self.cafe.day_potential_after_reputation)
        return self.observation(), reward, done, False, info

    def step(self, action):
        return self.run_day(self.decode(action))

    def metrics(self):
        cafe = self.cafe
        return dict(cafe.metrics(), **self.totals, cumulative_reward=self.episode_reward,
                    lost_rate=self.totals["lost"]/max(1, self.totals["arrivals"]),
                    inventory_cost=self.totals["restock_cost"] + self.totals["holding_cost"],
                    profitable=int(cafe.profit > 0))

