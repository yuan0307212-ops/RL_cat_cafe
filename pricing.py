"""Daily pricing environment and policies. All price policies share one operations rule."""
import numpy as np
from pricing_ops import operate
from environment import ARRIVAL_LIMIT, CAPACITY, DAYS, MAX_STAFF, PRICES, SCENARIOS, SHIFTS, CafeEnv

PRICE_FEATURES = 19
HIDDEN_PRICE_FEATURES = 17
LEGACY_PRICE_FEATURES = 14
FIXED_MARKET_FEATURES = 15
RATING_TARGET = 3.0
HAPPINESS_TARGET = .75
JOINT_ACTIONS = 2 * len(PRICES)

def decision(action):
    if not 0 <= action < JOINT_ACTIONS:
        raise ValueError("Daily action out of range.")
    return PRICES[action % len(PRICES)], action >= len(PRICES)

def rest_action(state, price_action):
    # One public rule shared by both baseline price policies.
    rest = len(state) == PRICE_FEATURES and (state[8] < .72 or state[-1] > .52)
    return price_action + (len(PRICES) if rest else 0)

def price_label(action):
    price, rest = decision(action)
    return f"${price} / {'Cat rest' if rest else 'Cat visits open'}"

def price_state(env):
    forecast = int(env.forecasts[env.day]) if env.day < DAYS else 0
    features = [*(float(forecast == i) for i in range(3)),
                     env.cash / (env.cash + 100), env.stock / CAPACITY,
                     env.staff / MAX_STAFF, env.debt / (env.debt + 100),
                     env.rating / 5, env.averages()[0], env.cleanliness,
                     env.day / DAYS, PRICES.index(env.price) / (len(PRICES) - 1),
                     float(env.scenario == SCENARIOS[1]), float(env.scenario == SCENARIOS[2])]
    if env.reputation_feedback:
        features.append(env.recent_rating / 5)
    if env.hidden_market:
        features.extend([env.previous_arrivals / (ARRIVAL_LIMIT * SHIFTS),
                         env.previous_day_profit / (abs(env.previous_day_profit) + 60)])
    if env.lounge_control:
        features.extend([float(env.lounge_resting), env.averages()[2]])
    return np.array(features, dtype=np.float32)

def forecast_policy(state):
    forecast = int(state[:3].argmax())
    return rest_action(state, (2, 3, 4)[forecast])

class PricingEnv:
    def __init__(self, reputation_feedback=True, hidden_market=True, lounge_control=True):
        self.cafe = CafeEnv()
        self.reputation_feedback = reputation_feedback
        self.hidden_market = hidden_market
        self.lounge_control = lounge_control

    def reset(self, seed, scenario):
        self.cafe.reset(seed=seed, options={"scenario": scenario, "pricing": True,
                                          "reputation_feedback": self.reputation_feedback,
                                          "hidden_market": self.hidden_market,
                                          "lounge_control": self.lounge_control})
        return price_state(self.cafe)

    def step(self, action):
        env = self.cafe
        opening_profit = env.profit
        forecast = int(env.forecasts[env.day])
        day = env.day
        opening_reputation = env.recent_rating
        price, rest = decision(action)
        observation = env.set_price(price, rest=rest)
        complaints_before = env.rest_disappointed
        lost_before = env.total_abandoned
        for _ in range(SHIFTS):
            observation, _, done, _, _ = env.step(operate(observation))
        # Profit stays the main objective. Apply quality penalties at the end of the episode.
        reward = float(env.profit - opening_profit)
        if env.lounge_control:
            reward += 4 * (env.averages()[0] - HAPPINESS_TARGET)
        if done:
            reward -= 25 * max(0, RATING_TARGET - env.rating)
            reward -= 80 * max(0, HAPPINESS_TARGET - env.metrics()["average_pet_happiness"])
        return price_state(env), reward, done, {
            "price": price, "forecast": forecast, "rest": int(rest),
            "daily_profit": env.profit - opening_profit, "cumulative_profit": env.profit,
            "cat_happiness": env.averages()[0], "rating": env.rating,
            "complaints": env.rest_disappointed - complaints_before,
            "abandoned": env.total_abandoned - lost_before,
            "market_changed": int(day == env.market_change_day),
            "arrivals": int(env.arrivals[day].sum()), "recent_rating_open": opening_reputation,
            "potential_before": int(env.potential[day].sum()),
            "potential_after": env.day_potential_after_reputation,
            "recent_rating_close": env.recent_rating, "demand_multiplier": env.day_demand_multiplier,
            "next_demand_multiplier": env.reputation_multiplier,
        }

