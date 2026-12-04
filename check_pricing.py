from environment import ACCEPTANCE, DAYS, HOLD, PRICES, SCENARIOS, SHIFTS, STEPS, CafeEnv
import numpy as np
from pricing import PRICE_FEATURES, PricingEnv, forecast_policy, price_state
from environment import CHECKOUT, SERVE, Ticket

def main():
    for scenario in SCENARIOS:
        low, high = CafeEnv(), CafeEnv()
        for env in (low, high):
            env.reset(seed=2026, options={"scenario": scenario, "pricing": True,
                                         "reputation_feedback": False})
            assert not env.total_arrivals
        for _ in range(DAYS):
            low.set_price(4)
            high.set_price(8)
            assert low.forecasts.tolist() == high.forecasts.tolist()
            assert (low.arrivals[low.day] >= high.arrivals[high.day]).all()
            for env in (low, high):
                for _ in range(SHIFTS):
                    _, _, _, _, event = env.step(HOLD)
                    assert event["revenue"] == event["paid"] * env.price
                assert env.price_pending == (env.day < DAYS)
        assert low.total_arrivals > high.total_arrivals
    assert all(all(a >= b for a, b in zip(row, row[1:])) for row in ACCEPTANCE)
    review, control = CafeEnv(), CafeEnv()
    for env, feedback in [(review, True), (control, False)]:
        env.reset(seed=2026, options={"pricing": True, "reputation_feedback": feedback})
        env.potential[:2] = 4
        env.acceptance_draws[:2] = 0
        env.reputation_draws[:2] = .99
        env.set_price(6)
        for shift in range(SHIFTS):
            assert env.reputation_multiplier == 1
            _, _, _, _, info = env.step(HOLD)
        assert info["recent_rating"] < 4
        assert info["demand_multiplier"] == 1
        env.set_price(6)
    assert review.reputation_multiplier < 1 == control.reputation_multiplier
    assert (review.arrivals[1] < control.arrivals[1]).all()

    improving = CafeEnv()
    improving.reset(seed=17, options={"pricing": True})
    improving.potential[0] = 0
    improving.set_price(6)
    for _ in range(SHIFTS - 1):
        improving.step(HOLD)
    improving.daily_review_count, improving.daily_review_points = 5, 25
    _, _, _, _, info = improving.step(HOLD)
    assert info["recent_rating"] > 4 and info["next_demand_multiplier"] > 1

    insensitive, sensitive = CafeEnv(), CafeEnv()
    for market, response in [(insensitive, -.20), (sensitive, .20)]:
        market.reset(seed=24, options={"pricing": True})
        market.demand_levels[0] = 1
        market.potential[0] = 4
        market.acceptance_draws[0] = .55
        market.market_price_sensitivity = response
    np.testing.assert_array_equal(price_state(insensitive), price_state(sensitive))
    assert price_state(insensitive)[-4:-2].tolist() == [0, 0]
    insensitive.set_price(8)
    sensitive.set_price(8)
    assert insensitive.arrivals[0].sum() > sensitive.arrivals[0].sum()
    env = PricingEnv()
    state = env.reset(2026, "lunch-rush")
    assert len(state) == PRICE_FEATURES
    for day in range(DAYS):
        state, _, done, info = env.step(forecast_policy(state))
        assert done == (day == DAYS - 1) and info["price"] in PRICES
        assert np.isclose(state[-4], info["arrivals"] / 24)
        assert np.isclose(state[-3], env.cafe.previous_day_profit / (abs(env.cafe.previous_day_profit) + 60))
        assert state[-2] == info["rest"]
    assert env.cafe.tick == STEPS

    outcomes = []
    for rest in (False, True):
        lounge = CafeEnv()
        lounge.reset(seed=24, options={"pricing": True})
        lounge.potential[0] = 0
        lounge.set_price(6, rest=rest)
        lounge.orders = [Ticket(100, 0, 3, 3)]
        _, _, _, _, served = lounge.step(SERVE)
        _, _, _, _, paid = lounge.step(CHECKOUT)
        assert bool(served["interactions"]) is not rest
        assert paid["rest_disappointed_shift"] == int(rest)
        outcomes.append((lounge.averages()[0], lounge.rating))
    assert outcomes[1][0] > outcomes[0][0] and outcomes[1][1] < outcomes[0][1]

    market = PricingEnv()
    current = market.reset(24, "lunch-rush")
    previous = market.cafe.market_price_sensitivity
    changes = []
    for day in range(DAYS):
        current, _, _, daily = market.step(forecast_policy(current))
        if daily["market_changed"]:
            assert market.cafe.market_price_sensitivity != previous
            changes.append(day + 1)
        previous = market.cafe.market_price_sensitivity
    assert len(changes) == 1 and 10 <= changes[0] <= 20
    print("Hidden markets, realized history, price response and reputation feedback verified.")

if __name__ == "__main__":
    main()

