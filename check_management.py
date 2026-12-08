"""Regression checks for action wiring, financial ledger and fair simulator reuse."""
import numpy as np
from gymnasium.utils.env_checker import check_env

from environment import CAPACITY, DAYS, HIRE
from management import COSTS, FEATURES, HOLDOUT, DailyPlan, ManagementEnv

def main():
    for version, count in (("V1", 10), ("V2", 30), ("V3", 90)):
        env = ManagementEnv(version)
        check_env(env, skip_render_check=True)
        state, _ = env.reset(seed=72)
        assert len(FEATURES) == len(state)
        combos = {env.decode(i) for i in range(count)}
        assert env.action_space.n == len(combos) == count
        assert all(name not in FEATURES for name in ("market_change_day", "market_price_sensitivity"))
        _, _, _, _, info = env.step(count - 1)
        assert info["daily_profit"] == info["revenue"] - sum(info[key] for key in COSTS)
        assert env.observation_space.contains(env.observation())

    env = ManagementEnv()
    env.reset(seed=2026)
    env.cafe.potential[:] = 0
    cash, stock = env.cafe.cash, env.cafe.stock
    plan = DailyPlan(6, False, 0, 1)
    state = env.begin(plan)
    assert env.cafe.stock == stock and env.pending == 8 and env.cafe.cash == cash - env.order_cost
    assert np.isclose(state[0], env.cafe.cash / (env.cafe.cash + 100))
    try:
        env.cafe.step(HIRE)
        raise AssertionError("Shift hiring remained enabled.")
    except ValueError:
        pass
    for _ in range(3):
        state, _, _, info = env.advance_shift(state)
        assert env.cafe.stock == stock
    assert env.observation()[FEATURES.index("pending_inventory")] > 0
    assert info["total_profit"] == -env.order_cost - env.cafe.daily_overhead - info["holding_cost"]
    env.begin(DailyPlan(6, False, 2, 0))
    assert env.cafe.stock == stock + 8 and env.pending == 0
    _, _, _, shift = env.advance_shift(env.cafe._obs())
    assert shift["payroll"] == 2 * env.cafe.wage and shift["actual_staff"] == 2

    env.reset(seed=21)
    env.cafe.cash = 1
    env.cafe.stock = CAPACITY
    for cat in env.cafe.cats:
        cat.fatigue = 1
    env.begin(DailyPlan(8, False, 2, 2))
    assert env.pending == 0 and env.cafe.staff == 0
    assert env.forced_rest and env.cafe.lounge_resting

    left, right = ManagementEnv("V1"), ManagementEnv("V3")
    options = {"scenario": HOLDOUT}
    left.reset(seed=89, options=options)
    right.reset(seed=89, options=options)
    np.testing.assert_array_equal(left.observation(), right.observation())
    for _ in range(DAYS):
        plan = left.rule_plan()
        assert plan == right.rule_plan()
        a, b = left.run_day(plan), right.run_day(plan)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:4] == b[1:4]
        assert {k: v for k, v in a[-1].items() if k != "management"} == {
            k: v for k, v in b[-1].items() if k != "management"}
    assert left.metrics() == right.metrics()
    assert left.cafe.profit == left.totals["revenue"] - sum(left.totals[key] for key in COSTS)
    print("10/30/90 actions, Gymnasium API, timing, cash limits, welfare, and matched plans verified.")

if __name__ == "__main__":
    main()

