import numpy as np
from gymnasium.utils.env_checker import check_env
from environment import (ACTIONS, BOTH_ORDER, CHECKOUT, CLEAN, CLEANING_COST, DAILY_OVERHEAD,
                         HOLD, ORDER_CASH, SCENARIOS, SERVE, SHIFTS, STEPS, CafeEnv, Ticket)
from guest_flow import GuestFlow

def main():
    env = CafeEnv()
    check_env(env, skip_render_check=True)
    for scenario in SCENARIOS:
        for action in range(len(ACTIONS)):
            env.reset(seed=17, options={"scenario": scenario})
            flow = GuestFlow()
            paid = lost = arrivals = 0
            for i in range(STEPS):
                previous_seats = flow.seats.copy()
                obs, reward, done, truncated, info = env.step(action)
                flow.step(info)
                assert len({route.guest_id for route in flow.routes}) == len(flow.routes)
                slots = [route.seat_slot for route in flow.routes if route.seat_slot is not None]
                assert len(slots) == len(set(slots))
                assert all(previous_seats.get(guest, slot) == slot for guest, slot in flow.seats.items())
                for events in (info["order_events"], info["pay_events"]):
                    assert len(events.values()) == len(set(events.values()))
                assert env.observation_space.contains(obs)
                assert np.isclose(reward, sum(info["reward_components"].values()))
                assert done == (i == STEPS - 1) and not truncated
                assert 1 <= env.rating <= 5 and env.cash >= 0
                paid += info["paid"]
                lost += info["abandoned"]
                arrivals += info["arrivals_today"]
                if i % SHIFTS == SHIFTS - 1:
                    assert arrivals == paid + lost

    env.reset(seed=17)
    env.orders = [Ticket(100, 0, 1, 1), Ticket(101, 0, 2, 1)]
    env.payments = [Ticket(102, 0, 2, 1, 0)]
    _, _, _, _, expired = env.step(HOLD)
    assert not expired["closing"] and expired["expired_order_ids"] == [100]
    assert expired["expired_payment_ids"] == [102] and env.rating < 4

    env.reset(seed=17, options={"scenario": "checkout-rush"})
    env.orders = [Ticket(100, 0, 3, 3), Ticket(101, 0, 3, 3)]
    _, _, _, _, served = env.step(SERVE)
    assert served["served"] == 2 and served["paid"] == 0
    _, _, _, _, afternoon = env.step(CHECKOUT)
    assert afternoon["paid_ids"] == [101] and afternoon["revenue"] == 6
    _, _, _, _, evening = env.step(CHECKOUT)
    assert evening["paid_ids"] == [100]

    env.reset(seed=17)
    env.staff = 2
    _, _, _, _, first = env.step(BOTH_ORDER)
    _, _, _, _, second = env.step(ORDER_CASH)
    assert first["staff_roles"] == ["service", "service"]
    assert first["manager_job"] == "checkout" and first["payroll"] == 8
    assert second["staff_roles"] == ["service", "checkout"] and second["payroll"] == 0

    def contested_shift(action):
        env.reset(seed=17)
        env.staff = 2
        env.orders = [Ticket(100 + i, 0, 3, 3) for i in range(5)]
        return env.step(action)[4]

    order_heavy, balanced = contested_shift(BOTH_ORDER), contested_shift(ORDER_CASH)
    assert (order_heavy["served"], order_heavy["paid"]) == (4, 2)
    assert (balanced["served"], balanced["paid"]) == (3, 3)

    env.reset(seed=17)
    env.staff = 2
    env.cleanliness = .20
    _, _, _, _, clean = env.step(CLEAN)
    assert clean["cleaned"] and clean["staff_roles"] == ["clean", "checkout"]
    assert clean["purchase"] == CLEANING_COST and env.cleanliness > .50
    assert clean["overhead"] == DAILY_OVERHEAD
    assert clean["shift_profit"] == clean["revenue"] - clean["payroll"] - CLEANING_COST - DAILY_OVERHEAD

    env.reset(seed=17)
    env.cash = 0
    before = env.profit
    _, _, _, _, no_cash = env.step(CLEAN)
    assert not no_cash["cleaned"] and env.debt == DAILY_OVERHEAD
    assert env.profit - before == -DAILY_OVERHEAD
    env.payments = [Ticket(200, env.tick, 3, 3, env.tick)]
    _, _, _, _, repaid = env.step(CHECKOUT)
    assert repaid["overhead_paid"] == 6 and env.debt == DAILY_OVERHEAD - 6
    assert repaid["shift_profit"] == 6 and env.cash == 0

    def play_shift(ticket_id):
        env.reset(seed=17)
        env.orders = [Ticket(ticket_id, 0, 3, 3)]
        result = env.step(SERVE)[4]
        return env.cats[0].happiness, result["interactions"]

    rested, no_visits = play_shift(102)
    tired, visits = play_shift(103)
    assert no_visits == {} and visits == {103: 0}
    assert tired < rested - .08

    env.reset(seed=42)
    normal_lunch = env.arrivals[:, 1].copy()
    env.reset(seed=42, options={"scenario": "lunch-rush"})
    assert np.all(env.arrivals[:, 1] > normal_lunch)
    print("Gymnasium, all actions in three scenarios, true patience, deferred checkout and explicit staffing passed.")

if __name__ == "__main__":
    main()

