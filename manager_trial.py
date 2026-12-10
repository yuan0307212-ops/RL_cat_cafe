"""Play, resume and audit a manual management season with the V3 action space."""
import argparse
import json
from pathlib import Path

from environment import DAYS, PRICES, SCENARIOS
from management import CONFIG, FEATURES, HOLDOUT, DailyPlan, ManagementEnv


PUBLIC_RESULTS = ("day", "price", "actual_staff", "arrived_stock", "pending_stock",
                  "stock", "arrivals", "served", "lost", "waiting", "shortages",
                  "rating", "cat_happiness", "daily_profit", "total_profit", "revenue")


def read_trial(path):
    with path.open(encoding="utf-8") as file:
        manifest, *rows = map(json.loads, file)
    if manifest["config"] != CONFIG or len(rows) > DAYS:
        raise ValueError("Trial configuration or length is invalid.")
    return manifest, rows


def new_market(manifest):
    env = ManagementEnv("V3")
    state, _ = env.reset(seed=manifest["seed"], options={"scenario": manifest["scenario"]})
    return env, state


def visible(state):
    return {name: round(float(value), 5) for name, value in zip(FEATURES, state)}


def play_day(env, state, action):
    price, rest, staff, order = action
    if (price, bool(rest), staff, order) not in env.actions or rest not in (0, 1):
        raise ValueError("Use price 4–8, rest 0–1, staff 0–2 and order 0–2.")
    next_state, _, done, _, info = env.run_day(DailyPlan(price, bool(rest), staff, order))
    row = dict(observation=visible(state), action=list(action),
               outcome={key: info[key] for key in PUBLIC_RESULTS}, completed=done)
    return next_state, row


def replay(manifest, rows):
    env, state = new_market(manifest)
    for saved in rows:
        state, actual = play_day(env, state, saved["action"])
        if actual != saved:
            raise ValueError(f"Replay diverged on day {actual['outcome']['day']}.")
    return env, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--kind", choices=("practice", "formal", "assistant"), default="practice")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--scenario", choices=(*SCENARIOS, HOLDOUT))
    parser.add_argument("--action", nargs=4, type=int, metavar=("PRICE", "REST", "STAFF", "ORDER"))
    parser.add_argument("--play", action="store_true", help="Prompt for each remaining day.")
    args = parser.parse_args()
    if args.start:
        if args.seed is None or args.scenario is None:
            parser.error("--start requires --seed and --scenario.")
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("x", encoding="utf-8") as file:
            file.write(json.dumps(dict(kind=args.kind, seed=args.seed, scenario=args.scenario,
                                       config=CONFIG)) + "\n")
    manifest, rows = read_trial(args.log)
    env, state = replay(manifest, rows)
    if args.action is not None and len(rows) == DAYS:
        parser.error("This season is already complete.")
    if args.play:
        print("PRICE 4–8 | REST 0=open, 1=rest | STAFF 0–2 | ORDER 0–2")
        print("Staff costs $4 per extra employee; returns tomorrow: orders of 0, 8 or 18 at $2 per unit.")
    with args.log.open("a", encoding="utf-8") as file:
        while len(rows) < DAYS:
            action = args.action
            if action is None and args.play:
                print(json.dumps(visible(state)))
                try:
                    action = list(map(int, input(f"Day {len(rows)+1}> ").split()))
                except EOFError:
                    break
                except ValueError as error:
                    print(error)
                    continue
            if action is None:
                break
            try:
                state, row = play_day(env, state, action)
            except ValueError as error:
                if not args.play or args.action is not None:
                    parser.error(str(error))
                print(error)
                continue
            file.write(json.dumps(row, default=int) + "\n")
            file.flush()
            print(json.dumps(row["outcome"], default=int))
            rows.append(row)
            args.action = None
            if not args.play:
                break
    print(json.dumps(dict(completed=len(rows) == DAYS, next_observation=visible(state)
                          if len(rows) < DAYS else None, metrics=env.metrics()), default=int))


if __name__ == "__main__":
    main()
