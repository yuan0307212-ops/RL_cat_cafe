"""Interactive pricing and human-control modes for the Pygame cafe."""
import csv
import json
from datetime import datetime
from pathlib import Path

import pygame
from pricing_ops import operate
from dqn_agent import action_values, load_network
from environment import ACTIONS, DAYS, DEMAND_LABELS, PRICES, SHIFT_NAMES, CafeEnv
from guest_flow import GuestFlow
from pricing import (JOINT_ACTIONS, LEGACY_PRICE_FEATURES, PRICE_FEATURES, decision,
                     forecast_policy, price_label, price_state, rest_action)
from presentation_ui import daily_rect, footer, header, live_panel, manual_daily, season_summary, signed_money
from visualization import CafeView, SIZE, PAPER, GREEN, MINT, MUTED

def shift_selection_panel(view, env, selected):
    view.box(PAPER, (834, 110, 322, 552), 17)
    view.text("Choose a cafe action", 853, 130, "action")
    view.text(f"Day {env.day + 1} / {SHIFT_NAMES[env.shift]}", 853, 167, "label")
    view.text(f"Forecast: {DEMAND_LABELS[env.forecasts[env.day]]}", 853, 193, "body", GREEN)
    due_tickets = [ticket for ticket in env.payments if ticket.ready <= env.tick]
    view.text(f"Price ${env.price}   Order queue {env.queue}   Due {len(due_tickets)}", 853, 220, "small", MUTED)
    oldest_order = env.oldest(env.orders, "joined")
    oldest_pay = env.oldest(due_tickets, "ready")
    view.text(f"Oldest: {oldest_order} order / {oldest_pay} to pay", 853, 245, "small", MUTED)
    start = max(0, min(selected - 2, len(ACTIONS) - 5))
    for index in range(start, min(start + 5, len(ACTIONS))):
        y = 280 + 37 * (index - start)
        view.box(MINT if index == selected else "#ede6d8", (853, y, 282, 31), 7)
        view.text(ACTIONS[index], 864, y + 4, "body", GREEN)
    happy, hunger, fatigue = env.averages()
    view.text(f"Cash ${env.cash}   Profit ${env.profit}   Debt ${env.debt}", 853, 482, "small")
    view.text(f"Stock {env.stock} / Food {env.feed} / Team {env.staff}", 853, 505, "small")
    view.text(f"Rating {env.rating:.2f} / Clean {env.cleanliness:.0%} / Cats {happy:.0%}", 853, 528, "small")
    view.text(f"Hunger {hunger:.0%} / Fatigue {fatigue:.0%}", 853, 551, "small")
    view.text("Up / Down to choose   Enter to confirm", 853, 609, "small", GREEN)

def final_panel(view, env):
    metrics = env.metrics()
    view.box(PAPER, (834, 110, 322, 552), 17)
    view.text("30-day results", 853, 132, "action")
    rows = (
        ("NET PROFIT", signed_money(metrics["total_profit"])),
        ("AVERAGE CAT HAPPINESS", f"{metrics['average_pet_happiness']:.1%}"),
        ("STORE RATING", f"{metrics['store_rating']:.2f} / 5"),
        ("GUESTS SERVED", f"{metrics['service_rate']:.1%}"),
        ("LOUNGE REST", f"{metrics['rest_days']} days"),
    )
    for i, (label, value) in enumerate(rows):
        y = 189 + 78 * i
        view.box(MINT, (853, y, 283, 65), 8)
        view.text(label, 864, y + 5, "tiny", GREEN)
        view.text(value, 864, y + 25, "action", GREEN)
    view.text(f"{metrics['rest_disappointed']} paid guests missed cat visits", 853, 601, "small", MUTED)

def save_manual_log(directory, seed, scenario, mode, rows, metrics):
    directory.mkdir(parents=True, exist_ok=True)
    when = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = directory / f"manual-{scenario}-{seed}-{when}.csv"
    fields = ["mode", "seed", "scenario", "reputation_feedback", "market", "day", "shift", "forecast", "price", "action",
              "recent_rating", "demand_multiplier", "next_demand_multiplier", "rest",
              "paid", "revenue", "shift_profit", "total_profit", "store_rating", "average_pet_happiness"]
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(dict(mode=mode, seed=seed, scenario=scenario, day="Final",
                             reputation_feedback=rows[-1]["reputation_feedback"], market=rows[-1]["market"], **{
            key: metrics[key] for key in ("total_profit", "store_rating", "average_pet_happiness")
        }))
    return path

def display(args, scenario, seconds, device):
    manual_prices = args.manual or args.manual_pricing
    uses_model = not manual_prices and args.pricing_policy == "dqn"
    if uses_model and not args.pricing_model.is_file():
        raise FileNotFoundError(f"Pricing model missing: {args.pricing_model}. Run train_pricing.py.")
    feedback = not args.no_reputation_feedback
    model = load_network(
        args.pricing_model, device, inputs=PRICE_FEATURES if feedback else LEGACY_PRICE_FEATURES,
        actions=JOINT_ACTIONS if feedback else len(PRICES)) if uses_model else None
    fixed_price = None
    if not manual_prices and args.pricing_policy == "fixed":
        experiment = args.pricing_model.parent / "pricing_experiment.json"
        fixed_price = json.loads(experiment.read_text(encoding="utf-8"))["best_fixed_price"]
    label = ("Human pricing" if manual_prices else "DQN pricing" if uses_model
             else "Forecast pricing" if args.pricing_policy == "forecast" else f"Fixed price ${fixed_price}")
    if args.learning_stage is not None:
        label += f" / {args.learning_stage:,} trained"
    env = CafeEnv()
    mode = "manual" if args.manual else "manual-pricing" if args.manual_pricing else f"pricing-{args.pricing_policy}"
    options = {"pricing": True, "scenario": scenario, "reputation_feedback": feedback}
    state, _ = env.reset(seed=args.seed, options=options)
    flow = GuestFlow()
    info = None
    rows = []
    history = []
    details = False
    selected = 2
    paused, done = False, False
    elapsed = seconds
    animation_time = 0.0
    price_choices = []

    def advance(action):
        before = env.rating
        day = env.day + 1
        next_state, _, finished, _, event = env.step(action)
        event.update(rating_before=before, q_choices=[], price_choices=price_choices,
                     reputation_feedback=feedback,
                     controller_label="YOUR ACTION" if args.manual else "OPERATIONS RULE")
        flow.step(event)
        if event["shift"] == len(SHIFT_NAMES) - 1:
            history.append(event)
        if manual_prices:
            rows.append(dict(mode=mode, seed=args.seed, scenario=scenario, day=day,
                             reputation_feedback=int(feedback),
                             market="lounge" if env.lounge_control else "none",
                             shift=SHIFT_NAMES[event["shift"]], forecast=DEMAND_LABELS[env.forecasts[day - 1]],
                             price=event["price"], rest=int(env.lounge_resting), action=ACTIONS[action], paid=event["paid"],
                             revenue=event["revenue"], shift_profit=event["shift_profit"],
                             total_profit=event["total_profit"], store_rating=event["store_rating"],
                             average_pet_happiness=event["average_pet_happiness"],
                             recent_rating=event["recent_rating"], demand_multiplier=event["demand_multiplier"],
                             next_demand_multiplier=event.get("next_demand_multiplier", "")))
            if finished:
                print("Human comparison saved:", save_manual_log(args.log_dir, args.seed, scenario,
                                                                  mode, rows, env.metrics()), flush=True)
        return next_state, finished, event

    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode(SIZE)
        stage = f" | Trained for {args.learning_stage} episodes" if args.learning_stage is not None else ""
        pygame.display.set_caption("Paw & Pour | Daily pricing" + stage)
        view = CafeView(screen)
        view.fonts["small"] = pygame.font.SysFont("arial,dejavusans,segoeui", 15)
        view.fonts["body"] = pygame.font.SysFont("arial,dejavusans,segoeui", 17)
        clock = pygame.time.Clock()
        while True:
            dt = min(clock.tick(60) / 1000, .1) if not args.headless else seconds
            if not paused:
                elapsed = min(seconds, elapsed + dt)
                animation_time += dt
            ready = (not done and elapsed >= seconds)
            selecting_price = ready and manual_prices and env.price_pending
            selecting_action = ready and args.manual and not env.price_pending
            confirmed = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and selecting_price:
                    count = JOINT_ACTIONS if env.lounge_control else len(PRICES)
                    for index in range(count):
                        if daily_rect(index).collidepoint(event.pos):
                            selected = index
                            break
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_SPACE and not (selecting_price or selecting_action):
                    paused = not paused
                    details = paused and bool(info and info.get("price_choices"))
                if event.key == pygame.K_TAB and not (selecting_price or selecting_action):
                    details = not details
                if event.key == pygame.K_r:
                    state, _ = env.reset(seed=args.seed, options=options)
                    flow, rows, info, price_choices = GuestFlow(), [], None, []
                    history.clear()
                    details = False
                    done, paused, selected, elapsed = False, False, 2, 0.0
                    break
                if selecting_price or selecting_action:
                    n = (JOINT_ACTIONS if env.lounge_control else len(PRICES)) if selecting_price else len(ACTIONS)
                    if event.key in (pygame.K_UP, pygame.K_DOWN):
                        selected = (selected + (1 if event.key == pygame.K_DOWN else -1)) % n
                    if selecting_price and env.lounge_control and event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        selected = (selected + len(PRICES)) % n
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        confirmed = True
            if ready and not done and elapsed >= seconds:
                if env.price_pending and ((not manual_prices and not paused) or confirmed):
                    if manual_prices:
                        price_action = selected
                    elif uses_model:
                        values = action_values(model, price_state(env)).tolist()
                        ranking = sorted(enumerate(values), key=lambda pair: pair[1], reverse=True)[:3]
                        price_action = ranking[0][0]
                        price_choices = [(price_label(action), score) for action, score in ranking]
                    elif args.pricing_policy == "forecast":
                        price_action = forecast_policy(price_state(env))
                    else:
                        price_action = rest_action(price_state(env), PRICES.index(fixed_price))
                    price, rest = decision(price_action)
                    state = env.set_price(price, rest=rest)
                    selected = 0
                    confirmed = False
                if not env.price_pending and ((not args.manual and not paused) or confirmed):
                    state, done, info = advance(selected if args.manual else operate(state))
                    elapsed = 0
                    if env.price_pending:
                        selected = PRICES.index(env.price) + (len(PRICES) if env.lounge_resting else 0)
            phase = min(1.0, elapsed / seconds)
            if args.headless:
                phase = args.screenshot_phase if not done else 1
            view.draw(env, info, flow, phase, animation_time, paused)
            complete = done and phase >= 1
            picking = not done and elapsed >= seconds and ((env.price_pending and manual_prices) or args.manual)
            header(view, env, label, info, pending=picking)
            if complete:
                season_summary(view, history)
                final_panel(view, env)
            elif picking:
                if env.price_pending:
                    manual_daily(view, env, selected)
                else:
                    shift_selection_panel(view, env, selected)
            else:
                live_panel(view, env, info, details or (args.headless and args.screenshot_paused))
            status = ("Season complete" if complete else "Awaiting your choice" if picking else
                      "Paused" if paused else "Cafe running")
            footer(view, status, manual=picking, complete=complete)
            pygame.display.flip()
            if args.headless and args.screenshot and info and (info["day"], info["shift"] + 1) == (
                    args.screenshot_day, args.screenshot_shift):
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                pygame.image.save(screen, str(args.screenshot))
            if done and args.headless:
                print(mode, env.metrics(), flush=True)
                return
    finally:
        pygame.quit()

