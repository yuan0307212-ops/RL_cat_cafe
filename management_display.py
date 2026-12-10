"""Show a frozen V1/V2/V3 or baseline using the existing animated cafe."""
import json
import pygame

from dqn_agent import greedy_action, load_network
from environment import ACTIONS, DEMAND_LABELS
from guest_flow import GuestFlow
from management import CONFIG, FEATURES, ManagementEnv
from ppo_agent import load_ppo
from presentation_ui import badge, footer, header, season_summary, signed_money, tile
from visualization import CafeView, GREEN, INK, MINT, MUTED, PAPER, RED, SIZE

def panel(view, engine, info):
    cafe = engine.cafe
    x = 850
    view.box(PAPER, (834, 110, 322, 552), 15)
    view.text("DAILY PLAN", x, 123, "tiny", GREEN)
    view.text(f"${info['price']}", x, 145, "action", GREEN)
    view.text("per coffee", x + 48, 151, "small", MUTED)
    badge(view, "CAT REST" if info["lounge_resting"] else "CAT VISITS OPEN", 1000, 148, 140)
    if info["forced_rest"]:
        view.text("Mandatory welfare rest", x, 180, "small", RED)
    forecast = DEMAND_LABELS[cafe.forecasts[info["day"] - 1]]
    view.text(f"Forecast {forecast}  /  Staff {CONFIG['staff_names'][info['planned_staff']]} ({info['actual_staff']} on duty)",
              x, 208, "small")
    view.text(f"Restock {CONFIG['restock_names'][info['inventory_decision']]}  /  Due tomorrow {info['pending_stock']}",
              x, 233, "small")
    view.text(f"Stock on hand {info['stock']}  /  Received today {info['arrived_stock']}", x, 258, "small")
    view.line("#dedacc", (x, 291), (1140, 291))
    view.text(ACTIONS[info["action"]], x, 307, "action", INK)
    view.text(f"Today: {info['arrivals_day']} arrived   /   {info['lost_day']} left", x, 348, "body")
    view.text(f"Queues: {info['waited']} to order / {info['checkout_waiting']} to pay", x, 376, "small")
    view.text(f"Queue wait accrued today: {info['waiting_day']} guest-shifts", x, 401, "small", MUTED)
    tile(view, "NET PROFIT TODAY", signed_money(info["daily_profit"]), x, 441)
    tile(view, "CUMULATIVE PROFIT", signed_money(cafe.profit), 1000, 441)
    tile(view, "STORE RATING", f"{cafe.rating:.2f} / 5", x, 510)
    tile(view, "CAT HAPPINESS", f"{cafe.averages()[0]:.0%}", 1000, 510, fill=MINT, tone=GREEN)
    view.text(f"Cat fatigue {cafe.averages()[2]:.0%}  /  Cash ${cafe.cash}  /  Bills ${cafe.debt}",
              x, 609, "small", MUTED)

def display(args, scenario, seconds, device):
    policy = args.management
    is_ppo = policy == "PPO-V3"
    engine = ManagementEnv("V3" if is_ppo else policy if policy in ("V1", "V2", "V3") else "V1")
    args.management_root = args.management_root or args.management_default_root
    model = None
    fixed_price = None
    if policy in ("V1", "V2", "V3", "PPO-V3"):
        loader = load_ppo if is_ppo else load_network
        model = loader(args.management_root / policy / f"seed-{args.training_seed}" / "model.pt", device,
                       inputs=len(FEATURES), actions=engine.action_space.n)
        name = "PPO V3" if is_ppo else f"DQN {policy}"
        title = f"{name}  /  {engine.action_space.n} actions"
    else:
        title = f"{policy.title()} strategy"
        if policy == "fixed":
            fixed_price = json.loads((args.management_root / "evaluation_manifest.json").read_text())["fixed_price"]
    cafe = engine.cafe
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Paw & Pour | Management experiment")
        view = CafeView(screen)
        clock = pygame.time.Clock()
        state, _ = engine.reset(seed=args.seed, options={"scenario": scenario})
        flow = GuestFlow()
        history, info, raw = [], None, None
        paused = done = False
        elapsed = seconds
        animation = 0.0
        while True:
            dt = seconds if args.headless else clock.tick(60)/1000
            if not paused:
                elapsed = min(seconds, elapsed + dt)
                animation += dt
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key == pygame.K_r:
                    state, _ = engine.reset(seed=args.seed, options={"scenario": scenario})
                    flow, history, info, raw = GuestFlow(), [], None, None
                    paused, done, elapsed = False, False, seconds
            if elapsed == seconds and not paused and not done:
                if cafe.price_pending:
                    plan = engine.decode(greedy_action(model, state)) if model is not None else engine.rule_plan(price=fixed_price)
                    raw = engine.begin(plan)
                prior_rating = cafe.rating
                raw, _, done, info = engine.advance_shift(raw)
                info.update(rating_before=prior_rating, q_choices=[])
                flow.step(info)
                if info["closing"]:
                    state = engine.observation()
                    history.append(info)
                elapsed = 0
            phase = 1 if args.headless and done else args.screenshot_phase if args.headless else elapsed / seconds
            view.draw(cafe, info, flow, phase, animation, paused)
            header(view, cafe, title, info, scenario_label="Unseen dual rush" if scenario == "dual-rush" else None)
            complete = done and phase >= 1
            if complete:
                from pricing_display import final_panel
                season_summary(view, history)
                final_panel(view, cafe)
            elif info:
                panel(view, engine, info)
            footer(view, "Season complete" if complete else "Paused" if paused else "Cafe running",
                   complete=complete, decision_details=False)
            pygame.display.flip()
            if args.headless and args.screenshot and (info["day"], info["shift"]+1) == (
                    args.screenshot_day, args.screenshot_shift):
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                pygame.image.save(screen, str(args.screenshot))
            if args.headless and done:
                print(policy, engine.metrics(), flush=True)
                return
    finally:
        pygame.quit()

