"""Launch the trained DQN in the Pygame cafe."""
import argparse
from collections import Counter
import os
from pathlib import Path
from environment import ACTIONS, CafeEnv, DAYS, SCENARIOS, SHIFTS, STEPS
from guest_flow import GuestFlow

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("results/dqn.pt"))
    parser.add_argument("--seed", type=int)
    from management import HOLDOUT
    parser.add_argument("--scenario", choices=(*SCENARIOS, HOLDOUT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pricing", action="store_true", help="DQN chooses the daily price and cat lounge schedule.")
    mode.add_argument("--manual", action="store_true", help="Choose price and operational actions yourself.")
    mode.add_argument("--manual-pricing", action="store_true", help="Choose prices yourself with the same operations rule.")
    mode.add_argument("--management", choices=["V1", "V2", "V3", "PPO-V3", "fixed", "rule"],
                      help="Play a policy from the staffing and inventory experiment.")
    parser.add_argument("--management-root", type=Path)
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--pricing-model", type=Path)
    parser.add_argument("--pricing-policy", choices=("dqn", "forecast", "fixed"),
                        help="Choose which daily price policy to replay in --pricing.")
    parser.add_argument("--learning-stage", type=int, choices=(0, 100, 300, 600, 900, 1200),
                        help="Replay a saved policy after this many training episodes.")
    parser.add_argument("--no-reputation-feedback", action="store_true",
                        help="Run a pricing mode without reviews affecting later demand.")
    parser.add_argument("--log-dir", type=Path, default=Path("manual_runs"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--seconds-per-shift", type=float, default=2.2)
    speed.add_argument("--seconds-per-day", type=float)
    parser.add_argument("--headless", action="store_true", help="Render one full episode offscreen.")
    parser.add_argument("--screenshot", type=Path, help="Save a frame during headless mode.")
    parser.add_argument("--screenshot-day", type=int, choices=range(1, DAYS + 1), default=8,
                        metavar="DAY")
    parser.add_argument("--screenshot-shift", type=int, choices=range(1, SHIFTS + 1), default=2)
    parser.add_argument("--screenshot-phase", type=float, default=0.55)
    parser.add_argument("--screenshot-paused", action="store_true")
    parser.add_argument("--showcase", action="store_true",
                        help="Open a paused lunch-rush shift showing the trained policy cleaning the cafe.")
    args = parser.parse_args()
    if args.scenario == HOLDOUT and not args.management:
        parser.error("The unseen market is available in --management mode.")
    if args.management and args.showcase:
        parser.error("--showcase is for the original operations model.")
    priced = args.pricing or args.manual or args.manual_pricing
    if args.pricing_policy is not None and not args.pricing:
        parser.error("--pricing-policy requires --pricing.")
    args.pricing_policy = args.pricing_policy or "dqn"
    if args.learning_stage is not None:
        if (not args.pricing or args.pricing_policy != "dqn"
                or args.no_reputation_feedback or args.pricing_model is not None):
            parser.error("--learning-stage requires --pricing with the standard learning checkpoints.")
        args.pricing_model = Path("results/learning_checkpoints") / f"{args.learning_stage:04d}.pt"
    if args.no_reputation_feedback and not priced:
        parser.error("--no-reputation-feedback requires a pricing or manual mode.")
    if args.pricing_model is None:
        folder = Path("results/pricing_no_feedback") if args.no_reputation_feedback else Path("results")
        args.pricing_model = folder / "pricing_dqn.pt"
    if priced and args.showcase:
        parser.error("--showcase is for the original operations model.")
    if args.headless and (args.manual or args.manual_pricing):
        parser.error("Manual modes require a window.")
    if args.showcase and (args.headless or args.seed is not None or args.scenario is not None):
        parser.error("--showcase selects a fixed interactive scenario.")
    if args.seed is None:
        args.seed = 2026
    scenario = args.scenario or ("lunch-rush" if args.showcase else "normal")
    options = {"scenario": scenario}
    seconds = args.seconds_per_shift if args.seconds_per_day is None else args.seconds_per_day / SHIFTS
    if not 0 <= args.seed < 2**63 or not 0.1 <= seconds < float("inf"):
        parser.error("Use a seed in [0, 2**63) and at least 0.1 seconds per shift.")
    if args.screenshot and not args.headless:
        parser.error("--screenshot requires --headless.")
    if not 0 <= args.screenshot_phase <= 1:
        parser.error("--screenshot-phase must be between 0 and 1.")
    if not priced and not args.management and not args.model.is_file():
        parser.error(f"Checkpoint missing: {args.model}. Run train.py first.")
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    import pygame
    import torch
    from dqn_agent import action_values, greedy_action, load_network, resolve_device
    from visualization import CafeView, SIZE

    torch.set_num_threads(1)
    if args.management:
        from management_display import display
        full = Path("results/management")
        smoke = Path("results/management_smoke")
        args.management_default_root = full if (full / "training_manifest.json").is_file() else smoke
        display(args, scenario, seconds, resolve_device(args.device))
        return
    if priced:
        from pricing_display import display
        display(args, scenario, seconds, resolve_device(args.device))
        return
    model = load_network(args.model, resolve_device(args.device))
    env = CafeEnv()
    state, _ = env.reset(seed=args.seed, options=options)
    flow = GuestFlow()

    def advance(current_state):
        values = action_values(model, current_state).tolist()
        ranked = sorted(enumerate(values), key=lambda pair: pair[1], reverse=True)[:3]
        rating_before = env.rating
        next_state, _, done, _, info = env.step(ranked[0][0])
        info.update(q_choices=ranked, rating_before=rating_before)
        flow.step(info)
        return next_state, done, info
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Paw & Pour | DQN Pet Cafe")
        view = CafeView(screen)
        info = None
        if args.headless:
            actions = Counter()
            for step in range(STEPS):
                state, done, info = advance(state)
                actions[ACTIONS[info["action"]]] += 1
                for phase in (0.15, 0.48, 0.95):
                    view.draw(env, info, flow, phase, step + phase, False)
                    pygame.display.flip()
                if (args.screenshot and info["day"] == args.screenshot_day
                        and info["shift"] + 1 == args.screenshot_shift):
                    phase = args.screenshot_phase
                    view.draw(env, info, flow, phase, step + phase, args.screenshot_paused)
                    args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                    pygame.image.save(screen, str(args.screenshot))
                pygame.event.pump()
            assert done
            print(f"Rendered {DAYS} days / {STEPS} shifts using {args.model}. Actions: {dict(actions)}")
            print({key: info[key] for key in ("total_profit", "service_rate",
                                            "average_pet_happiness", "stockout_rate",
                                            "cumulative_reward", "store_rating")})
            return

        clock = pygame.time.Clock()
        elapsed, animation_time = seconds, 0.0
        running, paused, done = True, False, False
        single_step = False
        if args.showcase:
            preview = CafeEnv()
            preview_state, _ = preview.reset(seed=args.seed, options=options)
            best_score, target = -1, 0
            for index in range(STEPS):
                rating_before = preview.rating
                preview_state, _, _, _, event = preview.step(greedy_action(model, preview_state))
                score = (20 * bool(event["missed_checkout"]) + 10 * bool(event["abandoned"])
                         + 5 * bool(event["abandoned"] and not event["closing"])
                         + 6 * bool(event["abandoned"] and preview.rating < rating_before)
                         + len(event["fed"]) + 50 * ("clean" in event["staff_roles"]))
                if score > best_score:
                    best_score, target = score, index
            for _ in range(target + 1):
                state, done, info = advance(state)
            elapsed, paused = (.66 if info["cleaned"] else .88) * seconds, True
        while running:
            dt = min(clock.tick(60) / 1000, 0.1)
            step_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_RIGHT and paused:
                        step_requested = True
                    elif event.key == pygame.K_r:
                        state, _ = env.reset(seed=args.seed, options=options)
                        flow = GuestFlow()
                        info, done, elapsed = None, False, 0.0
                        single_step = False
            if not running:
                break
            if not paused or single_step:
                elapsed += dt
                animation_time += dt
                if elapsed >= seconds:
                    single_step = False
            if not done and (step_requested or (not paused and elapsed >= seconds)):
                state, done, info = advance(state)
                elapsed = 0.0
                single_step = step_requested
            phase = min(1.0, elapsed / seconds) if info else 1.0
            view.draw(env, info, flow, phase, animation_time, paused)
            pygame.display.flip()
    finally:
        pygame.quit()

if __name__ == "__main__":
    main()

