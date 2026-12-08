"""Presentation overlays for daily pricing, live metrics and season results."""
import pygame
from environment import ACTIONS, DAYS, DEMAND_LABELS, PRICES, SHIFT_NAMES
from visualization import CREAM, GREEN, INK, MINT, MUTED, PAPER, RED

AMBER = "#f1dfb5"
BROWN = "#775024"
TEAL = "#377e70"
BLUE = "#547694"
LINE = "#dedacc"
PANEL = (834, 110, 322, 552)
SCENARIO_NAMES = {"normal": "Normal traffic", "lunch-rush": "Lunch rush",
                  "checkout-rush": "Evening checkout rush"}

def badge(view, text, x, y, width, bg=MINT, color=GREEN):
    view.box(bg, (x, y, width, 27), 7)
    view.text(text, x + 10, y + 5, "tiny", color)

def header(view, env, label, info, pending=False, scenario_label=None):
    view.box(CREAM, (23, 64, 800, 34))
    view.text(f"{scenario_label or SCENARIO_NAMES[env.scenario]}   /   {label}", 30, 67, "label", GREEN)
    view.box(GREEN, (881, 29, 275, 55), 12)
    day = min(DAYS, env.day + 1) if pending or not info else info["day"]
    shift = env.shift if pending or not info else info["shift"]
    view.text(f"DAY {day:02d} / {DAYS}", 897, 36, "label", PAPER)
    view.text(SHIFT_NAMES[shift], 1066, 38, "small", PAPER)
    view.box("#548373", (898, 66, 240, 5), 2)
    view.box("#e7c17c", (898, 66, max(3, round(240 * day / DAYS)), 5), 2)

def footer(view, status, manual=False, complete=False, decision_details=True):
    view.box(CREAM, (16, 675, 1149, 50))
    view.line(LINE, (24, 680), (1156, 680))
    view.text(status, 25, 694, "label", GREEN)
    controls = ("R  Restart   /   Esc  Quit" if complete else
                "Up / Down  Choose   /   Enter  Confirm   /   R  Restart   /   Esc  Quit" if manual else
                "Space  Pause   /   Tab  Decision details   /   R  Restart   /   Esc  Quit" if decision_details else
                "Space  Pause   /   R  Restart   /   Esc  Quit")
    view.text(controls, 1155 - view.fonts["small"].size(controls)[0], 695, "small", MUTED)

def tile(view, label, value, x, y, width=142, fill="#f0eee3", tone=INK):
    view.box(fill, (x, y, width, 62), 8)
    view.text(label, x + 10, y + 6, "tiny", MUTED)
    view.text(value, x + 10, y + 23, "action", tone)

def signed_money(amount):
    return f"{'+' if amount > 0 else '-' if amount < 0 else ''}${abs(amount):d}"

def live_panel(view, env, info, details):
    view.box(PAPER, PANEL, 15)
    x = 850
    view.text("TODAY'S DECISION", x, 123, "tiny", GREEN)
    day = info["day"] if info else min(DAYS, env.day + 1)
    forecast = DEMAND_LABELS[env.forecasts[day - 1]]
    view.text(f"${info['price'] if info else env.price}", x, 147, "value", GREEN)
    view.text("per coffee", x + 68, 163, "small", MUTED)
    rest = info["lounge_resting"] if info else env.lounge_resting
    badge(view, "CAT LOUNGE RESTING" if rest else "CAT LOUNGE OPEN", x + 144, 151, 149,
          AMBER if rest else MINT, BROWN if rest else GREEN)
    view.text(f"Demand forecast  /  {forecast}", x, 194, "body", INK)
    view.line(LINE, (x, 228), (1140, 228))
    controller = info.get("controller_label", "") if info else ""
    view.text(f"THIS SHIFT  /  {controller}" if controller else "THIS SHIFT", x, 241, "tiny", GREEN)
    if info:
        view.text(ACTIONS[info["action"]], x, 259, "action", INK)
        view.text(f"Arrived {info['arrivals_today']}    Ordered {info['served']}    Paid {info['paid']}",
                  x, 300, "small", INK)
        if info["stock_at_open"] == info["stock_after_shift"] == 0:
            note = "Sold out / cash too low to restock" if info["cash_at_open"] < 2 else "Sold out / no orders served"
        elif info["abandoned"]:
            note = f"{info['abandoned']} guests left without finishing"
        elif info.get("rest_disappointed_shift"):
            note = f"{info['rest_disappointed_shift']} guests missed a cat visit"
        else:
            note = f"Cat visits {len(info['interactions'])}   /   Cats fed {len(info['fed'])}"
        view.text(note, x, 326, "small", RED if info["abandoned"] or not info["stock_after_shift"] else MUTED)
    else:
        view.text("Preparing to open", x, 266, "action")
    view.line(LINE, (x, 356), (1140, 356))
    if details:
        view.text("DECISION DETAILS", x, 371, "tiny", GREEN)
        if info and info.get("price_choices"):
            view.text("Q-values estimate future reward", x, 392, "small", MUTED)
            for i, (choice, score) in enumerate(info["price_choices"]):
                y = 421 + i * 31
                view.box(MINT if i == 0 else "#f0eee3", (x, y, 290, 27), 5)
                view.text(choice, x + 8, y + 4, "small", GREEN)
                value = f"{score:+.2f}"
                view.text(value, 1134-view.fonts["small"].size(value)[0], y + 4, "small", GREEN)
        else:
            view.text("Daily choice comes from this policy.", x, 401, "small")
            view.text("Q-values are available in DQN runs.", x, 429, "small", MUTED)
        view.text(f"Recent reputation  {env.recent_rating:.2f} / 5", x, 532, "body")
        view.text(f"Guests in queue  {info['waited'] + info['checkout_waiting'] if info else env.queue}", x, 558, "body")
        view.text("Recent reviews affect future traffic.", x, 597, "small", MUTED)
        return
    tile(view, "NET PROFIT", signed_money(env.profit), x, 370, tone=GREEN if env.profit >= 0 else RED)
    tile(view, "STORE RATING", f"{env.rating:.2f} / 5", 1000, 370, tone=RED if env.rating < 3 else INK)
    happy = env.averages()[0]
    tile(view, "CAT HAPPINESS", f"{happy:.0%}", x, 442, fill=AMBER if happy < .75 else MINT,
         tone=BROWN if happy < .75 else GREEN)
    tile(view, "CLEANLINESS", f"{env.cleanliness:.0%}", 1000, 442,
         tone=RED if env.cleanliness < .25 else INK)
    view.text("RESOURCES", x, 521, "tiny", GREEN)
    view.text(f"Cash ${env.cash}   /   Bills due ${env.debt}", x, 544, "body", INK)
    view.text(f"Stock {env.stock}    Cat food {env.feed}    Staff {env.staff}", x, 570, "small", MUTED)
    view.text(f"Recent reputation {env.recent_rating:.2f} / 5", x, 616, "small", GREEN)

def daily_rect(index):
    col, row = divmod(index, len(PRICES))
    return pygame.Rect(851 + col * 145, 290 + row * 38, 140, 32)

def manual_daily(view, env, selected):
    view.box(PAPER, PANEL, 15)
    x = 850
    view.text("OPENING DECISION", x, 126, "tiny", GREEN)
    view.text("Choose today's plan", x, 151, "action")
    view.text(f"Demand forecast  /  {DEMAND_LABELS[env.forecasts[env.day]]}", x, 194, "body", GREEN)
    view.text(f"Recent rating {env.recent_rating:.2f} / 5   •   Cats {env.averages()[0]:.0%}", x, 224, "small")
    count = len(PRICES) * (2 if env.lounge_control else 1)
    view.text("CAT VISITS OPEN", x + 2, 264, "tiny", GREEN)
    if env.lounge_control:
        view.text("CAT LOUNGE REST", x + 147, 264, "tiny", BROWN)
    for index in range(count):
        rect = daily_rect(index)
        active = index == selected
        view.box(GREEN if active else (AMBER if index >= len(PRICES) else MINT), rect, 6)
        view.text(f"${PRICES[index % len(PRICES)]} per coffee", rect.x + 10, rect.y + 6,
                  "body", PAPER if active else INK)
    view.text("Rest helps cats recover. Some guests", x, 494, "small", MUTED)
    view.text("may give a lower rating if visits close.", x, 515, "small", MUTED)
    view.line(LINE, (x, 550), (1140, 550))
    view.text(f"Cash ${env.cash}     Stock {env.stock}     Staff {env.staff}", x, 567, "small")
    if env.day:
        view.text(f"Yesterday: {env.previous_arrivals} arrivals, net {signed_money(env.previous_day_profit)}",
                  x, 592, "small", MUTED)
    view.text("Click a choice, then Enter to open.", x, 625, "small", GREEN)

def timeline(view, history, metric, label, y, height, fixed=None):
    left, right = 82, 770
    values = [row[metric] for row in history]
    view.text(label, 55, y, "label", GREEN)
    if not values:
        return
    low, high = fixed or (min(0, min(values)), max(1, max(values)))
    if high == low:
        high += 1
    start, end = y + 34, y + height
    points = [(round(left + (right-left) * i / (DAYS - 1)),
               round(end - (end-start) * (v-low)/(high-low))) for i,v in enumerate(values)]
    for fraction in (0, .5, 1):
        pos = round(end - (end-start) * fraction)
        view.line(LINE, (left, pos), (right, pos))
        value = low + (high-low) * fraction
        tick = f"{value:.0%}" if fixed else f"{value:.0f}"
        view.text(tick, 53, pos-8, "tiny", MUTED)
    if low < 0 < high:
        zero = round(end - (end-start) * (-low)/(high-low))
        view.line("#a99c89", (left, zero), (right, zero))
    if len(points) > 1:
        pygame.draw.lines(view.surface, TEAL if fixed else BLUE, False, points, 3)
    view.circle(TEAL if fixed else BLUE, points[-1], 5)

def season_summary(view, history):
    view.box(PAPER, (24, 110, 788, 552), 15)
    view.text("30 days of operations", 53, 132, "value", GREEN)
    view.text("Daily closing results from this run", 55, 174, "body", MUTED)
    timeline(view, history, "total_profit", "Cumulative net profit ($)", 220, 134)
    timeline(view, history, "average_pet_happiness", "Average cat happiness to date", 380, 126, (0, 1))
    for day in (1, 10, 20, 30):
        view.text(str(day), 78 + round(688*(day-1)/(DAYS-1)), 519, "tiny", MUTED)
    view.text("DAILY LOUNGE PLAN", 55, 565, "tiny", GREEN)
    for i, row in enumerate(history):
        view.box(AMBER if row["lounge_resting"] else MINT, (55 + 24 * i, 591, 20, 17), 4)
    view.text("Open", 56, 622, "small", GREEN)
    view.box(MINT, (101, 628, 14, 10), 2)
    view.text("Resting", 142, 622, "small", BROWN)
    view.box(AMBER, (206, 628, 14, 10), 2)

