"""Illustrated cafe and the DQN decision panel."""
import math
import pygame
from environment import ACTIONS, DAYS, SHIFT_NAMES

SIZE = (1180, 730)
INK = "#253d34"
MUTED = "#53675c"
PAPER = "#fff9ed"
CREAM = "#ece9de"
GREEN = "#254f43"
MINT = "#dce8d6"
GOLD = "#e8b169"
RED = "#974f48"
WOOD = "#935e48"
CAT_COLORS = ("#e9a365", "#a5b0ac", "#f2e4d6")
CATS = ("Miso", "Bean", "Mochi")
COATS = ("#517e72", "#b65e53", "#76668e", "#b08043", "#55768b", "#995d71")
DOOR = (757, 279)
REGISTER = (670, 344)
BREW = (487, 343)
TABLES = ((400, 450), (495, 450), (590, 450), (400, 560), (495, 560), (590, 560))
CAT_SPOTS = ((125, 462), (258, 489), (187, 555))

def lerp(a, b, fraction):
    fraction = max(0, min(1, fraction))
    return tuple(round(x + (y - x) * fraction) for x, y in zip(a, b))

def location(queue, slot):
    if queue == "door":
        return DOOR
    if queue == "lobby":
        if slot < 12:
            return 674 + 43 * (slot % 3), 395 + 52 * (slot // 3)
        return 360 + 36 * ((slot - 12) % 12), 620
    x, y = TABLES[(slot // 2) % len(TABLES)]
    return x + (-26 if slot % 2 == 0 else 26), y + (20 if slot < 12 else -29)

def guest_position(x, y, occupied):
    """Give each visible guest a clear footprint, including at shared waypoints."""
    def free(px, py):
        return (41 <= px <= 791 and 277 <= py <= 637
                and all(abs(px - ox) >= 25 or abs(py - oy) >= 32 for ox, oy in occupied))

    if free(x, y):
        return x, y
    for radius in range(1, 19):
        for horizontal in range(-radius, radius + 1):
            vertical = radius - abs(horizontal)
            for side in (1, -1):
                px, py = x + horizontal * 25, y + side * vertical * 32
                if free(px, py):
                    return px, py
    return x, y

class CafeView:
    def __init__(self, surface):
        self.surface = surface
        self.fonts = {
            name: pygame.font.SysFont(family, size, bold=bold)
            for name, family, size, bold in [
                ("tiny", "segoeui,dejavusans,arial", 13, True),
                ("small", "segoeui,dejavusans,arial", 15, False),
                ("body", "segoeui,dejavusans,arial", 17, False),
                ("label", "segoeui,dejavusans,arial", 17, True),
                ("value", "georgia,dejavuserif,serif", 31, True),
                ("title", "georgia,dejavuserif,serif", 48, True),
                ("action", "georgia,dejavuserif,serif", 24, True),
            ]
        }

    def box(self, color, bounds, radius=0):
        pygame.draw.rect(self.surface, color, bounds, border_radius=radius)

    def oval(self, color, bounds):
        pygame.draw.ellipse(self.surface, color, bounds)

    def circle(self, color, center, radius):
        pygame.draw.circle(self.surface, color, center, radius)

    def line(self, color, a, b, width=1):
        pygame.draw.line(self.surface, color, a, b, width)

    def text(self, value, x, y, style="body", color=INK):
        self.surface.blit(self.fonts[style].render(str(value), True, color), (x, y))

    def cup(self, x, y, body=PAPER):
        pygame.draw.ellipse(self.surface, "#79513d", (x + 2, y - 3, 8, 8), width=2)
        self.box("#79513d", (x - 8, y - 6, 14, 12), 3)
        self.box(body, (x - 7, y - 5, 12, 10), 3)
        self.oval("#80533c", (x - 5, y - 4, 8, 3))

    def plant(self, x, y, size=1):
        self.box("#b96e50", (x - 9 * size, y - 11 * size, 18 * size, 13 * size), 4)
        for dx, dy in ((-12, -30), (3, -38), (12, -25)):
            tip = (x + dx * size, y + dy * size)
            self.line("#66875a", (x, y - 10 * size), tip, 3)
            self.oval("#72955f", (tip[0] - 8 * size, tip[1] - 4 * size, 16 * size, 8 * size))

    def room(self, stock, shift, t, cleanliness, price=6):
        sky, glow, hill = (("#a9cfcb", "#fff0ad", "#84ad8b"),
                           ("#b7cadf", "#ffdd92", "#7f9ba0"),
                           ("#566983", "#ffcf96", "#465770"))[shift]
        self.box("#c6baaa", (24, 116, 788, 556), 24)
        self.box("#e8cbb2", (24, 110, 788, 552), 23)
        self.box("#dec79f", (24, 277, 788, 385), 22)
        self.box("#a67755", (24, 278, 788, 7))
        for row, y in enumerate(range(309, 653, 38)):
            self.line("#cfaf88", (35, y), (799, y))
            for x in range(91 + (row % 2) * 51, 799, 107):
                self.line("#cfaf88", (x, y - 24), (x, y))
                self.line("#ebd4ad", (x + 5, y + 6), (min(799, x + 34), y + 6))

        self.box("#885d4b", (56, 137, 259, 124), 13)
        self.box(sky, (63, 144, 245, 108), 8)
        self.circle(glow, ((102, 190, 266)[shift], (169, 166, 179)[shift]), 15)
        if shift == 2:
            for i, (x, y) in enumerate(((80, 155), (118, 176), (158, 153), (205, 173), (292, 153))):
                radius = 2 if math.sin(t * 2 + i) > 0.30 else 1
                self.circle("#f0dbb6", (x, y), radius)
        else:
            x = 68 + round(198 * ((t / 28) % 1))
            self.oval("#d5e1db", (x, 176, 35, 8))
            self.oval("#d5e1db", (x + 9, 171, 18, 11))
        self.oval(hill, (65, 204, 241, 45))
        for i, x in enumerate((87, 128, 173, 217, 271)):
            y = 226 - (i % 3) * 4
            self.box(("#6b8b78" if shift != 2 else "#394f67"), (x, y - 12, 26, 32), 4)
            for offset in (5, 15):
                self.box(glow, (x + offset, y - 5, 4, 6), 1)
        self.line("#885d4b", (183, 144), (183, 252), 5)
        self.line("#885d4b", (65, 194), (306, 194), 5)
        self.box(WOOD, (50, 250, 272, 10), 4)
        for x in (365, 455, 545, 630):
            self.line("#826853", (x, 110), (x, 140), 2)
            self.oval("#fff0bf", (x - 13, 144, 26, 10))
            self.oval("#49685a", (x - 17, 136, 34, 13))

        self.box(GREEN, (401, 169, 200, 55), 9)
        self.text("COFFEE & CAT TREATS", 422, 175, "tiny", PAPER)
        self.line("#9ab5a2", (422, 197), (578, 197))
        self.text("House coffee", 422, 201, "small", PAPER)
        self.text(f"${price}", 560, 201, "small", PAPER)
        self.box("#63816f", (730, 151, 57, 132), 8)
        self.box(sky, (738, 160, 41, 70), 5)
        self.box("#d9c69b", (738, 253, 41, 19), 3)
        self.circle(GOLD, (742, 240), 4)
        self.text("ENTRY", 737, 127, "tiny")
        self.plant(696, 266)
        self.box("#a47556", (134, 296, 156, 28), 8)
        self.box("#5d806c", (132, 289, 160, 21), 8)
        for x, color in ((149, "#db9f69"), (243, "#c5806c")):
            self.box(color, (x, 290, 34, 17), 6)
        self.plant(69, 327)

        self.box("#bf8b64", (347, 271, 287, 64), 10)
        self.box("#7f5544", (341, 264, 299, 17), 6)
        for x in range(357, 630, 12):
            self.line("#a87459", (x, 284), (x, 327), 2)
        self.box("#3b6258", (557, 231, 53, 35), 6)
        self.box("#a2b6a8", (564, 237, 39, 11), 3)
        self.line(PAPER, (580, 251), (580, 258), 3)
        self.cup(580, 262)
        for i in range(3):
            drift = (t * .7 + i / 3) % 1
            self.circle("#e8ead6", (580 + round(math.sin(drift * 6) * 4),
                                       254 - round(drift * 13)), max(1, round(3 * (1 - drift))))
        self.box("#b6d0c5", (366, 237, 99, 29), 6)
        self.line("#e0eee3", (370, 242), (458, 242), 2)
        for i in range(6):
            if stock > i * 6:
                x = 375 + 14 * i
                self.oval(("#d29b63", "#a66b48")[i % 2], (x, 250, 11, 9))
        self.box("#855e50", (643, 284, 69, 46), 7)
        self.box("#42645b", (657, 261, 32, 26), 6)
        self.box("#cedfc9", (663, 266, 20, 9), 2)

        self.oval("#849975", (46, 378, 288, 248))
        self.oval("#a7b991", (53, 386, 274, 233))
        self.oval("#b9c9a4", (63, 395, 252, 216))
        self.box("#734e42", (67, 352, 55, 11), 4)
        self.line("#ad7855", (93, 365), (93, 406), 8)
        self.box("#8e5e48", (74, 400, 43, 14), 4)
        self.plant(303, 385)
        self.text("CAT LOUNGE", 138, 395, "tiny", GREEN)
        ball = 160 + round(math.sin(t * 2.7) * 15)
        self.circle("#bd7858", (ball, 517), 7)
        self.line("#f3c584", (ball - 3, 515), (ball + 6, 520), 2)

        for x, y in TABLES:
            self.oval("#b29876", (x - 39, y + 4, 78, 29))
            self.box("#729382", (x - 38, y - 38, 21, 20), 7)
            self.box("#729382", (x + 17, y - 38, 21, 20), 7)
            self.box("#729382", (x - 38, y + 10, 21, 22), 7)
            self.box("#729382", (x + 17, y + 10, 21, 22), 7)
            self.oval("#8a5b47", (x - 27, y - 14, 54, 39))
            self.oval("#be8964", (x - 27, y - 17, 54, 36))
            self.oval("#e1b88d", (x - 21, y - 13, 42, 26))
            self.oval("#f4dab5", (x - 6, y - 4, 12, 8))
        self.text("ORDER LINE", 672, 365, "tiny", MUTED)
        for i in range(12):
            x, y = location("lobby", i)
            self.oval("#c9a880", (x - 13, y + 14, 26, 7))
        scuffs = ((347, 386), (645, 462), (543, 383), (715, 587), (330, 605),
                  (495, 613), (651, 541), (347, 529), (716, 337), (325, 457))
        for x, y in scuffs[:round((1 - cleanliness) * len(scuffs))]:
            self.oval("#af8e6c", (x - 6, y - 1, 17, 6))
            self.circle("#9e8060", (x + 12, y - 3), 2)

    def cat(self, x, y, index, state, t):
        color = CAT_COLORS[index]
        ground = y
        beat = t * 3.4 + index * 2
        if state == "Playing":
            x += round(math.sin(beat) * 15)
            y -= round(max(0, math.sin(beat)) ** 2 * 13)
        if state == "Eating":
            y += round(math.sin(t * 14) * 2)
        self.oval("#8fa17f", (x - 31, ground + 13, 60, 12))
        tail = (x + 32, y - 4 + round(math.sin(beat * 2) * 6))
        self.line(color, (x + 16, y + 7), (x + 26, y + 4), 8)
        self.line(color, (x + 26, y + 4), tail, 7)
        self.circle(color, tail, 4)
        self.oval(color, (x - 24, y - 7, 53, 27))
        self.oval(PAPER, (x - 14, y + 5, 33, 14))
        for outer, tip, inner in ((-25, -24, -10), (9, 8, -5)):
            pygame.draw.polygon(self.surface, color, [(x + outer, y - 8),
                                 (x + tip, y - 27), (x + inner, y - 15)])
            direction = 1 if outer < 0 else -1
            pygame.draw.polygon(self.surface, "#cb887e", [(x + outer + 3 * direction, y - 12),
                                 (x + tip + 2 * direction, y - 22),
                                 (x + inner - 4 * direction, y - 15)])
        self.oval(color, (x - 25, y - 19, 34, 28))
        blink = state in ("Sleeping", "Resting") or (t + index / 3) % 3.2 > 3.05
        for eye in (x - 17, x):
            if blink:
                self.line(INK, (eye - 2, y - 6), (eye + 2, y - 6), 2)
            else:
                self.circle(INK, (eye, y - 6), 2)
        self.circle("#b97669", (x - 8, y), 3)
        if state == "Eating":
            self.oval("#a7654b", (x - 43, y + 6, 22, 10))
            self.oval(GOLD, (x - 41, y + 5, 18, 6))
            for i in range(2):
                lift = (t * 2 + .5 * i) % 1
                self.circle(GOLD, (x - 27 + round(lift * (6 + i * 3)),
                                   y + 4 - round(lift * 15)), 2)
        self.text(CATS[index], x - 24, y + 24, "tiny", GREEN)
        if state == "Sleeping":
            for i in range(2):
                lift = (t * .65 + .5 * i) % 1
                self.text("z", x + 17 + round(lift * 17), y - 20 - round(lift * 24), "tiny", GREEN)

    def person(self, x, y, identity, t, walking=False, seated=False, worker=False,
               manager=False, cleaning=False):
        coat = "#b4742c" if cleaning else "#315c4e" if worker else COATS[identity % len(COATS)]
        hair = ("#503c37", "#3d3330", "#734b36", "#a7724c")[identity % 4]
        skin = ("#e4b18a", "#a97156", "#efc9a9")[identity % 3]
        self.oval("#b29070", (x - 12, y + 12, 24, 7))
        stride = round(5 * math.sin(t * 14 + identity)) if walking else 0
        y -= abs(stride) // 2
        for side in (-1, 1):
            foot = (x + side * (4 + stride), y + (11 if seated else 17) - side * stride // 3)
            self.line("#514843", (x + 3 * side, y + 8), foot, 5)
            self.box("#413a34", (foot[0] - 2, foot[1], 6, 3), 1)
            self.line(coat, (x + side * 7, y - 1), (x + side * 10, y + 6 - side * stride), 4)
        self.box(coat, (x - 10, y - 5, 20, 20), 6)
        if worker:
            self.box("#e7d6b6" if manager else "#bacab0", (x - 6, y + 2, 12, 9), 3)
        self.circle(hair, (x, y - 10), 9)
        self.circle(skin, (x, y - 7), 7)
        self.box(hair, (x - 7, y - 16, 14, 5), 3)
        self.circle(INK, (x + 3, y - 8), 1)

    def bubble(self, x, y, label, color, offset=0):
        width = self.fonts["tiny"].size(label)[0] + 14
        x = min(802 - width, max(34, x - width // 2))
        y = y - 43 - offset
        self.box(color, (x, y, width, 21), 7)
        self.text(label, x + 7, y + 2, "tiny", PAPER)

    def guest(self, route, info, phase, t, occupied):
        start = location(route.from_queue, route.from_slot)
        end = location(route.to_queue, route.to_slot)
        waiting = location("lobby", route.from_slot) if route.from_queue == "door" else start
        guest_id = route.guest_id
        age, limit = info["order_status"].get(guest_id, (0, 1))
        x, y = lerp(start, waiting, phase / .14)
        seated = route.from_queue == "seat"
        walking = route.from_queue == "door" and phase < .14
        badge = ""
        station_active = False
        origin = waiting
        seat = location("seat", route.seat_slot) if route.seat_slot is not None else None
        seat_time = 0.0
        pay_pulse, pay_station = info["pay_events"].get(guest_id, (0, 0))
        pay_time = .62 + .072 * pay_pulse
        if route.ordered:
            order_pulse, order_station = info["order_events"][guest_id]
            order_start = .13 + .10 * order_pulse
            order_done = order_start + .08
            counter = (BREW[0] - 17 + 27 * order_station, BREW[1])
            if order_start <= phase < order_done:
                x, y = lerp(waiting, counter, (phase - order_start) / .044)
                walking = phase < order_start + .044
                station_active = not walking
            elif phase >= order_done:
                badge = "cup"
                cat_index = info["interactions"].get(guest_id)
                travel = .06
                if cat_index is not None:
                    cat_x, cat_y = CAT_SPOTS[cat_index]
                    play = (cat_x + 49, cat_y + 10)
                    if phase < order_done + .06:
                        x, y = lerp(counter, play, (phase - order_done) / .06)
                        walking = True
                    elif phase < order_done + .19:
                        x, y = play
                        badge = "play"
                        walking = False
                    else:
                        x, y = lerp(play, seat, (phase - order_done - .19) / .06)
                        walking = phase < order_done + .25
                    travel = .25
                    origin = play if order_done + travel > pay_time else seat
                else:
                    x, y = lerp(counter, seat, (phase - order_done) / travel)
                    walking = phase < order_done + travel
                    origin = seat
                seat_time = order_done + travel
                seated = phase >= seat_time
        elif seated:
            age, limit = info["pay_status"][guest_id]
            badge = "pay" if age >= 0 else "cup"
            origin = start

        if route.outcome == "paid" and phase >= pay_time:
            register = (REGISTER[0] + 27 * pay_station, REGISTER[1])
            seated = False
            if phase < pay_time + .067:
                x, y = lerp(origin, register, (phase - pay_time) / .038)
                walking = phase < pay_time + .038
                station_active = not walking
                badge = ""
            elif phase < min(1, pay_time + .19):
                # Leave the service point before the next guest reaches it.
                exit_lane = (DOOR[0] + (guest_id % 3 - 1) * 12, DOOR[1])
                x, y = lerp((register[0] + 23, register[1] - 14), exit_lane,
                            (phase - pay_time - .067) / .113)
                walking, badge = True, "paid"
            else:
                return
        elif route.outcome in ("unserved", "unpaid") and phase >= .82:
            if phase >= .99:
                return
            x, y = lerp(seat if seat is not None else waiting, DOOR, (phase - .82) / .17)
            seated, walking, badge = False, True, "review"
        elif route.outcome == "waiting" and route.to_queue == "lobby" and phase > .70:
            x, y = lerp((x, y), end, (phase - .70) / .24)
            walking = phase < .94 and waiting != end

        if seated:
            x, y = seat
        elif not station_active:
            x, y = guest_position(x, y, occupied)
            occupied.append((x, y))
        self.person(x, y, guest_id, t, walking=walking, seated=seated)
        if seated and badge in ("cup", "pay"):
            sip = max(0, math.sin(t * 5 + guest_id)) ** 5
            self.cup(x + 13 - round(sip * 4), y + 5 - round(sip * 10))
        elif badge == "cup":
            self.cup(x + 12, y - 16)
        elif badge == "play":
            self.bubble(x + 9, y, "Cat play", GREEN)
            self.circle(GOLD, (x - 13, y + 1 + round(math.sin(t * 13) * 4)), 4)
        elif badge == "paid":
            self.bubble(657 - 35 * (guest_id % 3), y + 14, f"+${info['price']}", GREEN)
        elif badge == "review":
            self.bubble(max(746, x), y, "1 star", RED)
        ordering = route.from_queue != "seat" and not route.ordered and badge != "review"
        if ordering or badge == "pay":
            remaining = max(0, 1 - (age + phase) / limit)
            self.box("#634f43", (x - 11, y - 23, 22, 4), 2)
            tone = "#8fb16f" if remaining > .6 else "#e6a658" if remaining > .3 else "#b36259"
            self.box(tone, (x - 11, y - 23, max(2, round(22 * remaining)), 4), 2)

    def employees(self, info, phase, t):
        if not info:
            return
        stations = {"service": (470, 309), "checkout": (676, 313), "care": (246, 429),
                    "clean": (339, 529)}
        labels = {"service": "Brew bar", "checkout": "Register", "care": "Cat care",
                  "clean": "Cleaning"}
        completed = {"service": info["served"], "checkout": info["paid"], "care": len(info["cared"]),
                     "clean": info["cleaned"]}
        counts = {}
        assignments = [(i, job, False) for i, job in enumerate(info["staff_roles"])]
        if info["manager_job"]:
            assignments.append((3, info["manager_job"], True))
        for identity, role, manager in assignments:
            x, y = stations[role]
            slot = counts.get(role, 0)
            counts[role] = slot + 1
            x, y = lerp((347, 345), (x + 27 * slot, y), phase / .17)
            y += round(math.sin(t * 9 + identity) * 2)
            if role == "clean" and phase >= .17:
                x += round(math.sin(t * 4) * 17)
                self.oval("#f6d392", (x - 30, y + 9, 72, 23))
                self.oval("#e3bf83", (x - 27, y + 11, 65, 18))
            self.person(x, y, identity, t, walking=phase < .17, worker=True, manager=manager,
                        cleaning=role == "clean")
            events = info["order_events"] if role == "service" else info["pay_events"]
            if role in ("service", "checkout"):
                start, period = (.13, .10) if role == "service" else (.62, .072)
                active = any(lane == slot and .034 <= phase - (start + period * pulse) <= period - .01
                             for pulse, lane in events.values())
            else:
                active = completed[role] and .19 <= phase <= .95
            if active:
                px = x + 12 + round(5 * math.sin(phase * 14))
                if role == "service":
                    self.cup(px, y + 2)
                elif role == "checkout":
                    self.box(PAPER, (px - 3, y - 1, 8, 11), 1)
                    self.line(GREEN, (px - 2, y + 2), (px + 3, y + 2))
                    if math.sin(t * 16) > .2:
                        self.line(GOLD, (px + 10, y - 9), (px + 10, y - 3), 2)
                        self.line(GOLD, (px + 7, y - 6), (px + 13, y - 6), 2)
                elif role == "clean":
                    sweep = round(math.sin(t * 12) * 17)
                    floor_x = x + 23 + sweep
                    self.line("#70432f", (x + 9, y - 17), (floor_x, y + 22), 5)
                    self.box("#7c502d", (floor_x - 12, y + 19, 24, 10), 3)
                    self.box(GOLD, (floor_x - 10, y + 20, 20, 7), 2)
                    for offset in (-11, 9, 15):
                        self.circle("#fff1bd", (floor_x + offset, y + 15 - abs(sweep) // 2), 3)
                else:
                    self.oval(GOLD, (px - 4, y + 4, 15, 7))
            elif role == "service" and not completed["service"] and .25 <= phase <= .90:
                # A visual counter-prep loop. This is separate from the cleaning action.
                hand = x + 11 + round(6 * math.sin(t * 11))
                self.line("#b99672", (x + 3, y + 2), (hand, y + 7), 3)
                self.box("#bad0bd", (hand - 4, y + 3, 9, 5), 2)
        for role in counts:
            x, y = stations[role]
            out_of_stock = (role == "service" and info["stock_at_open"] == 0
                            and info["stock_after_shift"] == 0 and not info["served"])
            label = "SWEEPING" if role == "clean" else "Sold out" if out_of_stock else labels[role]
            tone = "#965420" if role == "clean" else RED if out_of_stock else GREEN
            self.bubble(x, y + 73 if role == "clean" else y + 63, label, tone)

    def dashboard(self, env, info, phase, paused):
        self.box(GREEN, (834, 110, 322, 149), 17)
        self.text(info.get("controller_label", "DQN MANAGER") if info else "CAFE MANAGER",
                  854, 124, "tiny", MINT)
        self.text(ACTIONS[info["action"]] if info else "Opening the cafe", 854, 150, "action", PAPER)
        if info:
            self.text(f"{info['opening_queue']} waiting to order   /   {info['opening_due']} to pay",
                      854, 190, "small", PAPER)
            if info["stock_at_open"] == info["stock_after_shift"] == 0 and not info["served"]:
                reason = ("Out of stock / Cash too low to restock" if info["cash_at_open"] < 2
                          else "Out of stock / No orders served")
                self.text(reason, 854, 219, "small", "#ffcd9e")
            else:
                self.text(f"{info['served']} ordered    {info['paid']} paid    {len(info['fed'])} cats fed",
                          854, 219, "label", MINT)
            if info["interactions"]:
                self.text(f"{len(info['interactions'])} cat visits / cats tire faster", 854, 240, "tiny", PAPER)
            elif info.get("rest_disappointed_shift"):
                self.text(f"{info['rest_disappointed_shift']} paid guests missed cat visits", 854, 240, "tiny", PAPER)

        self.box(PAPER, (834, 272, 322, 123), 17)
        self.text("STORE RATING", 854, 285, "tiny", MUTED)
        rating = info["rating_before"] if info and phase < .77 else env.rating
        self.text(f"{rating:.2f} / 5", 854, 306, "value")
        if info and info["abandoned"] and phase >= .70:
            change = env.rating - info["rating_before"]
            self.text(f"{info['missed_service']} unserved   /   {info['missed_checkout']} unpaid",
                      854, 358, "small", RED)
            if phase >= .77:
                self.text(f"{change:+.2f} stars", 1058, 358, "small", RED if change < 0 else GREEN)
        elif info and info["abandoned"]:
            self.text("Closing soon" if info["closing"] else "Guests reaching patience limit",
                      854, 358, "small", MUTED)
        else:
            self.text("1-star reviews when guests leave unserved", 854, 358, "small", MUTED)
        for i in range(5):
            x = 1020 + i * 23
            points = [(round(x + (9 if j % 2 == 0 else 4) * math.cos(j * math.pi / 5 - math.pi / 2)),
                       round(330 + (9 if j % 2 == 0 else 4) * math.sin(j * math.pi / 5 - math.pi / 2)))
                      for j in range(10)]
            pygame.draw.polygon(self.surface, "#dcd5c7", points)
            fill = max(0, min(1, rating - i))
            if fill:
                old_clip = self.surface.get_clip()
                self.surface.set_clip((x - 9, 320, round(19 * fill), 21))
                pygame.draw.polygon(self.surface, "#c58b48", points)
                self.surface.set_clip(old_clip)

        self.box(PAPER, (834, 409, 322, 120), 17)
        self.text("CASH", 854, 423, "tiny", MUTED)
        self.text(f"${env.cash}", 854, 446, "value")
        self.text("PROFIT", 1010, 423, "tiny", MUTED)
        self.text(f"${env.profit}", 1010, 446, "value")
        self.text(f"Stock {env.stock}   Food {env.feed}   Staff {env.staff}   Clean {env.cleanliness:.0%}",
                  854, 493, "small", MUTED)
        self.text(f"Cats {env.averages()[0]:.0%}   /   Bills due ${env.debt}", 854, 510, "tiny", MUTED)

        self.box(MINT, (834, 542, 322, 120), 17)
        if paused and info and info.get("price_choices"):
            self.text("DAILY DECISIONS / Q VALUES", 854, 553, "tiny", GREEN)
            for rank, (label, score) in enumerate(info["price_choices"]):
                self.text(label, 854, 577 + rank * 23, "small", GREEN)
                self.text(f"{score:+.2f}", 1084, 577 + rank * 23, "small", GREEN)
        elif paused and info and info["q_choices"]:
            self.text("MODEL PREFERENCES  /  Q VALUES", 854, 553, "tiny", GREEN)
            for rank, (action, score) in enumerate(info["q_choices"]):
                self.text(ACTIONS[action], 854, 577 + rank * 23, "small", GREEN)
                self.text(f"{score:+.2f}", 1084, 577 + rank * 23, "small", GREEN)
        elif info:
            self.text("SHIFT LEDGER", 854, 553, "tiny", GREEN)
            self.text(f"Sales +${info['revenue']}    Costs -${info['purchase'] + info['payroll'] + info['overhead']}",
                      854, 581, "label", GREEN)
            self.text(f"Wait {info['average_wait']:.2f} shifts    Lost {info['unserved_lost']} order / {info['unpaid_lost']} pay",
                      854, 618, "small", MUTED)
            if info.get("reputation_feedback"):
                note = ("Rating carried to next day" if info.get("closing") and info["day"] < DAYS
                        else f"{info['arrivals_today']} new guests this shift")
                self.text(f"Recent {info['recent_rating']:.2f} stars / {note}",
                          854, 641, "tiny", GREEN)
        else:
            self.text("Waiting for the first shift", 854, 572, "small", MUTED)

    def draw(self, env, info, flow, phase, t, paused):
        self.surface.fill(CREAM)
        self.text("Paw & Pour", 26, 11, "title")
        self.text({"normal": "Normal traffic", "lunch-rush": "Lunch rush",
                   "checkout-rush": "Evening checkout rush"}[env.scenario], 30, 71, "body", MUTED)
        self.box(GREEN, (881, 34, 275, 44), 14)
        day, shift = (info["day"], info["shift"]) if info else (1, 0)
        self.text(f"DAY {day:02d} / {DAYS}   /   {SHIFT_NAMES[shift]}", 900, 44, "label", PAPER)
        cleanliness = env.cleanliness
        if info and info["cleaned"]:
            progress = max(0, min(1, (phase - .32) / .54))
            cleanliness = info["opening_cleanliness"] + (cleanliness - info["opening_cleanliness"]) * progress
        self.room(env.stock, shift, t, cleanliness, info["price"] if info else env.price)
        if info and info.get("lounge_resting"):
            self.box("#ead29a", (104, 388, 192, 28), 8)
            self.text("CAT LOUNGE / RESTING", 120, 394, "tiny", "#724f2e")
        fed = info["fed"] if info and phase > .38 else ()
        cared = info["cared"] if info and phase > .38 else ()
        playing = {cat for guest, cat in info["interactions"].items()
                   if .27 <= phase - .10 * info["order_events"][guest][0] <= .40} if info else set()
        for index, ((x, y), cat) in enumerate(zip(CAT_SPOTS, env.cats)):
            state = ("Playing" if index in playing else "Eating" if index in fed else "Resting" if index in cared
                     else "Sleeping" if cat.fatigue > .37 or (info and info.get("lounge_resting")) else "Playing")
            self.cat(x, y, index, state, t)
        self.employees(info, phase, t)
        if info:
            occupied = [location("seat", route.seat_slot) for route in flow.routes
                        if route.seat_slot is not None]
            occupied += [(BREW[0] - 17 + 27 * i, BREW[1]) for i in range(3)]
            occupied += [(REGISTER[0] + 27 * i, REGISTER[1]) for i in range(3)]
            for route in flow.routes:
                self.guest(route, info, phase, t, occupied)
        self.dashboard(env, info, phase, paused)
        status = "Run complete" if env.day == DAYS and phase >= 1 else "Paused" if paused else "Cafe running"
        self.text(status, 28, 688, "label", GREEN)
        if info and info["cleaned"]:
            self.box("#efd59c", (148, 681, 304, 35), 10)
            self.text(f"CLEANING    {info['opening_cleanliness']:.0%} to {env.cleanliness:.0%}",
                      164, 689, "label", "#714418")
        self.text("Space  Pause / play     Right  Next shift     R  Restart     Esc  Quit",
                  660, 690, "small", MUTED)


