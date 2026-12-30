"""可复现的简化 RTS 实验场：只用于测试学习闭环，不是原版红警仿真。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from math import dist, floor
from collections import Counter
from functools import lru_cache

from .core import Action, Frame, SCHEMA_ID, N_ACTIONS

BUILD_COST = {
    Action.POWER: 800,
    Action.REFINERY: 2000,
    Action.BARRACKS: 500,
    Action.FACTORY: 2000,
    Action.RADAR: 1000,
    Action.TECH: 2000,
    Action.DEFENSE: 600,
}
UNIT_COST = {Action.MINER: 1400, Action.INFANTRY: 250, Action.TANK: 900, Action.AA: 600}
BUILD_FIELD = {
    Action.POWER: "power_plants",
    Action.REFINERY: "refineries",
    Action.BARRACKS: "barracks",
    Action.FACTORY: "factories",
    Action.RADAR: "radar",
    Action.TECH: "tech",
    Action.DEFENSE: "defenses",
}
UNIT_FIELD = {Action.MINER: "miners", Action.INFANTRY: "infantry", Action.TANK: "tanks", Action.AA: "aa"}


COST = {0: 3000, 1: 3000, **BUILD_COST, **UNIT_COST}
FIELDS = {0: "mcv", 1: "base", **BUILD_FIELD, **UNIT_FIELD}
CAPS = (0, 0, 8, 6, 4, 4, 1, 1, 12, 12, 64, 48, 32)
DURATION = (0, 0, 5, 9, 5, 9, 5, 9, 5, 6, 3.5, 6, 6)
SAMPLES = [(x, y) for y in range(0, 32, 2) for x in range(0, 32, 2)]


def zone(p):
    return int(p[0] // 8) + 4 * int(p[1] // 8)


@lru_cache(maxsize=1024)
def sight(p):
    x, y = p
    return {
        (i, j)
        for i in range(max(0, x - 6), min(32, x + 7))
        for j in range(max(0, y - 6), min(32, y + 7))
        if (i - x) ** 2 + (j - y) ** 2 <= 36
    }


@dataclass(eq=False)
class Unit:
    id: int
    kind: int
    pos: tuple
    hp: float
    order: str = "guard"
    dest: tuple | None = None
    target: int | None = None

    @property
    def tile(self):
        return tuple(map(floor, self.pos))

    @property
    def h(self):
        return self.hp / (500 if 1 <= self.kind <= 8 else 100)

    @property
    def value(self):
        return COST[self.kind] * self.h

    @property
    def speed(self):
        return 1 if self.kind == 10 else 2

    def move(self, p, dt):
        f = min(1, self.speed * dt / max(1e-8, dist(self.pos, p)))
        self.pos = tuple(x + (y - x) * f for x, y in zip(self.pos, p))


class Side:
    def __init__(self, home, faction, cash):
        self.home = home
        self.faction = faction
        self.cash = cash
        self.units = []
        self.jobs = {}
        self.explored = set()
        self.motion = self.scout = -100
        self.last = None
        self.reset_intel()

    def reset_intel(self):
        self.low = {}
        self.previous = set()
        self.seen = None
        self.events = []
        self.exchange = Counter(dealt=0, taken=0, miner_dealt=0, refinery_dealt=0)

    @property
    def counts(self):
        return Counter(u.kind for u in self.units)

    @property
    def power(self):
        c = self.counts
        return sum(c[k] * v for k, v in enumerate([0, 0, 120, -35, -10, -45, -30, -75, -15]))

    @property
    def alive(self):
        return any(u.kind <= 8 for u in self.units)

    @property
    def anchor(self):
        return (
            min(self.units, key=lambda u: ({1: 0, 0: 1}.get(u.kind, 2 if u.kind <= 8 else 3), u.id)).tile
            if self.units
            else self.home
        )

    def observe(self, other):
        self.visible = set().union(*(sight(u.tile) for u in self.units))
        self.explored.update(self.visible)
        self.enemy = [u for u in other.units if u.tile in self.visible]

    def sample(self, t):
        if self.enemy:
            self.seen = t
        categories = {3: "refinery", 7: "tech", 9: "miner", 10: "inf", 11: "vehicle", 12: "vehicle"}
        self.events.append(
            [
                t,
                self.anchor,
                [[u.id, zone(u.tile), *u.tile, categories.get(u.kind, "other")] for u in self.enemy],
            ]
        )
        keys = set()
        for side, units in enumerate((self.units, self.enemy)):
            for u in units:
                key = (side, u.id, u.kind)
                keys.add(key)
                low = self.low.get(key, 1)
                if key in self.previous:
                    d = COST[u.kind] * max(0, low - u.h)
                    self.exchange["dealt" if side else "taken"] += d * {9: 2, 3: 1.75, 1: 1.25, 0: 0}.get(
                        u.kind, 1
                    )
                    if side and u.kind in (3, 9):
                        self.exchange["miner_dealt" if u.kind == 9 else "refinery_dealt"] += d
                self.low[key] = min(low, u.h)
        self.previous = keys

    def plans(self, t):
        c = self.counts
        plans = {0: []}
        if c[0] and not c[1]:
            plans[1] = []
        for k, ready in enumerate(
            [1, c[2], c[2], c[3] and c[4], c[5], c[6], c[4], c[5] and c[3], c[4], c[5], c[5]], 2
        ):
            if (
                ready
                and (c[1] or k >= 9)
                and queue(k) not in self.jobs
                and self.cash >= COST[k]
                and c[k] < CAPS[k]
            ):
                plans[k] = []
        damaged = [u for u in self.units if 1 <= u.kind <= 8 and u.h < 0.9]
        if damaged and self.cash >= 200:
            plans[17] = [(min(damaged, key=lambda u: u.h), "repair", None)]
        m = [u for u in self.units if u.kind >= 10][:64]
        if not m or t - self.motion < 4:
            return plans
        home = self.anchor
        n = len(m)
        half = (n + 1) // 2
        fast = sorted(m, key=lambda u: -u.speed)[: min(6, (n + 2) // 3)]
        far = sorted([u for u in m if dist(home, u.tile) > 9], key=lambda u: -dist(home, u.tile))

        def nearest(units, p=m[0].tile):
            return min(units, key=lambda u: (dist(p, u.tile), u.id), default=None)

        def issue(k, team, goal, mode="attack"):
            if goal is None:
                return
            if team is None:
                team = sorted(m, key=lambda u: dist(u.tile, goal.tile))[:half]
            if team:
                plans.setdefault(k, []).extend((u, mode, goal) for u in team)

        def explore(u):
            start = (31 - self.home[0],) * 2
            if start not in self.explored and dist(start, u.tile) > 5:
                return start
            return max(
                (p for p in SAMPLES if dist(p, u.tile) >= 7),
                key=lambda p: 80 * (p not in self.explored) + dist(p, home) - abs(dist(u.tile, p) - 20),
                default=None,
            )

        def rally(team):
            if not team:
                return None
            return next(
                (
                    (x, y)
                    for r in range(2, 11)
                    for y in range(home[1] - r, home[1] + r + 1)
                    for x in range(home[0] - r, home[0] + r + 1)
                    if max(abs(x - home[0]), abs(y - home[1])) == r
                    and (x, y) in self.visible
                    and not any(u.kind <= 8 and u.tile == (x, y) for u in self.units + self.enemy)
                ),
                None,
            )

        combat = [u for u in self.enemy if u.kind >= 10]
        near = nearest(combat, home)
        danger = near and dist(near.tile, home) <= 14
        if t - self.scout >= 10:
            issue(13, fast[:1], explore(fast[0]), "move")
        if far or danger:
            issue(14, m, rally(m) or home, "advance")
        if far:
            issue(16, m, rally(m) or home, "move")
        ranked = sorted(
            self.enemy,
            key=lambda u: dist(u.tile, m[0].tile)
            - ({1: 55, 9: -8}.get(u.kind, 42 if 1 <= u.kind <= 8 else 18)),
        )
        if ranked:
            issue(15, m, ranked[0])
        else:
            issue(15, m, explore(m[0]), "advance")
        issue(18, m, nearest(combat))
        for k, kind in enumerate((1, 5, 2, 3), 19):
            issue(k, m, nearest([u for u in self.enemy if u.kind == kind]))
        miner = nearest([u for u in self.enemy if u.kind == 9], fast[0].tile)
        if n >= 2:
            issue(23, fast, miner)
        if n >= 4:
            issue(24, None, next((u for u in ranked if 1 <= u.kind <= 8), None))
        if n >= 6 and miner and 22 in plans:
            issue(25, fast, miner)
            issue(25, [u for u in m if u not in fast], plans[22][0][2])
        if (c[0] or c[1]) and danger:
            issue(26, None, near)
        pairs = [(dist(u.tile, v.tile), u.id, v.id, v) for u in self.units if u.kind == 9 for v in combat]
        if pairs and min(pairs)[0] <= 8:
            issue(27, None, min(pairs)[3])
        if self.alive:
            if n >= 4 and len(far) >= half:
                issue(28, far[:half], rally(far), "advance")
            hurt = [u for u in far if u.h < 0.45]
            issue(29, hurt, rally(hurt), "move")
        if t - self.motion < 10:
            plans.pop(self.last, None)
        return plans


def queue(k):
    return "build" if k <= 8 else "infantry" if k == 10 else "vehicle"


class ToyBackend:
    name = "toy"

    def spawn(self, s, k):
        self.uid += 1
        pos = s.home
        if 1 <= k <= 8:
            occupied = {u.tile for u in s.units if u.kind <= 8}
            pos = min(
                ((x, y) for y in range(32) for x in range(32) if (x, y) not in occupied),
                key=lambda p: dist(p, s.home),
            )
        s.units.append(Unit(self.uid, k, pos, 500 if 1 <= k <= 8 else 100))

    def reset(self, spec):
        self.spec = spec
        self.squads = []
        self.uid = self.tick = self.seconds = 0
        self.trace = []
        self.ore = {(x, y): 100 for a in (8, 23) for x in range(a - 1, a + 2) for y in range(a - 1, a + 2)}
        self.sides = []
        for i, f in enumerate(spec["factions"]):
            s = Side((27, 27) if i ^ spec["swap_slots"] else (4, 4), f, spec["credits"])
            self.sides.append(s)
            self.spawn(s, 0)
            for _ in range(spec["starting_units"]):
                self.spawn(s, 10)
        return self.rebase()

    def rebase(self):
        for i, s in enumerate(self.sides):
            s.reset_intel()
            s.observe(self.sides[1 - i])
            s.sample(self.seconds)
        return self.snapshot([True, True])

    def state(self, s):
        grid = [0.0] * 192
        for side, units in enumerate((s.units, s.enemy)):
            for u in units:
                k = 12 * zone(u.tile) + side
                if u.kind >= 10:
                    grid[k] += u.value
                if 1 <= u.kind <= 8:
                    grid[k + 4] += 1
                if u.kind == 9:
                    grid[k + 6] += 1
                if u.kind == 3:
                    grid[k + 8] += 1
        for p in SAMPLES:
            k = zone(p) * 12
            if p in s.explored:
                grid[k + 11] += 1 / 16
            if p in s.visible and self.ore.get(p, 0) > 0:
                grid[k + 10] += 1 / 16
        c, e = s.counts, Counter(u.kind for u in s.enemy)
        army = [u for u in s.units if u.kind >= 10]
        buildings = [u for u in s.units if 1 <= u.kind <= 8] or [u for u in s.units if not u.kind]

        def health(units):
            return sum(u.h for u in units) / max(1, len(units))

        s.plan = s.plans(self.seconds)
        forecast = None
        if self.spec.get("search"):
            forecast = {
                "production": {str(k): [COST[k], DURATION[k]] for k in s.plan if 2 <= k <= 12},
                "home": s.anchor,
                "size": [32, 32],
                "visible": list(s.visible),
                "blocked": [u.tile for u in s.units + s.enemy if 1 <= u.kind <= 8],
                "units": [
                    [u.id, i, *u.tile, u.speed, u.value]
                    for i, units in enumerate((s.units, s.enemy))
                    for u in units
                    if u.kind >= 10
                ],
                "moves": {
                    str(k): [
                        [u.id, *(p.tile if isinstance(p, Unit) else p)]
                        for u, mode, p in orders
                        if mode != "repair"
                    ]
                    for k, orders in s.plan.items()
                },
            }
        return {
            **{v: c[k] for k, v in FIELDS.items()},
            **{q + "_busy": int(q in s.jobs) for q in ("build", "infantry", "vehicle")},
            "cash": s.cash,
            "power": s.power,
            "army": len(army),
            "asset_value": sum(u.value for u in s.units),
            "base_health": health(buildings),
            "enemy_infantry": e[10],
            "enemy_tanks": e[11] + e[12],
            "enemy_air": 0,
            "enemy_structures": sum(e[k] for k in range(1, 9)),
            "enemy_value": sum(u.value for u in s.enemy),
            "visible_enemy": int(bool(s.enemy)),
            "danger": min(1, sum(u.kind >= 10 and dist(u.tile, s.anchor) <= 14 for u in s.enemy) / 8),
            "intel_age": 120 if s.seen is None else self.seconds - s.seen,
            "exploration": sum(grid[11::12]) / 16,
            "time_s": self.seconds,
            "faction": -1 if s.faction == "allied" else 1,
            "own_combat_value": sum(u.value for u in army),
            "unit_health": health(army),
            "mask": [i in s.plan for i in range(N_ACTIONS)],
            "grid": grid,
            "events": s.events,
            "forecast": forecast,
        }

    def snapshot(self, valid):
        a, b = [s.alive for s in self.sides]
        reason = (
            "game_finished"
            if not (a and b)
            else "time_limit" if self.seconds >= self.spec["max_seconds"] else ""
        )
        self.frame = Frame.parse(
            dict(
                schema=SCHEMA_ID,
                players=[self.state(s) for s in self.sides],
                exchange=[s.exchange for s in self.sides],
                squads=getattr(self, "squads", []),
                tick=self.tick,
                seconds=self.seconds,
                terminal=bool(reason),
                truncated=False,
                outcome=("win" if a else "loss") if a != b else "draw" if reason else "ongoing",
                reason=reason,
                map_name=self.spec["map_name"],
                executed=valid,
            )
        )
        return self.frame

    def command(self, s, k):
        s.exchange = Counter(dealt=0, taken=0, miner_dealt=0, refinery_dealt=0)
        s.events = []
        if k not in s.plan:
            return False
        if k == 1:
            s.units.remove(next(u for u in s.units if u.kind == 0))
            self.spawn(s, 1)
        elif 2 <= k <= 12:
            s.cash -= COST[k]
            s.jobs[queue(k)] = [k, DURATION[k]]
        elif k == 17:
            s.cash -= 200
            s.plan[k][0][0].hp += 40
        elif k:
            s.motion = self.seconds
            s.last = k
            if k == 13:
                s.scout = self.seconds
            for u, mode, p in s.plan[k]:
                u.order = mode
                u.dest = p.tile if mode == "attack" else p
                u.target = p.id if mode == "attack" else None
        return True

    def advance(self, dt):
        damage = Counter()
        moves = []
        for s in self.sides:
            c = s.counts
            for q, (k, left) in list(s.jobs.items()):
                if not c[1 if q == "build" else 4 if q == "infantry" else 5]:
                    del s.jobs[q]
                    continue
                left -= dt * (0.55 if s.power < 0 else 1)
                if left <= 0:
                    self.spawn(s, k)
                    if k == 3:
                        self.spawn(s, 9)
                    del s.jobs[q]
                else:
                    s.jobs[q][1] = left
            gathered = 0
            for u in s.units:
                if u.kind == 9 and c[3]:
                    if self.ore.get(u.tile):
                        if int((self.seconds + dt) / 3) > int(self.seconds / 3):
                            self.ore[u.tile] -= 1
                            gathered += 1
                    else:
                        p = min(
                            (p for p in s.visible if self.ore.get(p)),
                            key=lambda p: (dist(u.tile, p), p[1], p[0]),
                            default=None,
                        )
                        if p:
                            moves.append((u, p))
                if u.kind < 10:
                    continue
                target = None
                if u.target:
                    target = next((v for v in s.enemy if v.id == u.target), None)
                    if target:
                        u.dest = target.tile
                    else:
                        u.target = None
                        u.order = "move"
                elif u.order in ("guard", "advance"):
                    target = min(s.enemy, key=lambda v: (dist(u.tile, v.tile), v.id), default=None)
                if target and dist(u.tile, target.tile) <= 3:
                    damage[target] += 10 * dt
                elif u.dest:
                    moves.append((u, u.dest))
            s.cash = min(100000, s.cash + 108 * min(gathered, 3 * c[3]))
        for u, p in moves:
            u.move(p, dt)
        for u, d in damage.items():
            u.hp -= d
        self.seconds += dt
        self.tick += 1
        for s in self.sides:
            s.units = [u for u in s.units if u.hp > 0]
        for i, s in enumerate(self.sides):
            s.observe(self.sides[1 - i])
            s.sample(self.seconds)

    def step(self, first, second):
        if self.frame.done:
            raise RuntimeError("episode ended")
        self.squads = list(
            Counter(
                (mode, p.id if isinstance(p, Unit) else p) for u, mode, p in self.sides[0].plan.get(first, [])
            ).values()
        )
        valid = [self.command(s, k) for s, k in zip(self.sides, (first, second))]
        end = min(self.spec["max_seconds"], self.seconds + self.spec["decision_seconds"])
        while self.seconds < end and all(s.alive for s in self.sides):
            self.advance(min(1, end - self.seconds))
        self.trace.append(dict(tick=self.tick, actions=[first, second], executed=valid))
        return self.snapshot(valid)

    def save_replay(self, directory: Path) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"toy_{self.spec['seed']}_{self.tick}.json"
        target.write_text(
            json.dumps(
                {"backend": "toy", "spec": self.spec, "trace": self.trace}, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )
        return str(target.resolve())

    def close(self) -> None:
        self.frame = None
