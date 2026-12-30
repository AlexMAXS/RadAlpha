"""仅对当前可见对象外推。情报与预测帧均不进入真实历史。"""

from math import dist, floor, ceil
from time import perf_counter

import numpy as np
import torch

from .core import State


class Intel:
    def __init__(self):
        self.memory = {}
        self.expansions = set()
        self.previous = {}
        self.streak = 0
        self.last = -1e9
        self.flags = set()
        self.urgent = False
        self.mode = ""

    def update(self, s):
        from collections import Counter

        trigger = False
        for t, home, units in s.events:
            groups = Counter()
            current = {}
            flags = set()
            for uid, z, x, y, kind in units:
                if kind in ("air", "inf", "vehicle"):
                    groups[kind, z] += 1
                    if home:
                        current[uid] = (x - home[0], y - home[1])
                if kind in ("air", "super"):
                    flags.add(kind)
                if kind in ("tech", "super"):
                    self.memory[kind, z] = (1, t, 90)
                if kind in ("miner", "refinery") and (kind, uid) not in self.expansions:
                    self.expansions.add((kind, uid))
                    self.memory[kind, z] = (1, t, 90)
            for key, n in groups.items():
                self.memory[key] = (n, t, 30)
            same = [i for i in current if i in self.previous and dist(current[i], (0, 0)) <= 20]

            def center(points):
                return tuple(sum(points[i][k] for i in same) / len(same) for k in range(2))

            approaching = len(same) >= 6 and dist(center(current), (0, 0)) < dist(
                center(self.previous), (0, 0)
            )
            self.streak = self.streak + 1 if approaching else 0
            if self.streak >= 2:
                self.memory["mass", 0] = (1, t, 15)
                self.direction = center(current)
                flags.add("mass")
            self.previous = current
            trigger |= bool(flags - self.flags)
            self.flags = flags
        now = s["time_s"]
        counts = Counter()
        for key, (n, t, ttl) in list(self.memory.items()):
            w = 1 - (now - t) / ttl
            if w <= 0:
                del self.memory[key]
            else:
                counts[key[0]] += w * n
        danger = s["danger"] >= 0.5 or counts["mass"] > 0
        air = counts["air"] > s["aa"]
        urgent = (bool(danger), air, "super" in self.flags)
        self.changed = trigger or urgent != self.urgent or now - self.last >= 45
        if self.changed:
            self.last = now
            self.urgent = urgent
            self.mode, self.preferred = next(
                (name, actions)
                for cond, name, actions in (
                    (air, "aa", [12, 14]),
                    (danger, "defend", [14, 26, 27, 12]),
                    (urgent[2], "assault", [15, 19, 21]),
                    (counts["miner"] + counts["refinery"], "raid", [13, 23, 25]),
                    (counts["tech"], "rush", [11, 15, 20]),
                    (not (counts["inf"] + counts["vehicle"] + counts["air"]) and s["army"], "scout", [13]),
                    (s["refineries"] < 2, "economy", [2, 3, 9]),
                    (s["factories"] and not s["tech"], "tech", [6, 7]),
                    (True, "pressure", [10, 11, 15, 18]),
                )
                if cond
            )
        return self.preferred


def predict(s, action, approach):
    f = s.forecast
    v = s.values.copy()
    grid = list(s.grid)
    v["time_s"] += 3
    if 2 <= action <= 12:
        cost, seconds = f["production"][str(action)]
        if seconds <= 0:
            raise ValueError("duration")
        v["cash"] = max(0, v["cash"] - cost * min(1, 3 / seconds))
        v["build_busy" if action <= 8 else "infantry_busy" if action == 10 else "vehicle_busy"] = 1
    goals = {i: (x, y) for i, x, y in f["moves"].get(str(action), [])}
    home = f["home"]
    width, height = f["size"]

    def index(p):
        return 12 * (min(3, int(4 * p[0] / width)) + 4 * min(3, int(4 * p[1] / height)))

    near = 0
    if "visible" in f:
        known = set(map(tuple, f["visible"])) - set(map(tuple, f["blocked"]))
    for uid, side, x, y, speed, value in f["units"]:
        p = (x, y)
        goal = (home if approach else None) if side else goals.get(uid)
        if goal and speed:
            if "endpoints" in f:
                p = f["endpoints"]["enemy" if side else str(action)][str(uid)]
            else:
                d = dist(p, goal)
                steps = min(d, 3 * speed)
                for j in range(1, ceil(steps * 2) + 1):
                    frac = min(steps, j / 2) / max(d, 1e-9)
                    tile = (floor(x + (goal[0] - x) * frac), floor(y + (goal[1] - y) * frac))
                    if tile not in known:
                        break
                    p = tile
            grid[index((x, y)) + side] -= value
            grid[index(p) + side] += value
        if side and dist(p, home) <= 14:
            near += 1
    v["danger"] = min(1, (near + f.get("fixed_near", 0)) / 8)
    return State(v, s.mask, tuple(grid)).encode()


@torch.inference_mode()
def decide(actor, s, obs):
    started = perf_counter()
    policy = actor.model.policy
    policy.set_training_mode(False)
    x = torch.as_tensor(obs[None], device=actor.model.device)
    z = policy.get_distribution(x, action_masks=s.masks()[None]).distribution.logits[0].cpu().numpy().copy()
    z[~s.masks()] = -np.inf
    fast = int(z.argmax())
    preferred = actor.intel.update(s)
    if actor.strategy:
        z[preferred] += 0.35
    base = int(z.argmax())
    urgent = bool(s["visible_enemy"] or actor.intel.changed)
    k = 6 if urgent else 3
    ids = [int(i) for i in np.argsort(-z, kind="stable") if s.mask[i]]
    candidates = list(dict.fromkeys([fast, base] + ids))[:k]
    now = perf_counter()
    interval = 3 / max(1, actor.game_speed)
    deadline = min(
        started + interval - 0.05, now + min(0.4 if urgent else 0.08, interval * (0.4 if urgent else 0.1))
    )
    log = dict(
        mode=actor.intel.mode,
        changed=actor.intel.changed,
        fast=fast,
        base=base,
        candidates=candidates,
        search=actor.search,
        policy_ms=1000 * (now - started),
    )

    def finish(reason, chosen=base):
        elapsed = perf_counter() - started
        if elapsed >= interval:
            chosen = 0
            reason = "deadline"
        log.update(action=chosen, reason=reason, total_ms=elapsed * 1000)
        actor.trace.append(log)
        return chosen

    if not actor.search or len(candidates) == 1:
        return finish("fast")
    if not s.forecast:
        return finish("missing_view")
    batch = []
    try:
        for a in candidates:
            for approach in (False, True):
                if perf_counter() >= deadline:
                    return finish("budget")
                batch.append(np.concatenate((obs[226:], predict(s, a, approach))))
        if perf_counter() >= deadline:
            return finish("budget")
        values = (
            policy.predict_values(torch.as_tensor(np.stack(batch), device=x.device))
            .cpu()
            .numpy()
            .reshape(-1, 2)
        )
    except (KeyError, TypeError, ValueError, RuntimeError, ArithmeticError):
        return finish("invalid_prediction")
    if perf_counter() >= deadline:
        return finish("late")
    if not np.isfinite(values).all():
        return finish("invalid_value")
    prior = z[candidates] - np.logaddexp.reduce(z)
    scores = dict(zip(candidates, (-0.00015 + 0.999 * values.mean(axis=1) + 0.02 * prior).tolist()))
    log["scores"] = scores
    best = max(sorted(scores), key=scores.get)
    return finish("scored", best if scores[best] > scores[base] + 0.01 else base)
