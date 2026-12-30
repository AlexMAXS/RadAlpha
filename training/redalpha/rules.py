"""多风格的本地虚拟游戏基线；为训练提供可解释的初始对手和示范。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import Action, N_ACTIONS, State

STYLES = ("balanced", "rush", "economy", "defense", "tech")
RULE_NAMES = {
    "balanced": "均衡型",
    "rush": "快速推进型",
    "economy": "经济发展型",
    "defense": "基地防守型",
    "tech": "科技发展型",
    "random": "随机合法动作",
    "idle": "静止测试",
}


@dataclass(frozen=True)
class Style:
    miners: int
    army: int
    factory: int
    economy: float
    advance: float
    defense: float
    tech: float


PARAMETERS = {
    "balanced": Style(3, 5, 2, 1.0, 1.0, 1.0, 0.8),
    "rush": Style(2, 3, 1, 0.6, 1.8, 0.4, 0.25),
    "economy": Style(5, 8, 3, 2.2, 0.8, 0.8, 1.0),
    "defense": Style(3, 9, 2, 0.9, 0.45, 2.5, 0.6),
    "tech": Style(4, 6, 2, 1.1, 0.8, 0.9, 2.3),
}


def opening_ready(s: State) -> bool:
    return bool(
        s["base"]
        and s["power_plants"]
        and s["power"] >= 0
        and s["refineries"]
        and s["miners"] >= 2
        and s["barracks"]
        and s["factories"]
    )


def opening_action(s: State) -> int:
    """双方完全相同的基本经济开局，只执行真实合法生产/部署，不额外发资源。"""
    for action, required in (
        (Action.DEPLOY, not s["base"]),
        (Action.POWER, not s["power_plants"] or s["power"] < 0),
        (Action.REFINERY, not s["refineries"]),
        (Action.BARRACKS, not s["barracks"]),
        (Action.FACTORY, not s["factories"]),
        (Action.MINER, s["miners"] < 2),
    ):
        if required and s.mask[action]:
            return int(action)
    return int(Action.WAIT)


class RulePolicy:
    def __init__(self, style: str = "balanced"):
        if style not in RULE_NAMES:
            raise ValueError(f"未知规则对手: {style}")
        self.style = style
        self.name = f"rule:{style}"

    def act(self, state: State, rng: np.random.Generator, obs=None) -> int:
        mask = state.masks()
        s = state
        if self.style == "idle":
            return int(Action.WAIT)
        if self.style == "random":
            return int(rng.choice(np.flatnonzero(mask)))
        p = PARAMETERS[self.style]
        # 基础建造目标优先于随机策略，不依赖绝对隐藏敌方信息。
        for action, condition in (
            (Action.DEPLOY, s["base"] == 0),
            (Action.POWER, s["power_plants"] == 0 or s["power"] < 0),
            (Action.REFINERY, s["refineries"] == 0),
            (Action.BARRACKS, s["barracks"] == 0),
            (Action.FACTORY, s["factories"] == 0 and s["refineries"] > 0),
            (Action.MINER, s["miners"] < min(3, p.miners) and s["danger"] < 0.45),
        ):
            if condition and mask[action]:
                return int(action)
        if (
            self.style == "rush"
            and s["army"] >= p.army
            and s["danger"] < 0.55
            and mask[Action.ADVANCE]
            and rng.random() < 0.70
        ):
            return int(Action.ADVANCE)
        weights = np.zeros(N_ACTIONS, dtype=np.float64)
        weights[Action.WAIT] = 0.5
        weights[Action.POWER] = 6.0 if s["power"] < 30 else 0.15
        weights[Action.REFINERY] = p.economy * (3.6 if s["refineries"] < 2 else 0.1)
        weights[Action.MINER] = p.economy * (6.5 if s["miners"] < p.miners else 0.08)
        weights[Action.BARRACKS] = 0.7 if s["barracks"] < 2 and s["cash"] > 5000 else 0.05
        weights[Action.FACTORY] = 3.5 if s["factories"] < p.factory and s["cash"] > 2300 else 0.05
        weights[Action.RADAR] = p.tech * 2.8 if s["miners"] >= 2 else 0.10
        weights[Action.TECH] = p.tech * 3.6 if s["miners"] >= 2 else 0.10
        weights[Action.DEFENSE] = p.defense * (3.0 if s["danger"] > 0.25 or s["defenses"] < 2 else 0.12)
        weights[Action.INFANTRY] = 5.0 if s["infantry"] < 8 else 1.6
        weights[Action.TANK] = 6.6 if s["tanks"] < 12 else 3.0
        weights[Action.AA] = 8.0 if s["enemy_air"] > s["aa"] else 0.55
        weights[Action.SCOUT] = 2.0 if not s["visible_enemy"] and s["intel_age"] > 12 else 0.15
        weights[Action.GUARD] = p.defense * (8.0 if s["danger"] > 0.35 else 0.10)
        required = p.army
        weights[Action.ADVANCE] = p.advance * (
            9.0 if s["army"] >= required else 2.0 if s["army"] >= 2 else 0.25
        )
        if s["danger"] > 0.55:
            weights[Action.ADVANCE] *= 0.35
        weights[Action.RETREAT] = 4.0 if 0 < s["unit_health"] < 0.45 else 0.05
        weights[Action.REPAIR] = 5.0 if s["base_health"] < 0.75 else 0.4
        if s["cash"] > 10000:
            weights[Action.TANK] *= 1.7
            weights[Action.INFANTRY] *= 1.4
        weights *= mask
        return int(rng.choice(N_ACTIONS, p=weights / weights.sum()))


class TeacherPolicy(RulePolicy):
    def act(self, state, rng, obs=None):
        opening = opening_action(state)
        if opening:
            return opening
        weights = np.array([4, 6, 4, 2, 5, 6, 3, 4, 8, 8, 3, 4]) * state.masks()[18:]
        if weights.sum() and rng.random() < 0.45:
            return int(rng.choice(12, p=weights / weights.sum())) + 18
        return super().act(state, rng)


class SwitchingPolicy:
    def __init__(self, rng):
        self.at = int(rng.integers(90, 241))
        self.before, self.after = (("rush", "tech"), ("economy", "rush"), ("feint", "raid"))[
            int(rng.integers(3))
        ]
        self.name = f"switch:{self.before}-{self.after}@{self.at}"

    def act(self, state, rng, obs=None):
        mode = self.before if state["time_s"] < self.at else self.after
        if mode in ("feint", "raid"):
            for k in ((28, 24, 13) if mode == "feint" else (25, 23, 22, 13)):
                if state.mask[k]:
                    return k
            mode = "balanced"
        return RulePolicy(mode).act(state, rng)
