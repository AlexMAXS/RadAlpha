"""Python / Node 共用的版本化观测、动作和对局协议。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA_ID = "redalpha-v2.0-226x4-30"
PROTOCOL = 2
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Action(IntEnum):
    WAIT = 0
    DEPLOY = 1
    POWER = 2
    REFINERY = 3
    BARRACKS = 4
    FACTORY = 5
    RADAR = 6
    TECH = 7
    DEFENSE = 8
    MINER = 9
    INFANTRY = 10
    TANK = 11
    AA = 12
    SCOUT = 13
    GUARD = 14
    ADVANCE = 15
    RETREAT = 16
    REPAIR = 17
    FOCUS_ARMY = 18
    BREAK_YARD = 19
    BREAK_FACTORY = 20
    BREAK_POWER = 21
    BREAK_REFINERY = 22
    RAID_MINER = 23
    HALF_PUSH = 24
    SPLIT_RAID = 25
    INTERCEPT = 26
    SAVE_MINER = 27
    RECALL_HALF = 28
    PULL_WOUNDED = 29


ACTION_LABELS = (
    "保持计划",
    "展开基地车",
    "建设电厂",
    "建设矿场",
    "建设兵营",
    "建设战车工厂",
    "建设雷达",
    "建设科技中心",
    "建设防御设施",
    "生产矿车",
    "训练步兵",
    "生产主战坦克",
    "生产对空单位",
    "侦察未知区域",
    "集结守卫基地",
    "推进游戏部队",
    "撤回游戏部队",
    "维修基地建筑",
    "集火主力",
    "攻建造厂",
    "攻战车厂",
    "攻电厂",
    "攻矿场",
    "袭矿车",
    "半队推进",
    "双线袭矿",
    "拦截",
    "救矿车",
    "召回半队",
    "撤伤兵",
)
N_ACTIONS = len(Action)

# 只包含己方数据，以及由游戏可见性接口返回的敌方信息。
# 顺序、缩放和 ID 是模型协议；不能悄悄改动后继续加载旧模型。
FEATURES: tuple[tuple[str, float], ...] = (
    ("cash", 30000),
    ("power", 500),
    ("mcv", 2),
    ("base", 2),
    ("power_plants", 8),
    ("refineries", 6),
    ("miners", 12),
    ("barracks", 5),
    ("factories", 5),
    ("radar", 2),
    ("tech", 2),
    ("defenses", 12),
    ("infantry", 40),
    ("tanks", 30),
    ("aa", 20),
    ("army", 60),
    ("asset_value", 60000),
    ("base_health", 1),
    ("enemy_infantry", 40),
    ("enemy_tanks", 30),
    ("enemy_air", 20),
    ("enemy_structures", 30),
    ("enemy_value", 60000),
    ("visible_enemy", 1),
    ("danger", 1),
    ("intel_age", 120),
    ("build_busy", 1),
    ("infantry_busy", 1),
    ("vehicle_busy", 1),
    ("exploration", 1),
    ("time_s", 1800),
    ("faction", 1),
    ("own_combat_value", 40000),
    ("unit_health", 1),
)
GRID_SCALES = (12000, 12000, 6000, 6000, 12, 12, 6, 6, 3, 3, 1, 1) * 16
FRAME_FEATURES = 226
HISTORY = 4
POLICY_FEATURES = FRAME_FEATURES * HISTORY
N_FEATURES = POLICY_FEATURES
SCALES = np.array([s for _, s in FEATURES] + list(GRID_SCALES))


def finite(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("协议数值必须为有限数字")
    return float(x)


@dataclass(frozen=True)
class State:
    values: dict[str, float]
    mask: tuple[bool, ...]
    grid: tuple[float, ...]
    events: tuple = ()
    forecast: dict | None = None

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> "State":
        values: dict[str, float] = {}
        for name, _ in FEATURES:
            if name not in data:
                raise ValueError(f"观测缺少字段: {name}")
            value = finite(data[name])
            if not math.isfinite(value):
                raise ValueError(f"观测包含非有限值: {name}")
            values[name] = value
        mask = data.get("mask")
        if not isinstance(mask, (list, tuple)) or len(mask) != N_ACTIONS:
            raise ValueError("动作掩码长度与模型协议不符")
        if any(not isinstance(x, (bool, np.bool_)) for x in mask) or not mask[Action.WAIT]:
            raise ValueError("动作掩码必须为布尔值且 WAIT 必须合法")
        grid = data.get("grid")
        if not isinstance(grid, (tuple, list)) or len(grid) != 192:
            raise ValueError("grid 必须为192维")
        return cls(
            values,
            tuple(map(bool, mask)),
            tuple(map(finite, grid)),
            tuple(data.get("events", ())),
            data.get("forecast"),
        )

    def __getitem__(self, name: str) -> float:
        return self.values[name]

    def encode(self) -> np.ndarray:
        return np.clip(
            np.array([self.values[k] for k, _ in FEATURES] + list(self.grid)) / SCALES, -1, 1
        ).astype(np.float32)

    def masks(self) -> np.ndarray:
        return np.asarray(self.mask, dtype=np.bool_)


@dataclass(frozen=True)
class Exchange:
    dealt: float = 0
    taken: float = 0
    miner_dealt: float = 0
    refinery_dealt: float = 0

    @classmethod
    def parse(cls, x):
        values = [finite(x.get(k)) for k in cls.__annotations__]
        if min(values) < 0:
            raise ValueError("交换量不可为负")
        return cls(*values)


@dataclass(frozen=True)
class Frame:
    players: tuple[State, State]
    tick: int
    seconds: float
    terminal: bool
    truncated: bool
    outcome: str
    reason: str
    map_name: str
    executed: tuple[bool, bool]
    exchange: tuple[Exchange, Exchange]
    squads: tuple[int, ...] = ()

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> "Frame":
        if data.get("schema") != SCHEMA_ID:
            raise ValueError(f"桥接协议不匹配: {data.get('schema')!r}")
        players = data["players"]
        if len(players) != 2:
            raise ValueError("仅支持本地 1v1 对局")
        terminal, truncated = data["terminal"], data["truncated"]
        if type(terminal) is not bool or type(truncated) is not bool or (terminal and truncated):
            raise ValueError("非法结束标记")
        outcome = str(data["outcome"])
        if outcome not in ("ongoing", "win", "loss", "draw"):
            raise ValueError(f"无法识别的对局结果: {outcome}")
        if (terminal or truncated) != (outcome != "ongoing"):
            raise ValueError("结束标记和结果不一致")
        executed = data.get("executed", [True, True])
        if len(executed) != 2 or any(type(x) is not bool for x in executed):
            raise ValueError("执行回执格式不正确")
        tick, seconds = data["tick"], finite(data["seconds"])
        if type(tick) is not int or (
            data.get("reason") == "time_limit" and (not terminal or outcome != "draw")
        ):
            raise ValueError("v2 时间或终局标记不合法")
        if tick < 0 or seconds < 0 or not math.isfinite(seconds):
            raise ValueError("无效的游戏时间")
        if len(data.get("exchange", ())) != 2:
            raise ValueError("缺少双方交换账本")
        return cls(
            (State.parse(players[0]), State.parse(players[1])),
            tick,
            seconds,
            terminal,
            truncated,
            outcome,
            str(data.get("reason", "")),
            str(data.get("map_name", "")),
            (executed[0], executed[1]),
            tuple(Exchange.parse(x) for x in data["exchange"]),
            tuple(data.get("squads", ())),
        )

    @property
    def done(self) -> bool:
        return self.terminal or self.truncated


@dataclass(frozen=True)
class GameConfig:
    backend: str = "toy"
    mix_dir: str = ""
    maps: tuple[str, ...] = ("mp06t2.map",)
    faction: str = "random"
    opponent_faction: str = "random"
    decision_seconds: float = 3.0
    max_minutes: float = 20.0
    credits: int = 10000
    node: str = "node"
    timeout: float = 120.0
    starting_units: int = 0
    opening: str = "learn"
    opening_seconds: float = 420.0
    balanced_cycle: bool = False
    gamma: float = 0.999
    shaping: float = 0.10

    def validate(self, *, require_assets: bool = True) -> None:
        if self.backend not in ("toy", "chrono"):
            raise ValueError("backend 必须为 toy 或 chrono")
        if self.faction not in ("random", "allied", "soviet") or self.opponent_faction not in (
            "random",
            "allied",
            "soviet",
        ):
            raise ValueError("国家必须为 random/allied/soviet")
        if not self.maps or any(not m.strip() for m in self.maps):
            raise ValueError("至少配置一张地图")
        if not 0.5 <= self.decision_seconds <= 30 or not 0.1 <= self.max_minutes <= 120:
            raise ValueError("决策间隔 0.5～30 秒；对局时限 0.1～120 分钟")
        if not 1000 <= self.credits <= 100000 or not 0 <= self.starting_units <= 10:
            raise ValueError("起始资金/初始单位配置超出范围")
        if self.opening not in ("learn", "guided") or not 10 <= self.opening_seconds <= 1800:
            raise ValueError("开局模式为 learn/guided，引导时限为 10～1800 游戏秒")
        if not 0 < self.gamma <= 1 or not 0 <= self.shaping <= 0.1:
            raise ValueError("奖励参数不合法")
        if not 5 <= self.timeout <= 600:
            raise ValueError("桥接超时必须为 5～600 秒")
        if self.backend == "chrono" and require_assets:
            directory = Path(self.mix_dir).expanduser()
            if not self.mix_dir or not directory.is_dir():
                raise ValueError("真实红警2模式需要 --mix-dir 指向合法游戏 MIX 资源目录")

    def balanced_cases(self) -> list[dict[str, Any]]:
        """每个周期覆盖地图、双方国家和席位顺序；席位顺序不等于引擎固定出生点。"""
        first = ("allied", "soviet") if self.faction == "random" else (self.faction,)
        second = ("allied", "soviet") if self.opponent_faction == "random" else (self.opponent_faction,)
        return [
            {"map_name": m, "factions": [a, b], "swap_slots": swap}
            for a in first
            for b in second
            for m in sorted(self.maps)
            for swap in (False, True)
        ]

    def reset_spec(self, rng: np.random.Generator, seed: int | None = None) -> dict[str, Any]:
        def side(value: str) -> str:
            return value if value != "random" else str(rng.choice(["allied", "soviet"]))

        return {
            "rival_engine": "alpha",
            "seed": int(seed if seed is not None else rng.integers(0, 2**31 - 1)),
            "map_name": str(rng.choice(self.maps)),
            "factions": [side(self.faction), side(self.opponent_faction)],
            "swap_slots": bool(rng.integers(0, 2)),
            "decision_seconds": float(self.decision_seconds),
            "max_seconds": float(self.max_minutes * 60),
            "credits": int(self.credits),
            "starting_units": int(self.starting_units),
        }


@dataclass(frozen=True)
class RewardConfig:
    win: float
    speed: float
    timeout: float
    draw: float
    dealt: float
    dealt_cap: float
    time_rate: float
    time_cap: float
    taken: float = 0.000010
    taken_cap: float = 0.15
    loss: float = -1.0


REWARDS = {
    "v2": RewardConfig(1, 0, -0.45, -0.25, 0.000012, 0.18, 0.00005, 0.06),
    "v21": RewardConfig(1.20, 0.10, -0.70, -0.35, 0.000010, 0.15, 0.00008, np.inf),
}


class RewardLedger:
    def __init__(self, version="v2", max_seconds=1200, elapsed=0.0):
        self.cfg = REWARDS[version]
        self.max_seconds = max_seconds
        self.elapsed = elapsed
        self.total = np.zeros(3)
        self.caps = {}

    def step(self, exchange, dt, outcome="ongoing", reason="", shaping=0.10):
        c = self.cfg
        self.elapsed += dt
        limits = np.array([c.dealt_cap, c.taken_cap, c.time_cap])
        before = np.minimum(self.total, limits)
        self.total += [exchange.dealt * c.dealt, exchange.taken * c.taken, dt * c.time_rate]
        for k, hit in zip(("dealt", "taken", "time"), self.total >= limits):
            if hit:
                self.caps.setdefault(k, float(self.total[2] / c.time_rate))
        a, b, t = np.minimum(self.total, limits) - before
        z = {
            "win": c.win,
            "loss": c.loss,
            "draw": c.timeout if reason == "time_limit" else c.draw,
            "ongoing": 0,
        }[outcome]
        if outcome == "win" and c.speed and reason != "time_limit":
            z += c.speed * max(0, min(1, 1 - self.elapsed / self.max_seconds))
        return float(z + shaping / 0.10 * (a - b - t))
