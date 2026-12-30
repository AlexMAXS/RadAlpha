"""正式进化计划、不可混用的地图划分、精确 PPO 决策预算。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import tomllib
from typing import Any

from .core import GameConfig, PROJECT_ROOT


RULES = ("rule:balanced", "rule:rush", "rule:economy", "rule:defense", "rule:tech")
DEV_MAPS = {"simple-1v1-no-preview.map", "water-1v1-no-preview.map"}
MAP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*\.map$", re.IGNORECASE)


@dataclass(frozen=True)
class EvolutionPlan:
    target_new_steps: int = 1_000_000
    workers: int = 4
    n_steps: int = 250
    batch_size: int = 250
    checkpoint_every: int = 10_000
    snapshot_every: int = 20_000
    validation_every: int = 100_000
    validation_maps: tuple[str, ...] = ("mp02t2.map", "mp21s2.map")
    holdout_maps: tuple[str, ...] = ("mp29u2.map", "mp31s2.map")
    validation_opponents: tuple[str, ...] = RULES
    validation_repetitions: int = 3
    holdout_repetitions: int = 10
    head_to_head_repetitions: int = 1
    promotion_margin: float = 0.025
    map_tolerance: float = 0.10
    max_invalid_rate: float = 0.01
    head_to_head_threshold: float = 0.50
    seed: int = 20261206
    validation_seed: int = 34001
    holdout_seed: int = 934001
    seed_checkpoint: str = "runs/chrono_v2/best.zip"
    device: str = "cpu"
    torch_threads: int = 1

    @property
    def rollout(self) -> int:
        return self.workers * self.n_steps

    def validate(self, game: GameConfig) -> None:
        game.validate(require_assets=False)
        if game.backend != "chrono":
            raise ValueError("正式进化训练只允许 chrono 真实游戏后端，禁止 TOY")
        if not game.balanced_cycle:
            raise ValueError("正式训练必须开启 balanced_cycle")
        if (game.faction, game.opponent_faction) != ("random", "random"):
            raise ValueError("正式进化要求均衡双方盟军/苏军")
        if game.max_minutes < 12 or game.starting_units != 0:
            raise ValueError("本版正式陆战要求至少12游戏分钟、双方仅初始基地车")
        maps = [tuple(game.maps), self.validation_maps, self.holdout_maps]
        if len(maps[0]) < 3 or not maps[1] or not maps[2]:
            raise ValueError("至少3张训练地图、1张验证地图及1张留出地图")
        names = [name.lower() for group in maps for name in group]
        if len(set(names)) != len(names):
            raise ValueError("训练、验证、最终留出地图必须相互独立且各自不重复")
        for name in names:
            if not MAP_NAME.fullmatch(name) or name in DEV_MAPS or "no-preview" in name:
                raise ValueError(f"正式训练禁止开发测试地图或非法地图文件名: {name}")
        if self.workers not in (1, 2, 4, 8) or self.n_steps < 16 or self.batch_size < 2:
            raise ValueError("正式进化 workers 为1/2/4/8，rollout及batch应有效")
        if self.rollout % self.batch_size:
            raise ValueError("batch_size 必须整除 workers×n_steps")
        for name in ("target_new_steps", "checkpoint_every", "snapshot_every", "validation_every"):
            value = getattr(self, name)
            if value <= 0 or value % self.rollout:
                raise ValueError(f"{name} 必须是完整 rollout({self.rollout}) 的正整数倍")
        if self.snapshot_every % self.checkpoint_every or self.validation_every % self.checkpoint_every:
            raise ValueError("联赛快照和验证间隔必须对齐持久化检查点")
        if self.snapshot_every > self.target_new_steps or self.validation_every > self.target_new_steps:
            raise ValueError("联赛快照/验证间隔不能超过训练目标")
        if len(set(self.validation_opponents)) != len(self.validation_opponents) or set(self.validation_opponents) != set(RULES):
            raise ValueError("正式冠军筛选必须使用五个固定规则AI；弱对手只用于训练")
        if not all(1 <= value <= 20 for value in (
                self.validation_repetitions, self.holdout_repetitions, self.head_to_head_repetitions)):
            raise ValueError("每组合评估重复次数1～20")
        if not 0 <= self.promotion_margin <= 1 or not 0 <= self.map_tolerance <= 1 \
                or not 0 <= self.max_invalid_rate <= 1 or not 0.5 <= self.head_to_head_threshold <= 1:
            raise ValueError("冠军晋级阈值不合法")
        if self.device not in ("cpu", "cuda", "auto") or not 1 <= self.torch_threads <= 16:
            raise ValueError("训练设备或线程数不合法")
        seeds = (self.seed, self.validation_seed, self.holdout_seed)
        if len(set(seeds)) != 3 or any(not 0 <= s < 2**31 - 100000 for s in seeds):
            raise ValueError("训练、验证、留出种子必须独立")
        if min(abs(a-b) for i, a in enumerate(seeds) for b in seeds[i+1:]) < 10000:
            raise ValueError("三套 Python 种子区间过近")

    def summary(self, game: GameConfig) -> dict[str, Any]:
        return {"backend": game.backend, "new_decisions": self.target_new_steps, "rollout": self.rollout,
                "rollout_count": self.target_new_steps // self.rollout,
                "workers": self.workers, "maps": {"train": list(game.maps),
                    "validation": list(self.validation_maps), "holdout": list(self.holdout_maps)},
                "guided": game.opening, "opponents": list(self.validation_opponents),
                "validation_cases": len(self.validation_maps) * 4 * len(self.validation_opponents) * self.validation_repetitions,
                "holdout_cases": len(self.holdout_maps) * 4 * len(self.validation_opponents) * self.holdout_repetitions,
                "checkpoint_every": self.checkpoint_every, "snapshot_every": self.snapshot_every,
                "validation_every": self.validation_every}


def load_plan(path: Path, mix_override: str = "", workers_override: int | None = None):
    path = path.expanduser().resolve()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    game_data = dict(data["game"])
    plan_data = dict(data["evolution"])
    if "maps" not in game_data or not isinstance(game_data["maps"], list):
        raise ValueError("[game].maps 必须为地图数组")
    game_data["maps"] = tuple(game_data["maps"])
    if mix_override:
        game_data["mix_dir"] = str(Path(mix_override).expanduser().resolve())
    elif game_data.get("mix_dir"):
        supplied = Path(game_data["mix_dir"]).expanduser()
        game_data["mix_dir"] = str((supplied if supplied.is_absolute() else path.parent / supplied).resolve())
    for key in ("validation_maps", "holdout_maps", "validation_opponents"):
        if key not in plan_data or not isinstance(plan_data[key], list):
            raise ValueError(f"[evolution].{key} 必须为数组")
        plan_data[key] = tuple(plan_data[key])
    raw_seed = Path(plan_data.get("seed_checkpoint", EvolutionPlan.seed_checkpoint)).expanduser()
    plan_data["seed_checkpoint"] = str((raw_seed if raw_seed.is_absolute() else path.parent / raw_seed).resolve())
    if workers_override is not None:
        plan_data["workers"] = workers_override
    game, plan = GameConfig(**game_data), EvolutionPlan(**plan_data)
    plan.validate(game)
    return game, plan


def digest_json(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=True, sort_keys=True,
                        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def plan_signature(game: GameConfig, plan: EvolutionPlan, assets_fingerprint: str, seed_sha: str) -> str:
    # Paths may move with identical assets/checkpoint content. Rules, maps and budget may not.
    g = asdict(game)
    p = asdict(plan)
    g.pop("mix_dir", None)
    g.pop("node", None)
    p.pop("seed_checkpoint", None)
    return digest_json({"version": "redalpha-evolution-v2.0", "game": g, "plan": p,
                        "assets_fingerprint": assets_fingerprint, "seed_sha256": seed_sha})
