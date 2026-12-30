"""可信本地模型的持久化、版本检查与冻结对手选择。"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import numpy as np
from sb3_contrib import MaskablePPO

from .core import SCHEMA_ID, Action, State
from .recurrent import SCHEMA_RECURRENT, STATE_VERSION, MaskedRecurrentPPO
from .rules import RulePolicy, STYLES, SwitchingPolicy

PROTOCOL_META = dict(
    protocol=2, frame_features=226, history=4, policy_features=904, actions=30, reward_version=2
)


class Actor(Protocol):
    name: str

    def act(self, state: State, rng: np.random.Generator, obs=None) -> int: ...


def model_path(p: str | Path) -> Path:
    path = Path(p).expanduser().resolve()
    return path if path.suffix == ".zip" else path.with_suffix(".zip")


def meta_path(p: str | Path) -> Path:
    return model_path(p).with_suffix(".meta.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def read_meta(path: str | Path, backend: str | None = None) -> dict[str, Any]:
    p = model_path(path)
    if not p.is_file() or not meta_path(p).is_file():
        raise ValueError(f"模型或配套 .meta.json 不存在: {p}")
    meta = json.loads(meta_path(p).read_text(encoding="utf-8"))
    if meta.get("schema") == SCHEMA_RECURRENT:
        if (
            meta.get("algorithm") != "MaskedRecurrentPPO"
            or meta.get("arch") != "recurrent"
            or type(meta.get("memory_dim")) is not int or meta["memory_dim"] < 1
            or type(meta.get("window")) is not int or meta["window"] < 1
            or type(meta.get("transformer")) is not bool
            or type(meta.get("state_version")) is not int or meta["state_version"] != STATE_VERSION
        ):
            raise ValueError("记忆架构元数据或状态版本不符")
    elif (meta.get("schema") != SCHEMA_ID or meta.get("algorithm") != "MaskablePPO"
          or meta.get("arch", "mlp") != "mlp"):
        raise ValueError(
            f"收到 {meta.get('schema')}，要求 {SCHEMA_ID}。请用 v1 环境运行旧模型或新建 v2 训练目录"
        )
    if (
        any(meta.get(k) != v for k, v in PROTOCOL_META.items())
        or not meta.get("decision_seconds")
        or not 0 < meta.get("gamma", 0) <= 1
    ):
        raise ValueError("模型缺少 v2 协议维度、奖励版本或时间参数，请重新训练")
    if backend is not None and meta.get("backend") != backend:
        raise ValueError(f"模型属于 {meta.get('backend')}，不能直接用于 {backend}；演示模型不是红警2模型")
    return meta


def save_model(model: MaskablePPO, target: str | Path, backend: str, **extra: Any) -> Path:
    p = model_path(target)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.stem}.{uuid4().hex}.zip"
    model.save(str(tmp))
    metadata = {
        "schema": SCHEMA_ID,
        "algorithm": "MaskablePPO",
        "arch": "mlp",
        "backend": backend,
        "num_timesteps": int(model.num_timesteps),
        "gamma": float(model.gamma),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256_file(tmp),
        **extra,
        **PROTOCOL_META,
        "decision_seconds": extra.get("game_config", {}).get("decision_seconds", 3.0),
    }
    if isinstance(model, MaskedRecurrentPPO):
        cfg = model.memory_config
        metadata.update(schema=SCHEMA_RECURRENT, algorithm="MaskedRecurrentPPO", arch="recurrent",
                        memory_dim=cfg.memory_dim, window=cfg.window, transformer=cfg.transformer,
                        state_version=STATE_VERSION)
    # 先落盘元数据、再发布完整 zip，联赛不用读取正在写入的模型。
    write_json(meta_path(p), metadata)
    tmp.replace(p)
    return p


def load_model(
    path: str | Path,
    backend: str,
    *,
    env: Any = None,
    device: str = "cpu",
    rollout_overrides: dict[str, int] | None = None,
) -> MaskablePPO:
    # SB3 模型是含序列化 Python 对象的本地文件。只加载本人/可信来源生成的 checkpoint。
    p = model_path(path)
    meta = read_meta(p, backend)
    if meta.get("sha256") != sha256_file(p):
        raise ValueError("模型 ZIP 与元数据校验值不一致；请使用完整保存的模型和配套元数据")
    overrides = rollout_overrides or {}
    if set(overrides) - {"n_steps", "batch_size", "seed"}:
        raise ValueError("只允许调整 rollout、批量及种子，不改变模型网络")
    from .devices import resolve

    device = resolve(device)
    algorithm = MaskedRecurrentPPO if meta["algorithm"] == "MaskedRecurrentPPO" else MaskablePPO
    model = algorithm.load(str(p), env=env, device=device, **overrides)
    if isinstance(model, MaskedRecurrentPPO):
        cfg = model.policy.memory_config
        if cfg != model.memory_config or any(getattr(cfg, k) != meta[k] for k in ("memory_dim", "window", "transformer")):
            raise ValueError("模型实际记忆架构与元数据不符")
    if model.observation_space.shape != (904,) or model.action_space.n != 30 or model.gamma != meta["gamma"]:
        raise ValueError("模型实际空间或折扣与 v2 元数据不符")
    if env is None:
        model._checkpoint_digest = meta["sha256"]
        model._decision_seconds = meta["decision_seconds"]
    return model


class ModelActor:
    def __init__(self, model: MaskablePPO, name: str = "model", *, deterministic: bool = True):
        self.model, self.name, self.deterministic = model, name, deterministic
        self.strategy = self.search = False
        self.reset()

    def reset(self):
        from .thinking import Intel

        reset = getattr(self.model, "reset_state", None)
        if callable(reset):
            reset()
        self.intel = Intel()
        self.trace = []
        self.game_speed = 1.0

    def act(self, state: State, rng: np.random.Generator, obs=None) -> int:
        if obs is None or obs.shape != (904,):
            raise ValueError("v2 模型需要 4 帧 904 维观测")
        if self.search or self.strategy:
            if isinstance(self.model, MaskedRecurrentPPO):
                raise ValueError("记忆架构首轮不支持 thinking/search")
            from .thinking import decide

            return decide(self, state, obs)
        action, _ = self.model.predict(obs, action_masks=state.masks(), deterministic=self.deterministic)
        return int(np.asarray(action).item())


def rival_engine(spec: str, backend: str) -> str:
    if spec != "supalosa":
        return "alpha"
    if backend != "chrono":
        raise ValueError("supalosa 对手仅支持 chrono 后端，不能使用 toy 后端")
    return "supalosa"


class SupalosaOpponent:
    """The worker controls this player on every tick. WAIT only fills the wire slot."""

    name = "supalosa"

    def act(self, state: State, rng: np.random.Generator, obs=None) -> int:
        return int(Action.WAIT)


def get_actor(spec: str, backend: str) -> Actor:
    if spec == "supalosa":
        raise ValueError("supalosa 仅可作为 chrono 对手，不能作为主控玩家")
    if spec.startswith("rule:"):
        return RulePolicy(spec[5:])
    return ModelActor(load_model(spec, backend), name=model_path(spec).stem)


POOL_V21 = {
    "supalosa": 0.25,
    "rule": 0.15,
    "switching": 0.15,
    "best": 0.15,
    "latest": 0.10,
    "early": 0.10,
    "recent": 0.10,
}


class OpponentPool:
    """对手只在 reset 时替换；一场对局中始终冻结权重。"""

    def __init__(
        self,
        backend: str,
        mode: str,
        directory: str = "",
        enabled: bool = False,
        version="v2",
        best="",
        latest="",
    ):
        self.version = version
        self.category = ""
        if version == "v21":
            rival_engine("supalosa", backend)
            self.models = {"best": model_path(best), "latest": model_path(latest)}
            self.source = self.models["latest"].parent / "league"
        if mode == "curriculum-supalosa":
            rival_engine("supalosa", backend)
        self.rival_engine = rival_engine(mode, backend)
        self.backend, self.mode = backend, mode
        self.directory = Path(directory).expanduser().resolve() if directory else None
        self.steps = 0
        self.enabled = enabled
        self.cache: OrderedDict[str, Actor] = OrderedDict()

    def _snapshots(self, directory=None) -> list[Path]:
        directory = directory or self.directory
        if directory is None or not directory.is_dir():
            return []
        candidates = []
        skipped = {}
        for p in directory.glob("snapshot_*.zip"):
            try:
                metadata = read_meta(p, self.backend)
                if metadata.get("arch", "mlp") != "mlp":
                    raise ValueError("记忆架构快照不参与联赛")
                candidates.append((int(metadata["num_timesteps"]), p.stat().st_mtime, p))
            except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
                skipped[str(error)] = skipped.get(str(error), 0) + 1
                # 尚未完整发布或其它后端的文件不能成为联赛对手。
                continue
        if skipped and skipped != getattr(self, "skipped", {}):
            import warnings

            warnings.warn(f"已跳过不兼容联赛快照 {skipped}")
        self.skipped = skipped
        return [p for _, _, p in sorted(candidates)]

    def _cached(self, spec: str) -> Actor:
        if spec not in self.cache:
            self.cache[spec] = get_actor(spec, self.backend)
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(spec)
        return self.cache[spec]

    def choose(self, rng: np.random.Generator) -> Actor:
        if self.version == "v21":
            self.category = str(rng.choice(list(POOL_V21), p=list(POOL_V21.values())))
            if self.category == "supalosa":
                return SupalosaOpponent()
            if self.category == "rule":
                return RulePolicy(str(rng.choice(STYLES)))
            if self.category == "switching":
                return SwitchingPolicy(rng)
            if self.category in self.models:
                return self._cached(str(self.models[self.category]))
            history = self._snapshots(self.source)
            if not history:
                raise ValueError(f"缺少历史联赛快照 {self.source}")
            if self.category == "early":
                # No attack labels in v2 metadata. Use the earliest third as a proxy.
                return self._cached(str(history[int(rng.integers(max(1, len(history) // 3)))]))
            local = self._snapshots()
            newest = max(
                [history[-1], *local[-1:]], key=lambda p: read_meta(p, self.backend)["num_timesteps"]
            )
            return self._cached(str(newest))
        if self.rival_engine == "supalosa":
            return SupalosaOpponent()
        if self.mode == "evolution":
            return self._evolution_choose(rng)
        if self.mode not in ("mixed", "curriculum", "curriculum-supalosa"):
            return self._cached(self.mode)
        pool = self._snapshots() if self.enabled else []
        if self.mode.startswith("curriculum"):
            weak, frozen = (
                (0.30, 0.10) if self.steps < 100000 else (0.10, 0.45) if self.steps < 500000 else (0, 0.60)
            )
            draw = rng.random()
            if self.mode == "curriculum-supalosa" and self.steps >= 500000 and draw >= 0.90:
                return SupalosaOpponent()
            if draw < weak:
                return RulePolicy("idle" if rng.random() < 0.7 else "random")
            if not pool or draw >= weak + frozen:
                return SwitchingPolicy(rng) if rng.random() < 0.5 else RulePolicy(str(rng.choice(STYLES)))
        elif not pool or rng.random() >= 0.7:
            return RulePolicy(str(rng.choice(STYLES)))
        options = pool[-3:] if rng.random() < 0.55 else pool
        return self._cached(str(options[int(rng.integers(len(options)))]))

    def _evolution_choose(self, rng: np.random.Generator) -> Actor:
        from .league_system import WEIGHT_NAMES, validate_curriculum

        if not self.enabled or self.directory is None:
            raise RuntimeError("正式进化必须启用本地冻结模型联赛")
        # 文件由训练父进程原子发布，只在新对局开始时读取；对手在整局中不变。
        cfg = json.loads((self.directory / "curriculum.json").read_text(encoding="utf-8"))
        validate_curriculum(cfg)
        pool = self._snapshots()
        if not pool:
            raise RuntimeError("正式联赛模型快照为空")
        champion = self.directory / cfg["champion"]
        read_meta(champion, self.backend)
        category = str(rng.choice(WEIGHT_NAMES, p=[cfg["weights"][x] for x in WEIGHT_NAMES]))
        if category == "weak":
            return RulePolicy("idle" if rng.random() < 0.7 else "random")
        if category == "rule":
            return RulePolicy(str(rng.choice(STYLES)))
        if category == "champion":
            return self._cached(str(champion))
        choices = pool[-5:] if category == "recent" else pool
        return self._cached(str(choices[int(rng.integers(0, len(choices)))]))
