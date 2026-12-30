"""真实的 sb3-contrib MaskablePPO 训练、规则模仿、冻结联赛和模型选优。"""

from __future__ import annotations

from copy import copy
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import torch as th
from rich.text import Text
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .backend import ChronoBackend
from .core import Action, GameConfig, REWARDS
from .display import console, show_report, status_line
from .env import RedAlphaEnv
from .evaluate import evaluate, save_report, EvaluationPaused, DefaultMatches, case_digest
from .policy import (
    POOL_V21,
    OpponentPool,
    ModelActor,
    load_model,
    model_path,
    read_meta,
    rival_engine,
    save_model,
    write_json,
)
from .recurrent import MaskedRecurrentPPO, MemoryConfig, SCHEMA_RECURRENT, group_lrs
from .rules import RulePolicy, STYLES, TeacherPolicy


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1_000_000
    workers: int = 4
    seed: int = 42
    learning_rate: float = 0.00025
    n_steps: int = 512
    batch_size: int = 512
    epochs: int = 4
    hidden: int = 512
    ent_coef: float = 0.012
    checkpoint_every: int = 40960
    eval_every: int = 253952
    eval_matches: int = DefaultMatches(24)
    eval_opponents: tuple[str, ...] = ("rule:balanced", "rule:rush", "rule:defense")
    eval_maps: tuple[str, ...] = ()
    eval_seed: int = 34001
    opponent: str = "curriculum"
    self_play: bool = True
    bc_episodes: int = 80
    bc_epochs: int = 5
    device: str = "cpu"
    torch_threads: int = 1

    def validate(self) -> None:
        if self.steps < 1 or not 1 <= self.workers <= 64:
            raise ValueError("训练步数必须为正数，并行环境为 1～64")
        if not 0 <= self.seed < 2**31 or not 0 <= self.eval_seed < 2**31 or not 0 <= self.ent_coef <= 1:
            raise ValueError("随机种子或熵系数不合法")
        if self.n_steps < 16 or self.batch_size < 2 or (
            getattr(self, "arch", "mlp") == "mlp" and self.n_steps * self.workers % self.batch_size
        ):
            raise ValueError("n_steps>=16，batch_size>=2，且 batch_size 必须整除 n_steps×workers")
        if not 1 <= self.epochs <= 30 or not 16 <= self.hidden <= 1024 or not 0 < self.learning_rate <= 0.01:
            raise ValueError("网络或训练超参数超出范围")
        if self.checkpoint_every < 1 or self.eval_every < 0 or self.eval_matches < 1:
            raise ValueError("存档/评估参数不合法，eval_every=0 可关闭自动评估")
        if not self.eval_opponents or not 0 <= self.bc_episodes <= 500 or not 1 <= self.bc_epochs <= 30:
            raise ValueError("评估对手/规则模仿参数不合法")
        if self.device not in ("cpu", "cuda", "auto") or not 1 <= self.torch_threads <= 32:
            raise ValueError("计算设备或线程数不合法")
        if self.device == "cuda" and not th.cuda.is_available():
            raise ValueError("指定 CUDA 但 PyTorch 检测不到可用显卡")


@dataclass(frozen=True)
class AblationConfig(TrainConfig):
    """CLI/TOML extensions. Keep the GUI's TrainConfig and saved settings unchanged."""

    reward_version: str = "v2"
    opponent_pool: str = "v2"
    pool_best_model: str = ""
    pool_latest_model: str = ""
    target_kl: float | None = None
    gae_lambda: float = 0.97
    resume_keys: tuple[str, ...] = ()
    arch: str = "mlp"
    transformer: bool = True
    freeze_tower_steps: int = 50_000
    aux_memory_coef: float = 0.05
    memory_dim: int = 128
    window: int = 64
    bptt: int = 64
    warmup: int = 16
    init_from: str = ""

    def validate(self) -> None:
        super().validate()
        if self.arch not in ("mlp", "recurrent") or (self.init_from and self.arch != "recurrent"):
            raise ValueError("架构须为 mlp 或 recurrent，--init-from 仅用于 recurrent")
        if self.arch == "recurrent" and (
            self.bptt < 8 or self.warmup < 0 or self.window < 2 or self.memory_dim <= 0
            or self.memory_dim % 4 or not 0 <= self.aux_memory_coef < np.inf
            or self.freeze_tower_steps < 0 or not isinstance(self.transformer, bool)
        ):
            raise ValueError("记忆架构参数不合法")
        if self.reward_version not in REWARDS or self.opponent_pool not in ("v2", "v21"):
            raise ValueError("奖励和对手池版本必须为 v2 或 v21")
        if self.opponent_pool == "v21" and (
            not self.pool_best_model
            or not self.pool_latest_model
            or not self.self_play
            or self.opponent != "curriculum"
        ):
            raise ValueError(
                "v21 需要 --pool-best-model 和 --pool-latest-model，保留默认 opponent 和 self-play"
            )
        if not 0 <= self.gae_lambda <= 1 or (self.target_kl is not None and not 0 < self.target_kl < np.inf):
            raise ValueError("gae_lambda 或 target_kl 不合法")


@dataclass(frozen=True)
class EnvFactory:
    game: GameConfig
    opponent: str
    league: str
    self_play: bool
    threads: int
    spec: AblationConfig = AblationConfig()

    def __call__(self):
        th.set_num_threads(self.threads)
        env = RedAlphaEnv(
            self.game,
            self.opponent,
            league_dir=self.league,
            self_play=self.self_play,
            reward_version=self.spec.reward_version,
            opponent_pool=self.spec.opponent_pool,
            pool_best_model=self.spec.pool_best_model,
            pool_latest_model=self.spec.pool_latest_model,
        )
        return Monitor(env, info_keywords=("outcome", "opponent", "game_seconds", "invalid_actions"))


class TrainingPaused(Exception):
    """Safe boundary before sampling the next complete PPO rollout."""


def imitation(
    model: MaskablePPO, cfg: GameConfig, spec: TrainConfig, run_dir: Path, *, stop_requested=None
) -> dict:
    rng = np.random.default_rng(spec.seed + 807)
    env = RedAlphaEnv(cfg, "curriculum")
    observations: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    actions: list[int] = []
    weights: list[float] = []
    games = []
    console.print(f"[bold #69b5ff]▉ 规则示范热启动[/bold #69b5ff] {spec.bc_episodes} 局")

    def check():
        if stop_requested and stop_requested():
            raise TrainingPaused()

    try:
        for ep in range(spec.bc_episodes):
            check()
            cases = cfg.balanced_cases()
            env.reset(seed=10042 + ep, options={"spec": cases[(ep // len(STYLES)) % len(cases)]})
            actor = TeacherPolicy(STYLES[ep % len(STYLES)])
            start = len(actions)
            while True:
                check()
                state = env.state
                before = env.policy_obs()
                action = actor.act(state, rng, before)
                obs, _, term, trunc, info = env.step(action)
                if info["action_executed"] and state.masks().sum() > 1 and len(actions) < 100_000:
                    observations.append(before)
                    masks.append(state.masks())
                    actions.append(action)
                if term or trunc:
                    games.append(
                        {"style": actor.name, "outcome": info["outcome"], "steps": info["episode_steps"]}
                    )
                    factor = {"win": 1.5, "draw": 1.0, "loss": 0.55}[info["outcome"]]
                    weights.extend([factor] * (len(actions) - start))
                    break
    finally:
        env.close()
    if not actions:
        raise RuntimeError("规则示范没有产生有效样本")
    x = np.stack(observations)
    m = np.stack(masks)
    y = np.asarray(actions, dtype=np.int64)
    # 仅对有选择的决策进行模仿，温和补偿少数类；不会把全部空闲阶段当作主要训练目标。
    frequency = np.bincount(y, minlength=model.action_space.n)
    w = np.asarray(weights, dtype=np.float32) / np.sqrt(np.maximum(1, frequency[y]))
    w = (w / w.mean()).astype(np.float32)
    policy = model.policy
    policy.set_training_mode(True)
    losses = []
    for _ in range(spec.bc_epochs):
        check()
        indices = rng.permutation(len(y))
        epoch_losses = []
        for offset in range(0, len(y), 512):
            check()
            i = indices[offset : offset + 512]
            dist = policy.get_distribution(th.as_tensor(x[i], device=model.device), action_masks=m[i])
            batch_weight = th.as_tensor(w[i], device=model.device)
            loss = (
                -(dist.log_prob(th.as_tensor(y[i], device=model.device)) * batch_weight).sum()
                / batch_weight.sum()
            )
            policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            policy.optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(epoch_losses)))
    report = {
        "backend": cfg.backend,
        "samples": len(y),
        "epochs": spec.bc_epochs,
        "counts": frequency.tolist(),
        "under_20": np.flatnonzero(frequency < 20).tolist(),
        "cross_entropy": losses,
        "games": games,
    }
    write_json(run_dir / "imitation.json", report)
    console.print(f"[green]✓[/green] 示范样本 {len(y):,} | 分类损失 {losses[0]:.4f} → {losses[-1]:.4f}")
    return report


class TrainingCallback(BaseCallback):
    def __init__(
        self, game: GameConfig, spec: TrainConfig, run_dir: Path, goal: int, initial: int, external_stop=None
    ):
        super().__init__(verbose=0)
        self.game, self.spec, self.run_dir, self.goal = game, spec, run_dir, goal
        self.initial = initial
        self.started = perf_counter()
        self.last_print = 0.0
        self.snapshot_notice = False
        self.last_snapshot = initial
        self.last_eval = -1
        self.next_eval = initial + spec.eval_every if spec.eval_every else 2**63
        self.recent: deque[dict] = deque(maxlen=50)
        self.session_episodes = 0
        self.latest_opponent = "-"
        self.pool_counts = Counter()
        self.stop_requested = False
        self.external_stop = external_stop
        self.eval_config = replace(game, maps=spec.eval_maps or game.maps)
        cycle = self.eval_config.balanced_cases()
        self.eval_signature = {
            "case_sha256": case_digest(
                [dict(cycle[i % len(cycle)], seed=spec.eval_seed + i) for i in range(spec.eval_matches)]
            ),
            "opponent_versions": [
                (
                    read_meta(x, game.backend)["sha256"]
                    if not x.startswith("rule:") and x != "supalosa" and spec.eval_every
                    else "v2.0"
                )
                for x in spec.eval_opponents
            ],
            "schema": SCHEMA_RECURRENT if getattr(spec, "arch", "mlp") == "recurrent" else "redalpha-v2.0-226x4-30",
            "cases": self.eval_config.balanced_cases(),
            "backend": game.backend,
            "game": asdict(self.eval_config),
            "opponents": list(spec.eval_opponents),
            "matches": spec.eval_matches,
            "seed": spec.eval_seed,
        }
        # JSON-roundtrip fixes tuple/list differences for comparison across resumed sessions.
        self.eval_signature = json.loads(json.dumps(self.eval_signature))
        self.best_key = ()
        self.best_score = -1.0
        old = run_dir / "best_eval.json"
        if old.is_file():
            previous = json.loads(old.read_text(encoding="utf-8"))
            if previous.get("signature") == self.eval_signature:
                self.best_key = tuple(previous.get("selection_key", ()))
                self.best_score = float(previous["score"])
            else:
                console.print("[yellow]评估配置改变，本次重新建立 best 评分基准。[/yellow]")

    def metadata(self) -> dict[str, Any]:
        return {
            "game_config": asdict(self.game),
            "train_config": asdict(self.spec),
            "run": str(self.run_dir.name),
        }

    def checkpoint(self, *, snapshot: bool = True) -> None:
        save_model(self.model, self.run_dir / "latest.zip", self.game.backend, **self.metadata())
        if isinstance(self.model, MaskedRecurrentPPO):
            snapshot = False
            if not self.snapshot_notice:
                console.print("记忆架构不发布联赛快照")
                self.snapshot_notice = True
        if (
            snapshot
            and self.spec.self_play
            and self.spec.opponent in ("mixed", "curriculum", "curriculum-supalosa")
        ):
            name = f"snapshot_{self.model.num_timesteps:012d}_{uuid4().hex[:8]}.zip"
            save_model(self.model, self.run_dir / "league" / name, self.game.backend, **self.metadata())
        self.last_snapshot = int(self.model.num_timesteps)

    def evaluate_model(self) -> None:
        step = int(self.model.num_timesteps)
        if not self.spec.eval_every or step == self.last_eval:
            return
        console.print(
            f"[bold yellow]▉ 独立评估[/bold yellow] {step:,} 步 | "
            f"{len(self.spec.eval_opponents) * self.spec.eval_matches} 局"
        )
        # Actor.reset 会替换历史队列，评估只共享策略权重。
        candidate = self.model
        if isinstance(candidate, MaskedRecurrentPPO):
            candidate = copy(candidate)
            candidate.policy = copy(candidate.policy)
        report = evaluate(
            ModelActor(candidate, "candidate"),
            self.eval_config,
            list(self.spec.eval_opponents),
            self.spec.eval_matches,
            self.spec.eval_seed,
            stop_requested=self.wants_stop,
        )
        report["model_steps"] = step
        report["signature"] = self.eval_signature
        target = self.run_dir / "evals" / f"eval_{step:012d}_{uuid4().hex[:6]}.json"
        save_report(target, report)
        self.last_eval = step
        score = float(report["overall"]["score"])
        key = tuple(report["selection_key"])
        if self.spec.eval_matches >= 24 and key > self.best_key:
            self.best_key = key
            save_model(
                self.model,
                self.run_dir / "best.zip",
                self.game.backend,
                **self.metadata(),
                score=score,
                selection_key=key,
                eval_file=str(target.relative_to(self.run_dir)),
            )
            write_json(
                self.run_dir / "best_eval.json",
                {
                    "selection_key": key,
                    "score": score,
                    "step": step,
                    "signature": self.eval_signature,
                    "report": str(target),
                },
            )
            self.best_score = score
            console.print(f"[green]✓ 新最优模型[/green] 独立得分率 {score:.1%}")
        show_report(report)

    def summary(self, status: str) -> dict:
        wins = sum(r["outcome"] == "win" for r in self.recent)
        losses = sum(r["outcome"] == "loss" for r in self.recent)
        draws = len(self.recent) - wins - losses
        return {
            "status": status,
            "backend": self.game.backend,
            "num_timesteps": int(self.model.num_timesteps),
            "goal": self.goal,
            "session_episodes": self.session_episodes,
            "pool_samples": dict(self.pool_counts),
            "recent_50": {"wins": wins, "losses": losses, "draws": draws},
            "best_eval_score": self.best_score if self.best_score >= 0 else None,
            "elapsed_seconds": perf_counter() - self.started,
            "run_dir": str(self.run_dir),
            "latest_opponent": self.latest_opponent,
            "league_snapshots": len(list((self.run_dir / "league").glob("*.zip"))),
            "ppo_updates": int(getattr(self.model, "_n_updates", 0)),
            **(dict(illegal_actions=self.model._illegal_actions, audit_metrics=self.model.audit_metrics,
                    aux_metrics=self.model.aux_metrics) if isinstance(self.model, MaskedRecurrentPPO) else {}),
        }

    def wants_stop(self) -> bool:
        return (self.run_dir / "STOP").exists() or bool(self.external_stop and self.external_stop())

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            self.latest_opponent = str(info.get("opponent", self.latest_opponent))
            if info.get("episode_steps") == 1:
                category = info.get("pool_category", self.latest_opponent)
                if category.startswith("snapshot_"):
                    category = "snapshot"
                elif category.startswith("switch:"):
                    category = "switching"
                elif category.startswith("rule:"):
                    category = "rule"
                self.pool_counts[category] += 1
            if done:
                row = {
                    k: info[k]
                    for k in (
                        "backend",
                        "map",
                        "outcome",
                        "reason",
                        "game_seconds",
                        "opponent",
                        "seed",
                        "learner_faction",
                        "rival_faction",
                        "episode_steps",
                        "invalid_actions",
                        "opening",
                        "opening_seconds",
                        "opening_steps",
                        "opening_completed",
                        "first_damage",
                        "miner_damage",
                        "refinery_damage",
                        "caps",
                        "action_stats",
                        "swap_slots",
                    )
                }
                row["pool_category"] = info.get("pool_category", info["opponent"])
                row["training_step"] = int(self.num_timesteps)
                row["reward"] = float(info.get("episode", {}).get("r", 0))
                self.recent.append(row)
                self.session_episodes += 1
                with (self.run_dir / "episodes.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        now = perf_counter()
        if self.last_print == 0 or now - self.last_print >= 5:
            s = self.summary("running")
            n = sum(r["episode_steps"] for r in self.recent)
            invalid = sum(r["invalid_actions"] for r in self.recent) / max(1, n)
            status_line(
                int(self.num_timesteps),
                self.goal,
                self.session_episodes,
                **s["recent_50"],
                speed=(self.num_timesteps - self.initial) / max(0.001, now - self.started),
                illegal=invalid,
                opponent=self.latest_opponent,
            )
            write_json(self.run_dir / "status.json", s)
            self.last_print = now
        self.stop_requested = self.wants_stop()
        # A GUI/CLI pause never counts a partially sampled rollout as optimized.
        return True

    def log_pool_samples(self):
        total = sum(self.pool_counts.values())
        if total:
            ratios = {k: f"{v / total:.2%}" for k, v in self.pool_counts.items()}
            version = getattr(self.spec, "opponent_pool", "v2")
            console.print(f"opponent_pool={version} 已采样 {total} 局 {ratios}", markup=False)

    def _on_rollout_start(self) -> None:
        # rollout_start happens after the preceding PPO update, so periodic checkpoints
        # contain a fully updated policy, never only half-written optimizer state.
        step = int(self.model.num_timesteps)
        self.log_pool_samples()
        if self.wants_stop():
            self.stop_requested = True
            raise TrainingPaused()
        self.training_env.env_method("set_progress", step)
        if step - self.last_snapshot >= self.spec.checkpoint_every:
            self.checkpoint()
        if step >= self.next_eval:
            self.evaluate_model()
            self.next_eval = step + self.spec.eval_every


def validate_opponents(spec: TrainConfig, backend: str) -> str:
    if isinstance(spec, AblationConfig) and spec.opponent_pool == "v21":
        pool = OpponentPool(
            backend, spec.opponent, version="v21", best=spec.pool_best_model, latest=spec.pool_latest_model
        )
        for path in pool.models.values():
            read_meta(path, backend)
        if not pool._snapshots(pool.source):
            raise ValueError(f"缺少历史联赛快照 {pool.source}")
    if spec.opponent == "curriculum-supalosa":
        rival_engine("supalosa", backend)
    engine = rival_engine(spec.opponent, backend)
    if spec.opponent.startswith("rule:"):
        RulePolicy(spec.opponent[5:])
    elif engine == "alpha" and spec.opponent not in ("mixed", "curriculum", "curriculum-supalosa"):
        read_meta(spec.opponent, backend)
    for opponent in spec.eval_opponents:
        if rival_engine(opponent, backend) == "supalosa":
            continue
        if opponent.startswith("rule:"):
            RulePolicy(opponent[5:])
        elif spec.eval_every:
            read_meta(opponent, backend)
    return engine


RESUME_FIELDS = (
    "seed",
    "n_steps",
    "batch_size",
    "epochs",
    "learning_rate",
    "ent_coef",
    "target_kl",
    "gae_lambda",
    "aux_memory_coef",
)


def resume_model(path, backend, vec, device, spec):
    # Explicit CLI values (even defaults) take precedence. Preserve omitted checkpoint settings.
    keys = set(spec.resume_keys) if isinstance(spec, AblationConfig) else set()
    rollout = {k: getattr(spec, k) for k in ("seed", "n_steps", "batch_size") if k in keys}
    model = load_model(path, backend, env=vec, device=device, rollout_overrides=rollout)
    if isinstance(model, MaskedRecurrentPPO) and "learning_rate" in keys:
        console.print("记忆架构使用分组学习率，忽略 --learning-rate")
    elif "learning_rate" in keys:
        model.learning_rate = spec.learning_rate
        model._setup_lr_schedule()
        for group in model.policy.optimizer.param_groups:
            group["lr"] = spec.learning_rate
    if "gae_lambda" in keys:
        model.gae_lambda = model.rollout_buffer.gae_lambda = spec.gae_lambda
    if "epochs" in keys:
        model.n_epochs = spec.epochs
    if "ent_coef" in keys:
        model.ent_coef = spec.ent_coef
    if "target_kl" in keys:
        model.target_kl = spec.target_kl
    if isinstance(model, MaskedRecurrentPPO) and "aux_memory_coef" in keys:
        model.aux_memory_coef = spec.aux_memory_coef
    return model


def _train(
    game: GameConfig,
    spec: TrainConfig,
    run_dir: Path | None = None,
    resume: str = "",
    *,
    external_stop=None,
    restarting=False,
) -> dict:
    game.validate()
    spec.validate()
    options = spec if isinstance(spec, AblationConfig) else AblationConfig()
    recurrent = options.arch == "recurrent"
    if resume and options.init_from:
        raise ValueError("--resume 与 --init-from 互斥")

    def check_stop():
        if external_stop and external_stop():
            raise TrainingPaused()

    check_stop()
    th.set_num_threads(spec.torch_threads)
    if options.init_from:
        source = read_meta(options.init_from, game.backend)
        if abs(float(source["gamma"]) - game.gamma) > 1e-9:
            raise ValueError("--init-from 源模型的 gamma 必须与游戏配置一致")
    if resume:
        previous = read_meta(resume, game.backend)
        if recurrent and previous.get("arch", "mlp") != "recurrent":
            raise ValueError("旧 MLP 请使用 --init-from 迁移")
        if not recurrent and previous.get("arch") == "recurrent":
            raise ValueError("记忆模型续训请指定 --arch recurrent")
        if abs(float(previous["gamma"]) - game.gamma) > 1e-9:
            raise ValueError("继续训练的 gamma 必须与旧模型一致")
        if any(
            previous.get("game_config", {}).get(k) != getattr(game, k)
            for k in ("max_minutes", "shaping", "decision_seconds")
        ):
            raise ValueError("续训时限、奖励或决策间隔不匹配")
        old_opening = previous.get("game_config", {}).get("opening", "learn")
        if old_opening != game.opening:
            console.print(
                f"[yellow]注意：旧模型开局为 {old_opening}，当前为 {game.opening}，属于训练分布变更。[/yellow]"
            )
    engine_name = validate_opponents(spec, game.backend)
    if game.backend == "chrono":
        # Validate actual assets/map/step in the parent before spawning training workers.
        console.print("[bold #69b5ff]▉ 真实游戏地图预检[/bold #69b5ff]")
        engine = ChronoBackend(game)
        try:
            rng = np.random.default_rng(spec.seed)
            maps = tuple(dict.fromkeys(tuple(game.maps) + tuple(spec.eval_maps)))
            for name in maps:
                check_stop()
                opts = game.reset_spec(rng)
                opts["rival_engine"] = engine_name
                opts["map_name"] = name
                state = engine.reset(opts)
                after = engine.step(int(Action.WAIT), int(Action.WAIT))
                if after.tick <= state.tick or after.done:
                    raise RuntimeError(f"地图预检失败: {name}")
                console.print(Text(f"✓ {name} | tick {state.tick} → {after.tick}", style="green"))
        finally:
            engine.close()
    check_stop()
    run_dir = (
        run_dir
        or Path("runs") / f"{game.backend}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    ).resolve()
    if run_dir.exists() and any(run_dir.iterdir()) and not resume and not restarting:
        raise ValueError("训练目录已非空；请选择新目录或明确 --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    old_run = run_dir / "run.json"
    if (
        old_run.is_file()
        and json.loads(old_run.read_text(encoding="utf-8")).get("game", {}).get("backend") != game.backend
    ):
        raise ValueError("不能在同一训练目录混用 toy 和 chrono")
    (run_dir / "league").mkdir(exist_ok=True)
    stop_file = run_dir / "STOP"
    if stop_file.exists():
        stop_file.rename(run_dir / ("STOP.consumed." + uuid4().hex[:8]))
    session = {
        "game": asdict(game),
        "training": asdict(spec),
        "resume": str(resume or ""),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(old_run, session)
    with (run_dir / "sessions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(session, ensure_ascii=False) + "\n")
    console.print("本次目录: " + str(run_dir), markup=False)
    console.print(
        f"reward_version={options.reward_version} {REWARDS[options.reward_version]} shaping={game.shaping}",
        markup=False,
    )
    weights = POOL_V21 if options.opponent_pool == "v21" else spec.opponent
    console.print(f"opponent_pool={options.opponent_pool} {weights}", markup=False)
    league = str(run_dir / "league")
    if options.opponent_pool == "v21" and any(
        model_path(p).parent == run_dir for p in (options.pool_best_model, options.pool_latest_model)
    ):
        raise ValueError("固定对手模型必须位于本次输出目录之外")
    factories = [
        EnvFactory(game, spec.opponent, league, spec.self_play, spec.torch_threads, options)
        for _ in range(spec.workers)
    ]
    from .devices import choose, verify

    migrated = None

    def build(vec, device):
        nonlocal migrated
        if resume:
            return resume_model(resume, game.backend, vec, device, spec)
        if recurrent:
            if options.init_from:
                if migrated is None:
                    from .migrate import migrate_model

                    migrated = migrate_model(options.init_from, run_dir / "init_migrated.zip", game.backend,
                                             options.transformer, options.memory_dim, options.window,
                                             seed=spec.seed)["dst"]
                keys = tuple(k for k in RESUME_FIELDS if k != "learning_rate" or k in spec.resume_keys)
                loaded = resume_model(migrated, game.backend, vec, device, replace(spec, resume_keys=keys))
                loaded.bptt = loaded.rollout_buffer.bptt = options.bptt
                loaded.warmup = loaded.rollout_buffer.warmup = options.warmup
                loaded.freeze_tower_steps = options.freeze_tower_steps
                loaded.aux_memory_coef = options.aux_memory_coef
                return loaded
            cfg = MemoryConfig(hidden=spec.hidden, transformer=options.transformer,
                               memory_dim=options.memory_dim, window=options.window)
            return MaskedRecurrentPPO(
                "HybridPolicy", vec, memory_config=cfg, device=device, seed=spec.seed,
                gamma=game.gamma, gae_lambda=options.gae_lambda, target_kl=options.target_kl,
                n_steps=spec.n_steps, batch_size=spec.batch_size, n_epochs=spec.epochs, ent_coef=spec.ent_coef,
                bptt=options.bptt, warmup=options.warmup, freeze_tower_steps=options.freeze_tower_steps,
                aux_memory_coef=options.aux_memory_coef,
            )
        return MaskablePPO(
            "MlpPolicy",
            vec,
            seed=spec.seed,
            gamma=game.gamma,
            gae_lambda=options.gae_lambda,
            target_kl=options.target_kl,
            n_steps=spec.n_steps,
            batch_size=spec.batch_size,
            n_epochs=spec.epochs,
            learning_rate=spec.learning_rate,
            ent_coef=spec.ent_coef,
            clip_range=0.2,
            policy_kwargs={"net_arch": {"pi": [spec.hidden, spec.hidden], "vf": [spec.hidden, spec.hidden]}},
            device=device,
            verbose=0,
        )

    def make_vec():
        return DummyVecEnv(factories) if spec.workers == 1 else SubprocVecEnv(factories, start_method="spawn")

    device = choose(game, spec, make_vec, build, run_dir.parent / ".device-cache")
    console.print(f"训练设备 {spec.device} → {device}")
    spec = replace(spec, device=device)
    session["effective_training"] = asdict(spec)
    write_json(old_run, session)
    vec = make_vec()
    model: MaskablePPO | None = None
    callback: TrainingCallback | None = None
    status = "failed"
    try:
        vec.seed(spec.seed)
        if recurrent:
            console.print("记忆架构跳过规则模仿，序列 BC 延后")
        if resume or options.init_from:
            model = build(vec, spec.device)
            if not recurrent and (
                model.batch_size > model.n_steps * spec.workers
                or (model.n_steps * spec.workers) % model.batch_size
            ):
                choices = [n for n in range(1, 65) if not (n * model.n_steps) % model.batch_size]
                raise ValueError(f"旧模型 batch_size 与并行环境数量不兼容，可选 workers {choices}")
            actual_net = model.policy_kwargs.get("net_arch", {})
            hidden = (
                actual_net.get("pi", [spec.hidden])[0]
                if isinstance(actual_net, dict)
                else actual_net[0] if actual_net else spec.hidden
            )
            if recurrent:
                cfg = model.memory_config
                hidden = cfg.hidden
                spec = replace(spec, transformer=cfg.transformer, memory_dim=cfg.memory_dim, window=cfg.window,
                               bptt=model.bptt, warmup=model.warmup, freeze_tower_steps=model.freeze_tower_steps,
                               aux_memory_coef=model.aux_memory_coef)
            spec = replace(
                spec,
                n_steps=int(model.n_steps),
                batch_size=int(model.batch_size),
                epochs=int(model.n_epochs),
                hidden=int(hidden),
                learning_rate=(
                    float(model.learning_rate)
                    if isinstance(model.learning_rate, (int, float))
                    else spec.learning_rate
                ),
                ent_coef=float(model.ent_coef),
            )
            if isinstance(spec, AblationConfig):
                spec = replace(spec, target_kl=model.target_kl, gae_lambda=model.gae_lambda)
            session["effective_training"] = asdict(spec)
            write_json(old_run, session)
            console.print(f"[green]✓[/green] 恢复 {model.num_timesteps:,} 步；保留旧网络与优化器状态")
        else:
            model = build(vec, spec.device)
            if spec.bc_episodes and not recurrent:
                try:
                    imitation(
                        model,
                        game,
                        spec,
                        run_dir,
                        stop_requested=lambda: (run_dir / "STOP").is_file()
                        or bool(external_stop and external_stop()),
                    )
                except TrainingPaused:
                    callback = TrainingCallback(game, spec, run_dir, spec.steps, 0, external_stop)
                    callback.model = model
                    callback.checkpoint()
                    report = {**callback.summary("paused"), "imitation_interrupted": True}
                    write_json(run_dir / "status.json", report)
                    return report
        verify(model, device)
        lr = (group_lrs(max(0, model.num_timesteps - getattr(model, "schedule_origin", 0)),
                        model.freeze_tower_steps) if recurrent
              else model.policy.optimizer.param_groups[0]["lr"])
        console.print(
            f"PPO lr={lr} ent_coef={model.ent_coef} "
            f"target_kl={model.target_kl} gae_lambda={model.rollout_buffer.gae_lambda}"
        )
        initial = int(model.num_timesteps)
        callback = TrainingCallback(game, spec, run_dir, initial + spec.steps, initial, external_stop)
        # Preserve an actual warm-start or resumed model as a frozen league opponent.
        callback.model = model
        if device == "cuda" or (spec.self_play and (resume or spec.bc_episodes)):
            callback.checkpoint(snapshot=spec.self_play and bool(resume or spec.bc_episodes))
        vec.env_method("set_progress", initial)
        try:
            model.learn(total_timesteps=spec.steps, callback=callback, reset_num_timesteps=not bool(resume or options.init_from))
            verify(model, device, True)
            status = "paused" if callback.wants_stop() else "completed"
        except (TrainingPaused, EvaluationPaused):
            status = "paused"
            console.print("[yellow]已请求暂停，保存完整 rollout 权重……[/yellow]")
        except KeyboardInterrupt:
            # Force interrupts may have stopped during an optimizer update. Do not overwrite
            # the last complete checkpoint with an unverified partial policy.
            console.print("[yellow]强制中断：保留最近完整检查点，不覆盖 latest。[/yellow]")
            latest = run_dir / "latest.zip"
            count = read_meta(latest, game.backend)["num_timesteps"] if latest.is_file() else initial
            report = {**callback.summary("paused"), "num_timesteps": count, "interrupted": True}
            write_json(run_dir / "status.json", report)
            return report
        callback.model = model
        callback.checkpoint()
        callback.log_pool_samples()
        if status == "completed":
            try:
                callback.evaluate_model()
            except EvaluationPaused:
                status = "paused"
        report = callback.summary(status)
        write_json(run_dir / "status.json", report)
        console.print(f"[bold green]✓[/bold green] {status} | 已保存 {model.num_timesteps:,} 步")
        return report
    except th.cuda.OutOfMemoryError:
        raise
    except BaseException:
        # A bridge/config/runtime error is not an episode result. Preserve recoverable weights
        # independently, without silently labelling the interrupted run successful.
        if model is not None:
            save_model(
                model,
                run_dir / "recovery.zip",
                game.backend,
                game_config=asdict(game),
                train_config=asdict(spec),
                interrupted=True,
            )
        write_json(
            run_dir / "status.json",
            {
                "status": "failed",
                "backend": game.backend,
                "num_timesteps": int(model.num_timesteps) if model else 0,
                "run_dir": str(run_dir),
            },
        )
        raise
    finally:
        try:
            vec.close()
        except (EOFError, BrokenPipeError, ConnectionError):
            console.print("[yellow]并行工作进程已提前退出。[/yellow]")


def train(
    game: GameConfig, spec: TrainConfig, run_dir: Path | None = None, resume: str = "", *, external_stop=None
):
    import gc

    run_dir = (
        run_dir
        or Path("runs") / f"{game.backend}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    )
    if isinstance(spec.eval_matches, DefaultMatches):
        n = len(replace(game, maps=spec.eval_maps or game.maps).balanced_cases())
        spec = replace(spec, eval_matches=n * ((24 + n - 1) // n))
    if game.backend == "chrono" and spec.eval_opponents is TrainConfig.eval_opponents:
        spec = replace(spec, eval_opponents=spec.eval_opponents + ("supalosa",))
    try:
        return _train(game, spec, run_dir, resume, external_stop=external_stop)
    except th.cuda.OutOfMemoryError:
        if spec.device != "auto":
            raise
    gc.collect()
    th.cuda.empty_cache()
    latest = run_dir / "latest.zip"
    source = resume or getattr(spec, "init_from", "")
    target = spec.steps + (read_meta(source)["num_timesteps"] if source else 0)
    if latest.exists():
        resume = str(latest)
    remaining = target - (read_meta(resume or source)["num_timesteps"] if resume or source else 0)
    if resume and isinstance(spec, AblationConfig):
        spec = replace(spec, init_from="")
    write_json(run_dir / "cuda_fallback.json", dict(reason="CUDA OOM", resume=resume, remaining=remaining))
    if remaining <= 0:
        raise RuntimeError("训练已提交，评估遇到 CUDA OOM，请在 CPU 重新评估")
    if not resume:
        # A failure during initial allocation/BC has no completed rollout.
        return _train(
            game, replace(spec, device="cpu"), run_dir, external_stop=external_stop, restarting=True
        )
    return _train(
        game, replace(spec, device="cpu", steps=remaining), run_dir, resume, external_stop=external_stop
    )
