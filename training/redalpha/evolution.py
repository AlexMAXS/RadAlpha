"""赤潮 v2.0：正式百万决策进化。只在合法完整资源与真实地图预检通过后启动。"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from typing import Any

import torch as th
from rich.prompt import Prompt, Confirm, IntPrompt
from rich.table import Table
from rich.text import Text
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .core import GameConfig, PROJECT_ROOT
from .display import console, banner, show_report
from .evolution_plan import EvolutionPlan, load_plan, plan_signature
from .evolution_store import (RUN_SCHEMA, commit_checkpoint, exclusive_run, freeze_copy,
                              load_state, relative_file, save_state, utc, validated_checkpoint)
from .formal_assets import ResourceBlocked, asset_manifest, preflight_maps
from .formal_eval import PauseRequested, evaluate_matrix
from .league_system import STAGES, choose_stage, curriculum, promotion_screen, head_to_head_pass
from .policy import ModelActor, load_model, read_meta, sha256_file, write_json
from .trainer import EnvFactory


DEFAULT_CONFIG = PROJECT_ROOT / "config.evolution_1m.toml"
DEFAULT_RUN = Path("runs/evolution_1m")


def inspect_seed(game: GameConfig, plan: EvolutionPlan) -> dict:
    p = Path(plan.seed_checkpoint)
    m = read_meta(p, "chrono")
    if m.get("sha256") != sha256_file(p):
        raise ValueError("初始种子权重 SHA-256 不一致")
    if abs(float(m["gamma"]) - game.gamma) > 1e-9:
        raise ValueError("正式训练 gamma 必须与 v2 初始权重一致")
    if any(m.get("game_config",{}).get(k)!=getattr(game,k) for k in ("max_minutes","decision_seconds","shaping")):
        raise ValueError("v2 种子时限、间隔或奖励参数不匹配")
    if int(m["num_timesteps"]) < 0:
        raise ValueError("初始模型步数无效")
    return m


def show_plan(game: GameConfig, plan: EvolutionPlan) -> None:
    info = plan.summary(game)
    if not Path(plan.seed_checkpoint).is_file():
        console.print(info)
        console.print("尚无 v2 种子，请先训练或选择 chrono v2 模型")
        return
    meta = inspect_seed(game, plan)
    banner()
    console.print("[bold yellow]正式进化计划（尚不是实训结果）[/bold yellow]")
    t = Table(border_style="#69b5ff", header_style="bold #69b5ff")
    t.add_column("项目"); t.add_column("计划")
    for name, value in (
        ("引擎", "Chrono Divide 真实本地陆战 1v1"),
        ("初始权重已有步数", f"{meta['num_timesteps']:,}（不计入正式新增）"),
        ("正式新增决策", f"{plan.target_new_steps:,}"),
        ("最终模型采样计数", f"{int(meta['num_timesteps'])+plan.target_new_steps:,}"),
        ("并行/每次 rollout", f"{plan.workers} / {plan.rollout:,}"),
        ("完整 rollout", f"{info['rollout_count']:,}"),
        ("训练地图候选", ", ".join(game.maps)),
        ("验证地图候选", ", ".join(plan.validation_maps)),
        ("最终留出地图候选", ", ".join(plan.holdout_maps)),
        ("固定评估对手", "五类规则 AI（不含静止/随机弱对手）"),
        ("每次验证矩阵", f"{info['validation_cases']} 局"),
        ("最终留出矩阵", f"{info['holdout_cases']} 局"),
        ("持久化间隔", f"{plan.checkpoint_every:,} 步"),
        ("快照/验证间隔", f"{plan.snapshot_every:,} / {plan.validation_every:,} 步"),
    ):
        t.add_row(name, Text(str(value)))
    console.print(t)
    s = Table(title="课程晋级（步数与验证得分双门槛）", border_style="#ffca28")
    for c in ("阶段", "最早新增步数", "冠军验证得分门槛", "弱/规则/近期/历史/冠军"):
        s.add_column(c)
    for stage in STAGES:
        s.add_row(stage.code+" "+stage.label, f"{int(stage.minimum_progress*plan.target_new_steps):,}",
                  f"{stage.minimum_score:.0%}", " / ".join(f"{w:.0%}" for w in stage.weights))
    console.print(s)
    console.print("[yellow]所有地图仍须由用户合法原版资料通过真实引擎预检；计划不自动下载地图或游戏资源。[/yellow]")


class EpisodeCollector(BaseCallback):
    """Only complete episodes from committed rollouts become durable training logs."""
    def __init__(self, base_steps: int):
        super().__init__(verbose=0)
        self.base_steps = base_steps
        self.pending: list[dict] = []
        self.recent: deque[dict] = deque(maxlen=50)
        self.latest_opponent = "-"

    def _on_step(self) -> bool:
        for done, info in zip(self.locals.get("dones", []), self.locals.get("infos", [])):
            self.latest_opponent = str(info.get("opponent", self.latest_opponent))
            if not done:
                continue
            row = {k: info[k] for k in ("backend", "map", "outcome", "opponent", "seed",
                                      "learner_faction", "rival_faction", "episode_steps",
                                      "invalid_actions", "game_seconds", "opening_completed")}
            # A worker error is propagated by the engine, not logged as a draw.
            if row["backend"] != "chrono" or row["outcome"] not in ("win", "loss", "draw"):
                raise RuntimeError("正式训练收到错误后端或未完成的结果")
            row["formal_new_step"] = int(self.num_timesteps) - self.base_steps
            row["reward"] = float(info.get("episode", {}).get("r", 0))
            self.pending.append(row)
            self.recent.append(row)
        # Never return False in mid rollout: checkpoint only after the PPO update is complete.
        return True


class Runner:
    def __init__(self, game: GameConfig, plan: EvolutionPlan, root: Path, state: dict, external_stop=None):
        self.game, self.plan, self.root, self.state = game, plan, root, state
        self.base = int(state["seed_base_steps"])
        self.session_start = max(0, int(state.get("committed_new_steps", 0)))
        self.started = perf_counter()
        self.collector = EpisodeCollector(self.base)
        self.external_stop = external_stop
        self.last_print = 0.0

    @property
    def target(self) -> int:
        return self.plan.target_new_steps

    def stopped(self) -> bool:
        return (self.root / "STOP").is_file() or bool(self.external_stop and self.external_stop())

    def progress(self, phase: str, completed: int, **extra: Any) -> None:
        elapsed = perf_counter() - self.started
        rate = max(0, completed-self.session_start) / max(0.001, elapsed)
        remaining = (self.target-completed) / rate if rate > 0 else None
        record = {"phase": phase, "status": self.state["status"], "backend": "chrono",
                  "completed_new_steps_in_memory": completed,
                  "committed_new_steps": max(0, int(self.state.get("committed_new_steps", 0))),
                  "target_new_steps": self.target, "seed_base_steps": self.base,
                  "stage": self.state.get("stage", "S1"), "new_steps_per_wall_second": rate,
                  "eta_seconds_including_observed_overhead": remaining,
                  "champion_validation_score": self.state.get("champion_validation_score"),
                  "latest_opponent": self.collector.latest_opponent, "updated_utc": utc(), **extra}
        write_json(self.root / "progress.json", record)
        now = perf_counter()
        if phase == "training" and (self.last_print == 0 or now-self.last_print > 5):
            ratio = completed / self.target
            bar = "█"*int(ratio*20) + "░"*(20-int(ratio*20))
            counts = {x: sum(r["outcome"]==x for r in self.collector.recent) for x in ("win","loss","draw")}
            console.print(Text.assemble(("[EVOLUTION] ", "#69b5ff"), (bar, "#ffca28"),
                f" {completed:,}/{self.target:,} | 持久化 {record['committed_new_steps']:,} | "
                f"{rate:.1f}步/s | {record['stage']} | ",
                (f"近局胜{counts['win']} ", "#7ce291"), (f"负{counts['loss']} ", "#ff5252"),
                (f"平{counts['draw']} ", "#ffca28"), f"| {self.collector.latest_opponent}"))
            self.last_print = now

    def commit(self, model, completed: int) -> Path:
        previous = int(self.state.get("committed_new_steps", -1))
        if completed != previous and self.collector.pending:
            batch = self.root / "episode_batches" / f"episodes_{completed:012d}_{uuid4().hex[:8]}.json"
            rows = list(self.collector.pending)
            write_json(batch, {"committed_through_new_step": completed, "matches": rows})
            self.state.setdefault("episode_batches", []).append(str(batch.relative_to(self.root)))
            counts = self.state.setdefault("training_episode_counts", {"win": 0, "loss": 0, "draw": 0})
            for r in rows:
                counts[r["outcome"]] += 1
            self.state["training_invalid_actions"] = int(self.state.get("training_invalid_actions", 0)) + sum(r["invalid_actions"] for r in rows)
            self.state["training_completed_game_decisions"] = int(self.state.get("training_completed_game_decisions", 0)) + sum(r["episode_steps"] for r in rows)
        path = commit_checkpoint(self.root, self.state, model, completed, rollout=self.plan.rollout,
                                 extra={"game_config": asdict(self.game), "evolution_plan": asdict(self.plan),
                                        "ppo_updates": int(getattr(model, "_n_updates", 0))})
        self.collector.pending.clear()
        return path

    def ensure_frozen(self, checkpoint: Path, completed: int, *, champion=False) -> Path:
        kind = "champion" if champion else "snapshot"
        destination = self.root / "league" / f"{kind}_{completed:012d}.zip"
        return freeze_copy(checkpoint, destination)

    def publish_stage(self) -> None:
        n = int(self.state["committed_new_steps"])
        stage = choose_stage(n, self.target, self.state.get("champion_validation_score"))
        previous = self.state.get("stage")
        self.state["stage"] = stage.code
        path = relative_file(self.root, self.state["champion"])
        if path.parent != (self.root / "league").resolve():
            raise ValueError("冠军路径不在联赛目录")
        write_json(self.root / "league" / "curriculum.json",
                   curriculum(stage, path.name, n, self.target, self.state.get("champion_validation_score")))
        save_state(self.root, self.state)
        if previous != stage.code:
            console.print(f"[bold #7ce291]▉ 课程晋级 {stage.code} {stage.label}[/bold #7ce291]")

    def evaluate(self, model, completed: int, *, kind: str, maps: tuple[str,...],
                 opponents: tuple[str,...], repetitions: int, seed: int) -> tuple[dict, Path]:
        self.progress(kind, completed, eval_done=0,
                      eval_total=len(maps)*4*len(opponents)*repetitions)
        console.print("[bold #ffca28]▉ " + kind + "[/bold #ffca28] 固定评估矩阵")
        evaluated_steps = int(model.num_timesteps) - self.base
        actor = ModelActor(model, f"policy_{evaluated_steps}")

        def on_match(row, idx, total):
            self.progress(kind, completed, eval_done=idx, eval_total=total)
            if idx == total or idx % 8 == 0:
                console.print(Text(f"  {kind}: {idx}/{total} | {row['map']} | {row['outcome']}"))

        report = evaluate_matrix(actor, self.game, maps, opponents, repetitions, seed,
                                 kind=kind, stop_requested=self.stopped, on_match=on_match)
        report["formal_new_steps"] = completed
        report["evaluated_model_new_steps"] = evaluated_steps
        report["training_signature"] = self.state["signature"]
        directory = "holdout" if kind == "final_holdout" else "validation"
        target = self.root / directory / f"{kind}_{completed:012d}_{uuid4().hex[:8]}.json"
        from .evaluate import save_report
        save_report(target,report)
        show_report(report)
        return report, target

    def validate_candidate(self, model, checkpoint: Path, completed: int) -> None:
        if int(self.state.get("last_validation_step", -1)) >= completed:
            return
        p = self.plan
        report, path = self.evaluate(model, completed, kind="validation",
                                     maps=p.validation_maps, opponents=p.validation_opponents,
                                     repetitions=p.validation_repetitions, seed=p.validation_seed)
        record = {"new_steps": completed, "report": str(path.relative_to(self.root)),
                  "score": report["overall"]["score"], "win_rate": report["overall"]["win_rate"],
                  "promoted": False, "reasons": []}
        if self.state.get("champion_validation_report") is None:
            if completed != 0:
                raise RuntimeError("正式基准必须从未新增训练的种子开始")
            promoted = self.ensure_frozen(checkpoint, completed, champion=True)
            self.state["champion"] = str(promoted.relative_to(self.root))
            self.state["champion_validation_report"] = record["report"]
            self.state["champion_validation_score"] = report["overall"]["score"]
            self.state["champion_new_steps"] = completed
            record["promoted"] = True
            record["reasons"] = ["初始正式验证基准，不是上轮开发测试成绩"]
        else:
            incumbent = json.loads(relative_file(self.root, self.state["champion_validation_report"]).read_text(encoding="utf-8"))
            eligible, reasons = promotion_screen(report, incumbent, margin=p.promotion_margin,
                                                  map_tolerance=p.map_tolerance, max_invalid=p.max_invalid_rate)
            record["reasons"] = reasons
            if eligible:
                champion = relative_file(self.root, self.state["champion"])
                h2h, hp = self.evaluate(model, completed, kind="head_to_head", maps=p.validation_maps,
                                        opponents=(str(champion),), repetitions=p.head_to_head_repetitions,
                                        seed=p.validation_seed + 5000)
                record["head_to_head_report"] = str(hp.relative_to(self.root))
                record["head_to_head_score"] = h2h["overall"]["score"]
                if head_to_head_pass(h2h, p.head_to_head_threshold):
                    replacement = self.ensure_frozen(checkpoint, completed, champion=True)
                    self.state["champion"] = str(replacement.relative_to(self.root))
                    self.state["champion_validation_report"] = record["report"]
                    self.state["champion_validation_score"] = report["overall"]["score"]
                    self.state["champion_new_steps"] = completed
                    record["promoted"] = True
                else:
                    record["reasons"].append("与 incumbent 冠军的直接对抗得分不足")
        self.state.setdefault("validation_history", []).append(record)
        self.state["last_validation_step"] = completed
        save_state(self.root, self.state)
        console.print("[green]✓ 冠军保留/更新完成[/green]" if record["promoted"] else
                      "[yellow]保留旧冠军；新候选未通过晋级条件[/yellow]")

    def checkpoint_tasks(self, model, checkpoint: Path, completed: int) -> None:
        if completed == 0 or completed % self.plan.snapshot_every == 0 or completed == self.target:
            self.ensure_frozen(checkpoint, completed)
        if completed == 0 and not self.state.get("champion"):
            p = self.ensure_frozen(checkpoint, 0, champion=True)
            self.state["champion"] = str(p.relative_to(self.root))
            save_state(self.root, self.state)
        if completed == 0 or completed % self.plan.validation_every == 0 or completed == self.target:
            self.validate_candidate(model, checkpoint, completed)
        self.publish_stage()

    def final_holdout(self, completed: int) -> None:
        # Only the chosen champion enters holdout; scores never feed back into promotion/stage.
        if self.state.get("final_holdout_report") is not None:
            return
        champion = relative_file(self.root, self.state["champion"])
        actor = load_model(champion, "chrono", device=self.plan.device)
        report, path = self.evaluate(actor, completed, kind="final_holdout",
                                     maps=self.plan.holdout_maps, opponents=self.plan.validation_opponents,
                                     repetitions=self.plan.holdout_repetitions, seed=self.plan.holdout_seed)
        self.state["final_holdout_report"] = str(path.relative_to(self.root))
        self.state["final_champion"] = self.state["champion"]
        self.state["final_holdout_score"] = report["overall"]["score"]
        self.state["final_holdout_win_rate"] = report["overall"]["win_rate"]
        save_state(self.root, self.state)

    def run(self, checkpoint: Path) -> dict:
        completed = int(self.state["committed_new_steps"])
        vec = None
        model = None
        try:
            self.state["status"] = "running"
            save_state(self.root, self.state)
            # Recover a pending baseline/validation after an interrupted evaluation.
            policy = load_model(checkpoint, "chrono", device=self.plan.device)
            self.checkpoint_tasks(policy, checkpoint, completed)
            del policy
            if self.stopped():
                raise PauseRequested()
            if completed < self.target:
                factories = [EnvFactory(self.game, "evolution", str(self.root/"league"), True, self.plan.torch_threads)
                             for _ in range(self.plan.workers)]
                vec = DummyVecEnv(factories) if self.plan.workers == 1 else SubprocVecEnv(factories, start_method="spawn")
                session_seed = self.plan.seed + completed//self.plan.rollout
                vec.seed(session_seed)
                model = load_model(checkpoint, "chrono", env=vec, device=self.plan.device,
                                   rollout_overrides={"n_steps": self.plan.n_steps, "batch_size": self.plan.batch_size,
                                                      "seed": session_seed})
                if model.num_timesteps != self.base+completed or model.n_steps != self.plan.n_steps:
                    raise RuntimeError("恢复后的 PPO 参数或采样计数不一致")
                while completed < self.target:
                    if self.stopped():
                        checkpoint = self.commit(model, completed)
                        raise PauseRequested()
                    before = int(model.num_timesteps)
                    # One full rollout and its PPO optimizer update.
                    model.learn(total_timesteps=self.plan.rollout, callback=self.collector,
                                reset_num_timesteps=False, log_interval=None, progress_bar=False)
                    actual = int(model.num_timesteps) - before
                    if actual != self.plan.rollout:
                        raise RuntimeError(f"PPO 未完成完整 rollout ({actual}/{self.plan.rollout})")
                    completed += actual
                    self.progress("training", completed)
                    if completed % self.plan.checkpoint_every == 0 or completed == self.target or self.stopped():
                        checkpoint = self.commit(model, completed)
                        self.checkpoint_tasks(model, checkpoint, completed)
                    if self.stopped():
                        checkpoint = self.commit(model, completed)
                        raise PauseRequested()
            # Release training workers before final evaluation to free memory.
            if vec is not None:
                vec.close(); vec = None
            if completed != self.target:
                raise RuntimeError("尚未训练到确切百万步目标")
            self.final_holdout(completed)
            self.state["status"] = "completed"
            save_state(self.root, self.state)
            self.progress("completed", completed)
            return self.state
        except (PauseRequested, KeyboardInterrupt):
            # When a KeyboardInterrupt stops an incomplete optimizer update, the last
            # committed state is the only authoritative durable count.
            self.state = load_state(self.root)
            self.state["status"] = "paused"
            self.state["resume_note"] = "从最近已提交完整 rollout 检查点恢复，未持久化/中断的临时采样不计入正式步数"
            save_state(self.root, self.state)
            self.progress("paused", int(self.state["committed_new_steps"]))
            return self.state
        except BaseException as exc:
            self.state = load_state(self.root)
            self.state["status"] = "failed"
            self.state["error"] = str(exc)
            save_state(self.root, self.state)
            self.progress("failed", int(self.state["committed_new_steps"]))
            raise
        finally:
            if vec is not None:
                try: vec.close()
                except (EOFError, BrokenPipeError, ConnectionError): pass


def launch(game: GameConfig, plan: EvolutionPlan, root: Path, *, confirmed: bool, resume: bool, stop_requested=None) -> dict:
    plan.validate(game)
    root = root.expanduser().resolve()
    # Fail closed before creating a run, collecting demonstrations or spawning workers.
    assets = asset_manifest(game.mix_dir, confirmed=confirmed)
    def cancel_check():
        if stop_requested and stop_requested(): raise PauseRequested()
    cancel_check()
    seed = inspect_seed(game, plan)
    sig = plan_signature(game, plan, assets["fingerprint"], seed["sha256"])
    if resume:
        prior = load_state(root)
        validated_checkpoint(root, prior, sig, plan.rollout, plan.target_new_steps)
        if prior["status"] == "completed":
            raise ValueError("该正式运行已经完成；不要重复训练同一百万步计划")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("正式运行目录非空；使用 resume 或新的目录")
    console.print("[bold #69b5ff]▉ 开始真实地图逐张预检[/bold #69b5ff]")
    cert = preflight_maps(game, plan, assets, progress=lambda s: console.print(Text(s, style="green")), cancel_check=cancel_check)
    if not cert.get("passed"):
        raise ResourceBlocked("实际地图预检失败")
    if plan.device == "cuda" and not th.cuda.is_available():
        raise ValueError("指定 CUDA 但当前 PyTorch 无可用显卡")
    cancel_check()
    th.set_num_threads(plan.torch_threads)
    with exclusive_run(root):
        if not resume and any(p.name != ".evolution.lock" for p in root.iterdir()):
            raise ValueError("正式运行目录出现其它资料，拒绝覆盖")
        write_json(root / "preflight.json", cert)
        write_json(root / "assets_manifest.json", assets)
        if resume:
            state = load_state(root)
            checkpoint = validated_checkpoint(root, state, sig, plan.rollout, plan.target_new_steps)
            if state["status"] == "completed": raise ValueError("该正式运行已经完成")
        else:
            model = load_model(plan.seed_checkpoint, "chrono", device=plan.device,
                               rollout_overrides={"n_steps": plan.n_steps, "batch_size": plan.batch_size, "seed": plan.seed})
            state = {"schema": RUN_SCHEMA, "signature": sig, "status": "running",
                     "asset_fingerprint": assets["fingerprint"], "seed_sha256": seed["sha256"],
                     "target_new_steps": plan.target_new_steps, "seed_base_steps": int(seed["num_timesteps"]),
                     "committed_new_steps": -1, "last_validation_step": -1,
                     "stage": "S1", "champion": None, "champion_validation_report": None,
                     "champion_validation_score": None, "created_utc": utc(),
                     "validation_history": [], "checkpoint_history": [], "episode_batches": [],
                     "training_episode_counts": {"win":0,"loss":0,"draw":0}}
            runner = Runner(game, plan, root, state)
            checkpoint = runner.commit(model, 0)
            del model
        if (root/"STOP").exists():
            (root/"STOP").rename(root/f"STOP.consumed.{uuid4().hex[:8]}")
        write_json(root/"plan.json", {"game":asdict(game), "evolution":asdict(plan), "summary":plan.summary(game)})
        return Runner(game, plan, root, state, external_stop=stop_requested).run(checkpoint)


def status(root: Path) -> None:
    if not (root/"evolution_state.json").is_file():
        console.print("[yellow]正式百万步训练尚未启动：没有已提交运行记录。[/yellow]")
        return
    state = load_state(root)
    active_lock = (root/".evolution.lock").is_file()
    progress = json.loads((root/"progress.json").read_text(encoding="utf-8")) if (root/"progress.json").is_file() else {}
    t = Table(title="▉ RED-ALPHA 正式进化状态", border_style="#69b5ff")
    t.add_column("状态字段"); t.add_column("实际记录")
    for label, value in (("状态", state["status"]), ("正式已提交", state["committed_new_steps"]),
                         ("正式目标",state["target_new_steps"]), ("种子已有步数",state["seed_base_steps"]),
                         ("运行锁存在",str(active_lock)), ("课程阶段",state.get("stage")),
                         ("冠军验证得分",state.get("champion_validation_score")),
                         ("提交的训练局数",sum(state.get("training_episode_counts",{}).values())),
                         ("最新提交的检查点",state.get("checkpoint")), ("冠军",state.get("champion")),
                         ("最终留出报告",state.get("final_holdout_report"))):
        t.add_row(label,Text(str(value)))
    if active_lock:
        t.add_row("上次进度阶段", Text(str(progress.get("phase","-"))))
        t.add_row("上次内存完整决策",Text(str(progress.get("completed_new_steps_in_memory","-"))))
        t.add_row("上次观测吞吐",Text(f"{progress.get('new_steps_per_wall_second',0):.1f} 步/s"))
    console.print(t)
    if active_lock:
        console.print("[yellow]锁只表示存在运行记录，若旧进程异常退出请核实 PID；持久化进度以已提交为准。[/yellow]")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="赤潮 v2.0｜正式多地图100万步进化计划")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("plan","preflight","start","resume","wizard"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--mix-dir", default="")
        p.add_argument("--workers", type=int)
        p.add_argument("--confirm-owned-assets", action="store_true")
        p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
        if cmd=="preflight": p.add_argument("--report", type=Path)
    for cmd in ("status","stop"):
        p=sub.add_parser(cmd); p.add_argument("--run-dir",type=Path,default=DEFAULT_RUN)
    args=parser.parse_args(argv)
    try:
        root=args.run_dir.expanduser().resolve()
        if args.command=="status":
            status(root); return 0
        if args.command=="stop":
            state=load_state(root)
            if not (root/".evolution.lock").is_file() or state["status"]=="completed":
                raise ValueError("没有需要暂停的正式运行")
            (root/"STOP").write_text("Pause after complete rollout\n",encoding="utf-8")
            console.print("[yellow]已请求安全暂停：完成当前 PPO rollout 或退出独立评估后存档。[/yellow]")
            return 0
        if args.command=="wizard":
            banner()
            args.mix_dir=Prompt.ask("请填写合法红警2原版资源目录",default=args.mix_dir)
            args.confirm_owned_assets=Confirm.ask("确认你有权使用这些完整游戏资料",default=False)
            args.workers=IntPrompt.ask("并行进程数量（1/2/4/8）",default=args.workers or 4)
            args.command="resume" if (root/"evolution_state.json").is_file() else "start"
        game,plan=load_plan(args.config,args.mix_dir,args.workers)
        if args.command=="plan":
            show_plan(game,plan); return 0
        if args.command=="preflight":
            assets=asset_manifest(game.mix_dir,confirmed=args.confirm_owned_assets)
            inspect_seed(game,plan)
            cert=preflight_maps(game,plan,assets,progress=lambda s: console.print(Text(s,style="green")))
            if args.report: write_json(args.report.expanduser().resolve(),cert)
            console.print("[green]✓ 所有候选地图通过实际引擎预检；尚未开始 PPO 训练。[/green]")
            return 0
        show_plan(game,plan)
        out=launch(game,plan,root,confirmed=args.confirm_owned_assets,resume=args.command=="resume")
        console.print(Text(f"正式运行 {out['status']} | 已提交 {out['committed_new_steps']:,}/{out['target_new_steps']:,}"))
        status(root)
        return 0
    except ResourceBlocked as exc:
        console.print(Text(f"【未启动】{exc}",style="bold yellow"))
        return 2
    except KeyboardInterrupt:
        console.print("[yellow]已取消或暂停；检查已提交运行状态。[/yellow]")
        return 130
    except Exception as exc:
        console.print(Text(f"正式进化执行失败: {exc}",style="bold red"))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
