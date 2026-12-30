from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from typing import Any

import torch
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt, Confirm
from rich.text import Text
from rich.table import Table

from . import __version__
from .backend import ChronoBackend
from .core import Action, GameConfig, SCHEMA_ID, N_ACTIONS, N_FEATURES
from .display import banner, backend_notice, console, one_match, show_report, show_leaderboard, show_status
from .env import RedAlphaEnv
from .evaluate import evaluate, tournament, DefaultMatches
from .export import export_onnx
from .plot import plot_run
from .policy import get_actor, read_meta, write_json
from .trainer import RESUME_FIELDS, AblationConfig, TrainConfig, train


def csv_values(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def mix_default() -> str:
    return os.environ.get("REDALPHA_MIX_DIR", "")


def game_arguments(parser: argparse.ArgumentParser, *, required: bool = False, default="toy"):
    parser.add_argument(
        "--backend",
        choices=("toy", "chrono"),
        required=required,
        default=default,
        help="toy=教学仿真；chrono=真实红警2复刻引擎",
    )
    parser.add_argument("--mix-dir", default=mix_default(), help="已有合法红警2游戏资源目录")
    parser.add_argument("--maps", default="mp06t2.map", help="地图文件名，以逗号分隔")
    parser.add_argument("--faction", choices=("random", "allied", "soviet"), default="random")
    parser.add_argument("--opponent-faction", choices=("random", "allied", "soviet"), default="random")
    parser.add_argument("--decision-seconds", type=float, default=3.0, help="每次宏观决策间隔的游戏秒数")
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument("--credits", type=int, default=10000)
    parser.add_argument("--starting-units", type=int, default=0)
    parser.add_argument(
        "--opening",
        choices=("learn", "guided"),
        default="learn",
        help="learn 从基地车学习；guided 双方同规则基础开局，学习中后期",
    )
    parser.add_argument("--opening-seconds", type=float, default=420.0)
    parser.add_argument("--balanced-cycle", action="store_true", help="每个周期均衡地图、国家和席位")
    parser.add_argument("--node", default="node")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--shaping", type=float, default=0.10)


def training_arguments(parser: argparse.ArgumentParser):
    default = AblationConfig()
    parser.add_argument("--arch", choices=("mlp", "recurrent"), default="mlp")
    parser.add_argument("--transformer", choices=("on", "off"), default="on")
    for name in ("freeze_tower_steps", "memory_dim", "window", "bptt", "warmup"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(default, name))
    parser.add_argument("--aux-memory-coef", type=float, default=None)
    parser.add_argument("--init-from", default="")
    for key, value, help_text in (
        ("steps", default.steps, "新增训练决策总数"),
        ("workers", default.workers, "并行独立游戏进程"),
        ("seed", default.seed, "训练随机种子"),
        ("n-steps", default.n_steps, "每环境 PPO rollout 长度"),
        ("batch-size", default.batch_size, "PPO 小批量"),
        ("epochs", default.epochs, "每次 PPO 优化轮数"),
        ("hidden", default.hidden, "策略/价值网络隐藏层宽度"),
        ("checkpoint-every", default.checkpoint_every, "保存冻结模型步数间隔"),
        ("eval-every", default.eval_every, "自动评估步数间隔；0=禁用"),
        ("eval-matches", default.eval_matches, "每个评估对手的场数"),
        ("eval-seed", default.eval_seed, "独立评估种子"),
        ("bc-episodes", default.bc_episodes, "规则模仿对局数；0=不模仿"),
        ("bc-epochs", default.bc_epochs, "规则模仿优化轮数"),
        ("torch-threads", default.torch_threads, "每工作进程 PyTorch 线程数"),
    ):
        parser.add_argument(
            "--" + key,
            type=int,
            default=None if key.replace("-", "_") in RESUME_FIELDS else value,
            help=help_text,
        )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--ent-coef", type=float)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--gae-lambda", type=float)
    parser.add_argument("--reward-version", choices=("v2", "v21"), default="v2")
    parser.add_argument("--opponent-pool", choices=("v2", "v21"), default="v2")
    parser.add_argument("--pool-best-model", default="")
    parser.add_argument("--pool-latest-model", default="")
    parser.add_argument("--eval-opponents", default=None)
    parser.add_argument("--eval-maps", default="", help="建议与训练地图分开")
    parser.add_argument(
        "--opponent",
        default=default.opponent,
        help="curriculum、mixed、curriculum-supalosa、supalosa（仅 chrono）、rule:balanced 等，或可信模型路径",
    )
    parser.add_argument("--no-self-play", action="store_true", help="关闭自动冻结联赛")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", default="", help="完整模型 ZIP 路径（同目录配套元数据）")


def config_from_args(a: argparse.Namespace) -> GameConfig:
    values = {f.name: getattr(a, f.name) for f in fields(GameConfig)}
    values["maps"] = csv_values(values["maps"])
    if values["mix_dir"]:
        values["mix_dir"] = str(Path(values["mix_dir"]).expanduser().resolve())
    return GameConfig(**values)


def train_spec_from_args(a: argparse.Namespace) -> TrainConfig:
    values = {
        f.name: getattr(a, f.name)
        for f in fields(AblationConfig)
        if f.name not in ("self_play", "resume_keys")
    }
    values["resume_keys"] = tuple(k for k in RESUME_FIELDS if values[k] is not None)
    for k in RESUME_FIELDS:
        if values[k] is None:
            del values[k]
    values["transformer"] = a.transformer == "on"
    if a.arch == "recurrent":
        defaults = dict(epochs=3, batch_size=1024, ent_coef=0.008, gae_lambda=0.98, target_kl=0.02)
        for key, value in defaults.items():
            if key not in values["resume_keys"]:
                values[key] = value
    values["self_play"] = not a.no_self_play
    values["eval_opponents"] = (
        csv_values(values["eval_opponents"]) if values["eval_opponents"] else TrainConfig.eval_opponents
    )
    values["eval_maps"] = csv_values(values["eval_maps"])
    return AblationConfig(**values)


def doctor(cfg: GameConfig) -> None:
    rows = [
        ("Python", sys.version.split()[0]),
        ("模型协议", f"{SCHEMA_ID} | 226 × 4 = {N_FEATURES} / {N_ACTIONS}"),
    ]
    for pkg in ("numpy", "gymnasium", "torch", "stable-baselines3", "sb3-contrib", "rich"):
        rows.append((pkg, md.version(pkg)))
    from .devices import probe

    rows.append(("CUDA 前反向探针", str(probe())))
    if shutil.which(cfg.node):
        version = subprocess.run(
            [cfg.node, "--version"], capture_output=True, text=True, timeout=8, check=True
        ).stdout.strip()
        rows.append(("Node", version))
    else:
        rows.append(("Node", "未安装（toy 不需要）"))
    t = Table(title="▉ 环境核验", border_style="#69b5ff")
    t.add_column("组件")
    t.add_column("状态")
    for k, v in rows:
        t.add_row(k, Text(str(v)))
    console.print(t)
    if cfg.backend == "chrono" and not cfg.mix_dir:
        with_bridge = ChronoBackend(cfg, init=False)
        try:
            console.print(f"[green]✓[/green] 桥接器握手成功: {with_bridge.hello['engine']}")
            console.print("[yellow]尚未连接游戏资源。请附加 --mix-dir 和 --maps 完成游戏核验。[/yellow]")
        finally:
            with_bridge.close()
        return
    backend_notice(cfg.backend)
    env = RedAlphaEnv(replace(cfg, opening="learn"), opponent="rule:idle")
    try:
        obs, info = env.reset(seed=1)
        if len(obs) != 904 or len(env.state.encode()) != 226 or len(env.action_masks()) != 30:
            raise RuntimeError("v2 维度错误")
        if not env.action_masks()[Action.DEPLOY]:
            raise RuntimeError("初始局未提供合法基地车展开指令，请核对地图与起始单位")
        _, _, _, _, info = env.step(Action.DEPLOY)
        if not info["action_executed"] or info["tick"] <= 0:
            raise RuntimeError("游戏没有接受基地车指令或 tick 未前进")
        console.print(
            f"[green]✓[/green] 实际 reset/step 成功 | 地图 {info['map']} | "
            f"tick {info['tick']} | 基地 {info['base']} | 观测 {len(obs)}"
        )
    finally:
        env.close()


def train_from_file(path: Path, resume: str = "", run_dir: Path | None = None) -> dict:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("game"), dict) or "backend" not in data["game"]:
        raise ValueError("配置中必须明确 [game].backend = toy 或 chrono")
    game = dict(data["game"])
    if game.get("mix_dir"):
        directory = Path(game["mix_dir"]).expanduser()
        game["mix_dir"] = str((directory if directory.is_absolute() else path.parent / directory).resolve())
    spec = dict(data.get("training", {}))
    for key in ("maps",):
        if key in game:
            if not isinstance(game[key], list):
                raise ValueError(f"[game].{key} 必须使用 TOML 数组")
            game[key] = tuple(game[key])
    for key in ("eval_maps", "eval_opponents"):
        if key in spec:
            if not isinstance(spec[key], list):
                raise ValueError(f"[training].{key} 必须使用 TOML 数组")
            spec[key] = tuple(spec[key])
    spec["resume_keys"] = tuple(k for k in RESUME_FIELDS if k in spec)
    cfg, training = GameConfig(**game), AblationConfig(**spec)
    backend_notice(cfg.backend)
    return train(cfg, training, run_dir, resume)


def menu() -> None:
    cfg = GameConfig()
    while True:
        banner()
        console.print(
            Panel(
                "1  教学仿真演示 / 无需红警资源\n"
                "2  环境自检（真实游戏或教学）\n"
                "3  真实红警2模型训练\n"
                "4  教学强化学习训练\n"
                "5  继续训练可信模型\n"
                "6  独立胜率评估\n"
                "7  查看训练状态\n"
                "8  模型内部联赛\n"
                "9  导出 ONNX（可选）\n"
                "E  正式100万步进化联赛\n"
                "G  高级图形指挥中心\n"
                "0  退出",
                title="SELECT MODE",
                border_style="#69b5ff",
            )
        )
        choice = Prompt.ask("选择", choices=list("1234567890EG"), default="G")
        if choice == "0":
            break
        try:
            if choice == "1":
                demo = GameConfig(backend="toy", max_minutes=5.0)
                backend_notice("toy")
                report = evaluate(
                    get_actor("rule:balanced", "toy"),
                    demo,
                    ["rule:rush", "rule:defense"],
                    1,
                    42,
                    on_match=one_match,
                )
                show_report(report)
            elif choice == "E":
                from .evolution import main as evolve

                evolve(["wizard"])
            elif choice == "G":
                from .gui_server import main as gui_main

                gui_main([])
            elif choice == "7":
                path = Path(Prompt.ask("训练目录（例如 runs/toy_...）")).expanduser()
                show_status(path)
            elif choice == "9":
                checkpoint = Prompt.ask("可信模型 ZIP 路径")
                output = Path(Prompt.ask("ONNX 输出路径", default="policy.onnx"))
                console.print("已导出: " + str(export_onnx(checkpoint, output)), markup=False)
            elif choice == "5":
                checkpoint = Prompt.ask("可信模型 ZIP 路径")
                meta = read_meta(checkpoint)
                gc = dict(meta.get("game_config", {}))
                if not gc:
                    raise ValueError("模型没有训练环境配置，请使用命令行指定全部参数")
                gc["maps"] = tuple(gc.get("maps", ["mp06t2.map"]))
                if meta["backend"] == "chrono":
                    gc["mix_dir"] = Prompt.ask("合法红警2 MIX 目录", default=gc.get("mix_dir", ""))
                    gc["maps"] = csv_values(Prompt.ask("训练地图", default=",".join(gc["maps"])))
                cfg = GameConfig(**gc)
                steps = IntPrompt.ask("新增决策步数", default=10000)
                workers = IntPrompt.ask("并行进程", default=1)
                ts = dict(meta.get("train_config", {}))
                ts.update(steps=steps, workers=workers, bc_episodes=0, init_from="")
                for k in ("eval_opponents", "eval_maps"):
                    if k in ts:
                        ts[k] = tuple(ts[k])
                # Resume PPO keeps the previous model's own n_steps/batch_size.
                ts["batch_size"] = min(int(ts.get("batch_size", 512)), int(ts.get("n_steps", 512)) * workers)
                train(cfg, AblationConfig(**ts), resume=checkpoint)
            elif choice in ("2", "3", "4", "6", "8"):
                backend = (
                    "chrono"
                    if choice == "3"
                    else (
                        "toy"
                        if choice == "4"
                        else Prompt.ask("游戏环境", choices=["toy", "chrono"], default="toy")
                    )
                )
                mix = (
                    Prompt.ask("合法红警2 MIX 资源目录", default=mix_default()) if backend == "chrono" else ""
                )
                maps = (
                    csv_values(Prompt.ask("地图", default="mp06t2.map"))
                    if backend == "chrono"
                    else ("mp06t2.map",)
                )
                minutes = float(Prompt.ask("每局最大游戏分钟", default="20"))
                opening = (
                    Prompt.ask("开局模式", choices=["guided", "learn"], default="learn")
                    if backend == "chrono" and choice != "2"
                    else "learn"
                )
                cfg = GameConfig(
                    backend=backend, mix_dir=mix, maps=maps, max_minutes=minutes, opening=opening
                )
                if choice == "2":
                    doctor(cfg)
                elif choice == "6":
                    actor = Prompt.ask("模型 ZIP 或 rule:balanced")
                    opponents = list(
                        csv_values(
                            Prompt.ask(
                                "评估对手",
                                default="rule:balanced,rule:rush,rule:defense"
                                + (",supalosa" if backend == "chrono" else ""),
                            )
                        )
                    )
                    matches = IntPrompt.ask("每种对手对局数", default=24)
                    report = evaluate(
                        get_actor(actor, backend), cfg, opponents, matches, 34001, on_match=one_match
                    )
                    write_json(Path("runs") / "benchmark_last.json", report)
                    show_report(report)
                elif choice == "8":
                    entries = list(
                        csv_values(
                            Prompt.ask(
                                "联赛玩家，逗号分隔",
                                default="rule:balanced,rule:rush,rule:economy,rule:defense",
                            )
                        )
                    )
                    matches = IntPrompt.ask("每组比赛场数", default=4)
                    result = tournament(
                        cfg, entries, matches, 34001, Path("runs") / "league_last.json", one_match
                    )
                    show_leaderboard(result)
                else:
                    steps = IntPrompt.ask("训练决策步数", default=100000 if backend == "chrono" else 10000)
                    workers = IntPrompt.ask("并行独立游戏进程", default=2)
                    bc = IntPrompt.ask("规则模仿对局数", default=80)
                    spec = TrainConfig(steps=steps, workers=workers, bc_episodes=bc)
                    backend_notice(backend)
                    train(cfg, spec)
        except KeyboardInterrupt:
            console.print("\n[yellow]已暂停。[/yellow]")
        except Exception as exc:
            console.print(Text(f"执行失败: {exc}", style="bold red"))
        try:
            input("按回车返回主菜单……")
        except (KeyboardInterrupt, EOFError):
            break


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="redalpha", description="赤潮 V2.0.0 | 游戏强化学习训练中心")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command")
    sub.add_parser("menu", help="中文像素风互动控制台")
    sub.add_parser("gui", help="打开本地图形指挥中心")
    check = sub.add_parser("doctor", help="检查依赖和真实游戏 reset/step")
    game_arguments(check)
    maps = sub.add_parser("maps", help="列出红警2引擎地图 ID")
    game_arguments(maps, default="chrono")
    t = sub.add_parser("train", help="新建/继续 MaskablePPO 训练")
    game_arguments(t, required=True)
    training_arguments(t)
    probe = sub.add_parser("probe-memory", help="合成敌建筑象限记忆探针")
    probe.add_argument("--model")
    probe.add_argument("--backend", choices=("toy", "chrono"), default="toy")
    probe.add_argument("--episodes", type=int, default=400)
    probe.add_argument("--gap-steps", type=int, default=20)
    probe.add_argument("--seed", type=int, default=0)
    probe.add_argument("--transformer", choices=("on", "off"), default="on", help="仅用于随机记忆")
    migrate = sub.add_parser("migrate-recurrent", help="迁移旧 MLP 至记忆架构")
    migrate.add_argument("--model", required=True)
    migrate.add_argument("--output", required=True)
    migrate.add_argument("--backend", choices=("toy", "chrono"), required=True)
    migrate.add_argument("--transformer", choices=("on", "off"), default="on")
    tc = sub.add_parser("train-config", help="从 TOML 参数文件开始训练")
    tc.add_argument("--config", type=Path, required=True)
    tc.add_argument("--resume", default="")
    tc.add_argument("--run-dir", type=Path)
    for name, help_text in (
        ("benchmark", "独立评估"),
        ("match", "运行一场并可保存录像"),
        ("demo", "无资产教学演示"),
    ):
        b = sub.add_parser(name, help=help_text)
        game_arguments(b, required=name != "demo")
        b.add_argument("--actor", "--model", dest="actor", default="rule:balanced")
        b.add_argument("--opponents", default="rule:rush" if name == "match" else None)
        b.add_argument("--matches", type=int, default=1 if name != "benchmark" else DefaultMatches(24))
        b.add_argument("--strategy", action="store_true")
        b.add_argument("--search", action="store_true")
        b.add_argument("--seed", type=int, default=34001)
        b.add_argument("--replay-dir", default="")
        b.add_argument("--output", type=Path)
    league = sub.add_parser("league", help="离线循环赛及内部 Elo")
    game_arguments(league, required=True)
    league.add_argument("--players", nargs="+", required=True)
    league.add_argument("--matches", type=int, default=5)
    league.add_argument("--seed", type=int, default=34001)
    league.add_argument("--output", type=Path, default=Path("runs/league_last.json"))
    for name in ("status", "stop"):
        item = sub.add_parser(name, help="读取训练状态" if name == "status" else "请求训练安全存档后暂停")
        item.add_argument("--run-dir", type=Path, required=True)
    plot = sub.add_parser("plot", help="根据真实训练日志生成奖励与评估曲线")
    plot.add_argument("--run-dir", type=Path, required=True)
    plot.add_argument("--output", type=Path)
    ex = sub.add_parser("export-onnx", help="从可信模型导出带掩码的模型")
    ex.add_argument("--model", required=True)
    ex.add_argument("--output", type=Path, default=Path("policy.onnx"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    command = args.command or "menu"
    try:
        if command == "menu":
            menu()
        elif command == "gui":
            from .gui_server import main as gui_main

            return gui_main([])
        elif command in ("status", "stop"):
            directory = args.run_dir.expanduser().resolve()
            if not (directory / "run.json").is_file():
                raise ValueError("不是 RED-ALPHA 训练目录")
            if command == "stop":
                (directory / "STOP").write_text("pause requested\n", encoding="utf-8")
                console.print("[yellow]已请求暂停；训练器将在下一次回调保存模型后退出。[/yellow]")
            else:
                show_status(directory)
        elif command == "probe-memory":
            from .probe import run_probe

            torch.set_num_threads(1)
            report = run_probe(args.model, args.backend, args.episodes, args.gap_steps, args.seed,
                               args.transformer == "on")
            print(json.dumps(report, ensure_ascii=False))
        elif command == "migrate-recurrent":
            from .migrate import migrate_model

            torch.set_num_threads(1)
            report = migrate_model(args.model, args.output, args.backend, args.transformer == "on")
            print(json.dumps(report, ensure_ascii=False))
        elif command == "export-onnx":
            console.print("已导出: " + str(export_onnx(args.model, args.output)), markup=False)
        elif command == "plot":
            console.print(
                "已生成: " + str(plot_run(args.run_dir, args.output or args.run_dir / "training_curve.png")),
                markup=False,
            )
        elif command == "train-config":
            banner()
            train_from_file(args.config.expanduser().resolve(), args.resume, args.run_dir)
        else:
            cfg = config_from_args(args)
            banner()
            if command == "doctor":
                doctor(cfg)
            elif command == "maps":
                if cfg.backend != "chrono":
                    raise ValueError("真实游戏地图需要 --backend chrono")
                engine = ChronoBackend(cfg)
                try:
                    for name in engine.maps:
                        console.print(name, markup=False)
                    console.print(f"共 {len(engine.maps)} 个引擎地图 ID；实际可用性以 reset 成功为准。")
                finally:
                    engine.close()
            elif command == "train":
                backend_notice(cfg.backend)
                train(cfg, train_spec_from_args(args), args.run_dir, args.resume)
            elif command == "league":
                backend_notice(cfg.backend)
                result = tournament(cfg, args.players, args.matches, args.seed, args.output, one_match)
                show_leaderboard(result)
            else:
                backend_notice(cfg.backend)
                torch.set_num_threads(1)
                if not args.actor.startswith("rule:"):
                    meta = read_meta(args.actor, cfg.backend)
                    old_opening = meta.get("game_config", {}).get("opening", "learn")
                    if old_opening != cfg.opening:
                        console.print(
                            f"[yellow]模型训练开局为 {old_opening}，当前评估为 {cfg.opening}；建议一致。[/yellow]"
                        )
                if isinstance(args.matches, DefaultMatches):
                    length = len(cfg.balanced_cases())
                    args.matches = ((24 + length - 1) // length) * length
                if command == "match" and (args.matches != 1 or len(csv_values(args.opponents)) != 1):
                    raise ValueError("match 只接受一个对手、一场比赛")
                args.opponents = args.opponents or (
                    "rule:balanced,rule:rush,rule:defense" + (",supalosa" if cfg.backend == "chrono" else "")
                )
                actor = get_actor(args.actor, cfg.backend)
                if args.search or args.strategy:
                    if not hasattr(actor, "model"):
                        raise ValueError("战略偏置和前瞻需要 v2 模型")
                    actor.strategy = args.strategy
                    actor.search = args.search
                report = evaluate(
                    actor,
                    cfg,
                    list(csv_values(args.opponents)),
                    args.matches,
                    args.seed,
                    args.replay_dir,
                    one_match,
                )
                show_report(report)
                if args.output:
                    from .evaluate import save_report

                    save_report(args.output.expanduser().resolve(), report)
    except KeyboardInterrupt:
        console.print("\n[yellow]已取消操作。[/yellow]")
        return 130
    except Exception as exc:
        console.print(Text(f"RED-ALPHA 执行失败: {exc}", style="bold red"))
        if os.environ.get("REDALPHA_DEBUG") == "1":
            import traceback

            traceback.print_exc()
        return 1
    return 0
