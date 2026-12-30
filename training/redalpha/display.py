"""黄/绿/红/蓝的中文像素风命令行控制台。"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console(highlight=False, color_system="auto")


def banner() -> None:
    title = Text()
    title.append("▉▉▉  ", style="bold #ffca28")
    title.append("赤 潮  RED-ALPHA", style="bold #ff5252")
    title.append("  /  V2.0.0 226 × 4 / 30\n", style="bold #69b5ff")
    title.append("本地游戏 · 强化学习训练中心 · 自我对战联赛", style="#7ce291")
    console.print(Panel(title, border_style="#ffca28", expand=True))


def backend_notice(backend: str) -> None:
    if backend == "toy":
        console.print("[bold yellow]【TOY / 教学仿真】[/bold yellow] 此模式仅验证算法，模型不可冒充真实红警2模型。")
    else:
        console.print("[bold #7ce291]【CHRONO / 真实红警2复刻引擎】[/bold #7ce291] 本地 1v1，双方同规则，离线训练。")


def show_report(report: dict) -> None:
    table = Table(title="▉ 离线独立评估", header_style="bold #69b5ff", border_style="#455a64")
    for column in ("对手", "场", "胜", "负", "平","超时", "胜率", "得分率", "指令拒绝率"):
        table.add_column(column, justify="left" if column == "对手" else "right")
    for name, row in report["opponents"].items():
        table.add_row(
            Text(name), str(row["games"]), f"[green]{row['wins']}[/green]",
            f"[red]{row['losses']}[/red]", str(row["draws"]),str(row.get("timeouts","-")), f"{row['win_rate']:.1%}",
            f"{row['score']:.1%}", f"{row['invalid_rate']:.2%}",
        )
    row = report["overall"]
    table.add_row("[bold yellow]合计[/bold yellow]", str(row["games"]), str(row["wins"]),
                  str(row["losses"]), str(row["draws"]),str(row.get("timeouts","-")), f"{row['win_rate']:.1%}",
                  f"{row['score']:.1%}", f"{row['invalid_rate']:.2%}")
    console.print(table)
    bounds = row["win_rate_ci95"]
    console.print(f"95%胜率区间: {bounds[0]:.1%}～{bounds[1]:.1%} | "
                  f"总决策 {row['decisions']} | {report['decisions_per_second']:.1f} 步/秒")


def show_leaderboard(report: dict) -> None:
    table = Table(title="▉ 内部联赛榜", border_style="#455a64", header_style="bold #ffca28")
    for column in ("排名", "选手", "Elo", "场", "胜", "负", "平"):
        table.add_column(column)
    for i, row in enumerate(report["leaderboard"], 1):
        table.add_row(str(i), Text(row["player"]), f"{row['elo']:.1f}", str(row["games"]),
                      str(row["wins"]), str(row["losses"]), str(row["draws"]))
    console.print(table)
    console.print(Text(report["rating_note"], style="#69b5ff"))


def one_match(row: dict) -> None:
    label, color = {"win": ("胜利", "green"), "loss": ("负", "red"), "draw": ("平局", "yellow")}[row["outcome"]]
    console.print(
        Text.assemble((f"▉ {label:<3} ", color),
                      f"地图 {row['map']} | {row['learner_faction']} / {row['rival_faction']} | "
                      f"{row['opponent']} | {row['game_seconds']:.1f}s | "
                      f"步数 {row['episode_steps']} | 拒绝 {row['invalid_actions']}")
    )


def status_line(step: int, goal: int, episodes: int, wins: int, losses: int, draws: int,
                speed: float, illegal: float, opponent: str) -> None:
    percent = min(1.0, step / max(1, goal))
    bar = "█" * int(percent * 20) + "░" * (20 - int(percent * 20))
    total = max(1, wins + losses + draws)
    console.print(Text.assemble(
        ("▰ PPO ", "#69b5ff"), (bar, "#ffca28"),
        f" {step:,}/{goal:,} | {percent:.1%} | {speed:.1f}步/s | 局 {episodes} ",
        (f"胜 {wins} ", "#7ce291"), (f"负 {losses} ", "#ff5252"), (f"平 {draws} ", "#ffca28"),
        f"| 近局胜率 {wins/total:.1%} | 拒绝 {illegal:.2%} | {opponent}",
    ))


def show_status(directory: Path) -> None:
    data = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    logs = deque(maxlen=40)
    if (directory / "episodes.jsonl").is_file():
        with (directory / "episodes.jsonl").open("r", encoding="utf-8") as history:
            for line in history:
                try:
                    logs.append(json.loads(line))
                except json.JSONDecodeError:
                    # A currently appended line may be incomplete; ignore only that record.
                    continue
    rows = Table(border_style="#455a64", header_style="#69b5ff")
    rows.add_column("训练状态"); rows.add_column("数值")
    for key, label in (("status", "运行状态"), ("backend", "游戏后端"), ("num_timesteps", "累计决策"),
                       ("goal", "本轮目标"), ("ppo_updates", "PPO 优化计数"), ("session_episodes", "本轮完整对局"),
                       ("league_snapshots", "冻结模型"), ("best_eval_score", "最佳评估得分率")):
        value = data.get(key, "-")
        if key == "best_eval_score" and isinstance(value, (float, int)):
            value = f"{value:.1%}"
        rows.add_row(label, Text(str(value)))
    console.print(rows)
    if logs:
        rewards = [float(row.get("reward", 0)) for row in logs]
        lo, hi = min(rewards), max(rewards)
        scale = max(1e-6, hi - lo)
        chars = "▁▂▃▄▅▆▇█"
        trend = "".join(chars[min(7, int((r - lo) / scale * 7))] for r in rewards)
        outcomes = Text()
        for row in logs:
            outcomes.append("■", style={"win": "#7ce291", "loss": "#ff5252", "draw": "#ffca28"}.get(row["outcome"], "white"))
        console.print(Panel(Text.assemble(("近局奖励 ", "#69b5ff"), (trend, "#7ce291"),
                              f"  均值 {sum(rewards)/len(rewards):.3f}\n", ("近局结果 ", "#69b5ff"), outcomes),
                            title="像素状态监视", border_style="#ffca28"))
