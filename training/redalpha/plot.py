"""从实际训练日志生成离线曲线，不插值虚构不存在的战绩。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def plot_run(directory: Path, output: Path, window: int = 20) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = directory.expanduser().resolve()
    rows = []
    reports = []
    step_key = "training_step"
    if (directory/"evolution_state.json").is_file():
        from .evolution_store import load_state, relative_file
        state=load_state(directory)
        status={"backend":"chrono"}
        step_key="formal_new_step"
        for ref in state.get("episode_batches",[]):
            batch=json.loads(relative_file(directory,ref).read_text(encoding="utf-8"))
            rows.extend(r for r in batch["matches"] if r[step_key]<=state["committed_new_steps"])
        reports=[(int(r["new_steps"]),float(r["score"])) for r in state.get("validation_history",[])]
    else:
        status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        with (directory / "episodes.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        for path in sorted((directory / "evals").glob("eval_*.json")):
            if path.name.endswith(".case.json"): continue
            obj = json.loads(path.read_text(encoding="utf-8"))
            reports.append((int(obj["model_steps"]), float(obj["overall"]["score"])))
    if not rows:
        raise ValueError("尚无完整对局可绘制")
    rows.sort(key=lambda r: r[step_key])
    x = np.asarray([row[step_key] for row in rows])
    win = np.asarray([float(row["outcome"] == "win") for row in rows])
    score = np.asarray([{"win": 1.0, "draw": 0.5, "loss": 0.0}[r["outcome"]] for r in rows])
    reward = np.asarray([r["reward"] for r in rows], dtype=float)
    invalid = np.asarray([r["invalid_actions"] / max(1, r["episode_steps"]) for r in rows], dtype=float)
    def rolling(values):
        sums = np.concatenate(([0.0], np.cumsum(values)))
        return np.asarray([(sums[i + 1] - sums[max(0, i + 1 - window)]) / min(i + 1, window)
                           for i in range(len(values))])
    reports.sort()
    background, panel, text = "#0e151f", "#182330", "#d8e6f3"
    colors = {"score": "#ffd54f", "win": "#6ce39b", "reward": "#63adff", "invalid": "#ff6262"}
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.4), sharex=True, layout="constrained")
    fig.patch.set_facecolor(background)
    for ax in axes:
        ax.set_facecolor(panel)
        ax.tick_params(colors=text)
        ax.grid(True, alpha=0.17, color="#b1c5d9")
        for spine in ax.spines.values(): spine.set_color("#354658")
        ax.yaxis.label.set_color(text)
    axes[0].plot(x, rolling(score) * 100, color=colors["score"], linewidth=2, label="Rolling training score")
    axes[0].plot(x, rolling(win) * 100, color=colors["win"], linewidth=1.6, label="Rolling training win rate")
    if any("reason" in r for r in rows):
        axes[0].plot(x,rolling(np.array([float(r.get("reason")=="time_limit") for r in rows]))*100,
                     color="#ff9166",linewidth=1.4,label="Rolling timeout rate")
    if reports:
        axes[0].scatter([a for a, _ in reports], [b * 100 for _, b in reports],
                        marker="D", color="#8bcbff", s=60, label="Independent eval score", zorder=5)
    axes[0].set_ylim(-3, 103)
    axes[0].set_ylabel("Score / win (%)")
    axes[0].legend(loc="best", frameon=False, labelcolor=text)
    axes[1].plot(x, rolling(reward), color=colors["reward"], linewidth=1.8)
    axes[1].axhline(0, color="#778899", alpha=.5, linewidth=1)
    axes[1].set_ylabel("Mean reward")
    axes[2].plot(x, rolling(invalid) * 100, color=colors["invalid"], linewidth=1.8)
    axes[2].set_ylabel("Rejected actions (%)")
    axes[2].set_xlabel("Collected PPO decisions", color=text)
    fig.suptitle("RED-ALPHA / " + str(status["backend"]).upper() +
                 f"   {len(rows)} completed games   |   rolling window = {window}",
                 color="#ffd54f", fontsize=15, fontweight="bold")
    path = output.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor=background)
    plt.close(fig)
    return path
