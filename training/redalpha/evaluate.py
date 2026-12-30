"""独立评估、健康检查、对局评分和小型 Elo 联赛。"""

from __future__ import annotations

from dataclasses import asdict, replace
import math, json, statistics, hashlib
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from .core import GameConfig
from .env import RedAlphaEnv
from .policy import Actor, get_actor, rival_engine, write_json


class DefaultMatches(int):
    """Distinguish the default minimum from an explicit fixed game count."""


def case_digest(cases):
    return hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()


class EvaluationPaused(Exception):
    """Cancelled before a complete evaluation matrix could be published."""


def wilson(wins: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p, z = wins / n, 1.959963984540054
    d = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / d
    width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, center - width), min(1.0, center + width)


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(r["outcome"] == "win" for r in rows)
    l = sum(r["outcome"] == "loss" for r in rows)
    d = n - w - l
    score = (w + 0.5 * d) / max(1, n)
    decisions = sum(int(r["episode_steps"]) for r in rows)
    invalid = sum(int(r["invalid_actions"]) for r in rows)
    # 相对固定 1000 分评估对手池的估算，不是公开战网 Elo。
    smooth = (w + 0.5 * d + 0.5) / (n + 1)
    timeouts = sum(r.get("reason") == "time_limit" for r in rows)
    first = [r["first_damage"] for r in rows if r.get("first_damage") is not None]
    return {
        "timeouts": timeouts,
        "true_draws": d - timeouts,
        "timeout_rate": timeouts / max(n, 1),
        "draw_rate": d / max(n, 1),
        "first_damage_median": statistics.median(first) if first else None,
        "no_damage_rate": 1 - len(first) / max(n, 1),
        **{
            "mean_" + k: sum(r.get(k, 0) for r in rows) / max(n, 1)
            for k in ("miner_damage", "refinery_damage")
        },
        "games": n,
        "wins": w,
        "losses": l,
        "draws": d,
        "win_rate": w / max(1, n),
        "score": score,
        "win_rate_ci95": list(wilson(w, n)),
        "mean_game_seconds": sum(r["game_seconds"] for r in rows) / max(1, n),
        "decisions": decisions,
        "invalid_actions": invalid,
        "invalid_rate": invalid / max(1, decisions),
        "reference_performance_elo": 1000 + 400 * math.log10(smooth / (1 - smooth)),
    }


def evaluate(
    actor: Actor,
    config: GameConfig,
    opponents: list[str],
    matches: int,
    seed: int,
    replay_dir: str = "",
    on_match: Callable[[dict], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict:
    if matches < 1 or not opponents:
        raise ValueError("至少一个对手且每个对手至少一场")
    for opponent in opponents:
        rival_engine(opponent, config.backend)
    if (
        getattr(getattr(actor, "model", None), "_decision_seconds", config.decision_seconds)
        != config.decision_seconds
    ):
        raise ValueError("评估决策间隔与模型不一致")
    config = replace(config, balanced_cycle=False)
    cycle = config.balanced_cases()
    cases = [dict(cycle[j % len(cycle)], seed=seed + j) for j in range(matches)]
    crashes = []
    rows: list[dict[str, Any]] = []
    per_opponent: dict[str, Any] = {}
    start = perf_counter()

    def check():
        if stop_requested and stop_requested():
            raise EvaluationPaused()

    for i, opponent in enumerate(opponents):
        check()
        directory = str(Path(replay_dir) / f"opponent_{i:02d}") if replay_dir else ""
        env = RedAlphaEnv(config, opponent=opponent, replay_dir=directory)
        own_rows = []
        try:
            for game in range(matches):
                check()
                # 随机种子用于地图/国家/规则对手；Chrono 0.80 不暴露引擎 PRNG seed。
                for attempt in range(2):
                    try:
                        env.search = getattr(actor, "search", False)
                        if env.search and config.decision_seconds != 3:
                            raise ValueError("一步前瞻要求3秒决策")
                        env.reset(seed=seed + game, options={"spec": cases[game]})
                        if hasattr(actor, "reset"):
                            actor.reset()
                        total_reward = 0.0
                        while True:
                            check()
                            action = actor.act(env.state, env.np_random, env.policy_obs())
                            before = perf_counter()
                            previous = env.frame.seconds
                            _, reward, terminal, truncated, info = env.step(action)
                            if env.search and config.backend == "chrono":
                                actor.game_speed = (env.frame.seconds - previous) / max(
                                    0.001, perf_counter() - before
                                )
                            total_reward += reward
                            if terminal or truncated:
                                break
                        break
                    except EvaluationPaused:
                        raise
                    except (RuntimeError, TimeoutError, ConnectionError) as exc:
                        crashes.append(dict(game=game, opponent=opponent, error=str(exc)))
                        env.close()
                        if attempt:
                            raise
                row = dict(info)
                if getattr(actor, "trace", None):
                    row["decisions_log"] = actor.trace
                row.update({"opponent_spec": opponent, "reward": total_reward, "match_number": game + 1})
                own_rows.append(row)
                rows.append(row)
                if on_match:
                    on_match(row)
        finally:
            env.close()
        per_opponent[opponent] = stats(own_rows)
    duration = perf_counter() - start
    results = list(per_opponent.values())
    key = [
        statistics.mean(r["win_rate"] for r in results),
        min(r["win_rate"] for r in results),
        statistics.mean(r["score"] for r in results),
        -statistics.mean(r["timeout_rate"] for r in results),
    ]
    return {
        "backend": config.backend,
        "actor": actor.name,
        "config": asdict(config),
        "seed": seed,
        "matches_per_opponent": matches,
        "opponents": per_opponent,
        "overall": stats(rows),
        "selection_key": key,
        "cases": cases,
        "case_sha256": case_digest(cases),
        "engine": "Chrono Divide 0.80.0" if config.backend == "chrono" else "toy v2",
        "checkpoint_sha256": getattr(getattr(actor, "model", None), "_checkpoint_digest", None),
        "crashes": crashes,
        "strategy": getattr(actor, "strategy", False),
        "search": getattr(actor, "search", False),
        "cycle_length": len(cycle),
        "full_cycles": matches % len(cycle) == 0,
        "strata": {
            k: {str(v): stats([r for r in rows if r[k] == v]) for v in {r[k] for r in rows}}
            for k in ("map", "learner_faction", "rival_faction", "swap_slots")
        },
        "elapsed_seconds": duration,
        "decisions_per_second": sum(r["episode_steps"] for r in rows) / max(0.001, duration),
        "matches": rows,
    }


def tournament(
    config: GameConfig,
    entries: list[str],
    matches: int,
    seed: int,
    output: Path,
    on_match: Callable[[dict], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict:
    if len(entries) < 2 or len(set(entries)) != len(entries):
        raise ValueError("联赛需要至少两个不重复的玩家")
    if matches < 1:
        raise ValueError("每组对抗场数至少 1")
    ratings = {spec: 1000.0 for spec in entries}
    totals = {spec: {"wins": 0, "losses": 0, "draws": 0, "games": 0} for spec in entries}
    pairs = []
    for i, a in enumerate(entries):
        actor = get_actor(a, config.backend)
        for j in range(i + 1, len(entries)):
            b = entries[j]
            report = evaluate(
                actor, config, [b], matches, seed, on_match=on_match, stop_requested=stop_requested
            )
            for row in report["matches"]:
                result = row["outcome"]
                score = {"win": 1, "draw": 0.5, "loss": 0}[result]
                expected = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))
                delta = 24 * (score - expected)
                ratings[a] += delta
                ratings[b] -= delta
                totals[a]["games"] += 1
                totals[b]["games"] += 1
                totals[a][{"win": "wins", "draw": "draws", "loss": "losses"}[result]] += 1
                totals[b][{"win": "losses", "draw": "draws", "loss": "wins"}[result]] += 1
            pairs.append({"first": a, "second": b, "stats": report["overall"], "matches": report["matches"]})
    leaderboard = sorted(
        [{"player": p, "elo": round(ratings[p], 2), **totals[p]} for p in entries],
        key=lambda v: v["elo"],
        reverse=True,
    )
    result = {
        "backend": config.backend,
        "seed": seed,
        "config": asdict(config),
        "rating_note": "本场离线循环赛内部 Elo，初始 1000，K=24；与战网排名无关。",
        "leaderboard": leaderboard,
        "pairs": pairs,
    }
    write_json(output, result)
    return result


def save_report(path, report):
    write_json(path, report)
    case_path = path.parent / "case.json"
    if case_path.exists() and json.loads(case_path.read_text(encoding="utf8")) != report["cases"]:
        case_path = path.with_suffix(".case.json")
    write_json(case_path, report["cases"])
    path.with_suffix(".jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in report["matches"]), encoding="utf8"
    )
