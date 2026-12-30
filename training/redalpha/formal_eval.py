"""固定地图×国家组合的独立评估矩阵。留出地图只在最终评估使用。"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Callable, Any

from .core import GameConfig
from .env import RedAlphaEnv
from .evaluate import stats
from .policy import Actor


class PauseRequested(Exception):
    pass


def evaluation_cases(maps: tuple[str, ...], repetitions: int, seed: int) -> list[dict]:
    if not maps or repetitions < 1:
        raise ValueError("评估矩阵不能为空")
    result = []
    pairs = (("allied", "allied"), ("allied", "soviet"), ("soviet", "allied"), ("soviet", "soviet"))
    for cycle in range((repetitions + 1) // 2):
        for pi, (a, b) in enumerate(pairs):
            for mi, map_name in enumerate(sorted(maps)):
                for rep in range(2 * cycle, min(repetitions, 2 * cycle + 2)):
                    result.append(
                        {
                            "map_name": map_name,
                            "factions": [a, b],
                            "swap_slots": bool(rep % 2),
                            "seed": seed + len(result),
                            "case_id": f"{mi:02d}-{pi}-{rep:02d}",
                        }
                    )
    return result


def evaluate_matrix(
    actor: Actor,
    game: GameConfig,
    maps: tuple[str, ...],
    opponents: tuple[str, ...],
    repetitions: int,
    seed: int,
    *,
    kind: str,
    stop_requested: Callable[[], bool] | None = None,
    on_match: Callable[[dict, int, int], None] | None = None,
    env_factory: Callable = RedAlphaEnv,
) -> dict[str, Any]:
    if game.backend != "chrono":
        raise ValueError("正式评估仅允许真实 chrono 游戏后端")
    if not opponents:
        raise ValueError("评估对手不能为空")
    cases = evaluation_cases(maps, repetitions, seed)
    rows: list[dict] = []
    total = len(cases) * len(opponents)
    start = perf_counter()
    for opponent in opponents:
        for map_name in maps:
            cfg = replace(game, maps=(map_name,), balanced_cycle=False)
            env = env_factory(cfg, opponent=opponent)
            try:
                for case in (c for c in cases if c["map_name"] == map_name):
                    if stop_requested and stop_requested():
                        raise PauseRequested()
                    env.reset(
                        seed=case["seed"],
                        options={
                            "spec": {
                                "map_name": case["map_name"],
                                "factions": case["factions"],
                                "swap_slots": case["swap_slots"],
                            }
                        },
                    )
                    reward_sum = 0.0
                    while True:
                        if stop_requested and stop_requested():
                            raise PauseRequested()
                        action = actor.act(env.state, env.np_random, env.policy_obs())
                        _, reward, terminal, truncated, info = env.step(action)
                        reward_sum += reward
                        if terminal or truncated:
                            break
                    if info["map"] != map_name or info["outcome"] not in ("win", "loss", "draw"):
                        raise RuntimeError("真实对局结果与固定评估组合不一致")
                    row = {
                        **info,
                        "opponent_spec": opponent,
                        "case_id": case["case_id"],
                        "swap_slots_requested": case["swap_slots"],
                        "reward": reward_sum,
                    }
                    rows.append(row)
                    if on_match:
                        on_match(row, len(rows), total)
            finally:
                env.close()
    if len(rows) != total:
        raise RuntimeError("评估矩阵未完整结束，不能选优")
    elapsed = perf_counter() - start
    return {
        "kind": kind,
        "backend": game.backend,
        "actor": actor.name,
        "maps": list(maps),
        "seed": seed,
        "repetitions_per_map_faction_pair": repetitions,
        "cases": cases,
        "case_count": total,
        "opponents": {o: stats([r for r in rows if r["opponent_spec"] == o]) for o in opponents},
        "by_map": {m: stats([r for r in rows if r["map"] == m]) for m in maps},
        "overall": stats(rows),
        "matches": rows,
        "elapsed_seconds": elapsed,
        "decisions_per_second": sum(r["episode_steps"] for r in rows) / max(0.001, elapsed),
        "reproducibility_note": "固定Python种子/地图/阵营/席位顺序。Chrono API 0.80未公开原生对局PRNG种子；结果不是逐tick可复现。",
    }
