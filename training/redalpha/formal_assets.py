"""正式真实资源门禁，地图连通、双方基础开局及实际 tick 预检。绝不下载或生成游戏资源。"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable
import numpy as np

from .backend import ChronoBackend
from .core import Action, GameConfig
from .evolution_plan import EvolutionPlan, digest_json
from .policy import sha256_file
from .rules import opening_action, opening_ready


class ResourceBlocked(RuntimeError):
    pass


# Conservative placeholder checks, not claims that size proves authenticity or ownership.
# Prior upstream headless development fixture had the three required MIX files as tiny stubs.
REQUIRED_MIN_SIZE = {"ra2.mix": 1024*1024, "language.mix": 128*1024, "multi.mix": 128*1024}


def asset_manifest(directory: str, *, confirmed: bool) -> dict:
    if not confirmed:
        raise ResourceBlocked("请明确确认使用你合法拥有/获授权的原版 RA2 资源；不会自动下载游戏")
    if not directory or not Path(directory).expanduser().is_dir():
        raise ResourceBlocked("缺少完整原版 RA2 资源目录，请提供 --mix-dir")
    root = Path(directory).expanduser().resolve()
    if any(part.lower() in {"_ra2_test_reference", "headless-mix", "test-fixture", "fixtures"}
           for part in root.parts):
        raise ResourceBlocked("正式进化禁止使用上游开发测试素材目录")
    files = {}
    for entry in root.iterdir():
        if not entry.is_file() or entry.suffix.lower() not in (".mix", ".map", ".mpr", ".mmx", ".ini", ".pkt"):
            continue
        key = entry.name.lower()
        if key in files:
            raise ResourceBlocked(f"游戏资料有重名（忽略大小写）: {entry.name}")
        files[key] = entry
    for name, minimum in REQUIRED_MIN_SIZE.items():
        if name not in files or files[name].stat().st_size < minimum:
            raise ResourceBlocked(f"缺少完整的 {name}（占位/开发测试文件不能启动正式训练）")
    entries = [{"name": name, "bytes": f.stat().st_size, "sha256": sha256_file(f)}
               for name, f in sorted(files.items())]
    return {"available": True, "source": "user-supplied-original-ra2-confirmed",
            "file_count": len(entries), "files": entries, "fingerprint": digest_json(entries)}


def preflight_maps(game: GameConfig, plan: EvolutionPlan, assets: dict, *,
                   engine_factory: Callable = ChronoBackend,
                   progress: Callable[[str], None] | None = None,
                   cancel_check: Callable[[], None] | None = None) -> dict:
    # All callers must first pass asset_manifest; no map is deemed verified by its name alone.
    if assets.get("available") is not True or assets.get("source") != "user-supplied-original-ra2-confirmed":
        raise ResourceBlocked("正式训练的资源门禁尚未通过")
    game.validate()
    plan.validate(game)
    if cancel_check: cancel_check()
    engine = engine_factory(game)
    rng = np.random.default_rng(plan.seed)
    checked = []
    start = perf_counter()
    try:
        if engine.hello.get("mode") != "offline-only":
            raise ResourceBlocked("仅允许本地离线游戏引擎")
        for group, maps in (("train", tuple(game.maps)), ("validation", plan.validation_maps),
                            ("holdout", plan.holdout_maps)):
            for name in maps:
                if cancel_check: cancel_check()
                if name not in engine.maps:
                    raise ResourceBlocked(f"{group} 地图 {name} 未出现在实际资源地图列表中")
                cases, geometry = [], None
                for i, factions in enumerate((("allied", "soviet"), ("soviet", "allied"))):
                    if cancel_check: cancel_check()
                    spec = game.reset_spec(rng)
                    spec.update(map_name=name, factions=list(factions), swap_slots=bool(i))
                    frame = engine.reset(spec)
                    info = engine.map_info()
                    if info.get("map_name") != name or info.get("players") != 2 or not info.get("ground_connected"):
                        raise ResourceBlocked(f"地图 {name} 未通过双人陆地连通预检: {info.get('reason')}")
                    geometry = info
                    if not all(p.mask[Action.DEPLOY] for p in frame.players):
                        raise ResourceBlocked(f"地图 {name} 初始基地车条件异常")
                    limit = min(game.opening_seconds, spec["max_seconds"] * 0.5)
                    initial_tick = frame.tick
                    # Both players follow identical legal guided economic opening, no learned
                    # policy and no scoring; holdout receives viability checks only.
                    steps = 0
                    while not frame.done and frame.seconds < limit and not all(opening_ready(p) for p in frame.players):
                        if cancel_check: cancel_check()
                        before = frame.tick
                        frame = engine.step(opening_action(frame.players[0]), opening_action(frame.players[1]))
                        if frame.tick <= before:
                            raise ResourceBlocked(f"地图 {name} 实际引擎 tick 停滞")
                        steps += 1
                    if frame.done or not all(opening_ready(p) for p in frame.players):
                        raise ResourceBlocked(f"地图 {name} 的双方基础开局未完整通过，请调整地图清单而非自动换图")
                    after = engine.step(int(Action.WAIT), int(Action.WAIT))
                    if after.done or after.tick <= frame.tick:
                        raise ResourceBlocked(f"地图 {name} 基础开局后的真实步进失败")
                    cases.append({"factions": list(factions), "swap_slots": bool(i),
                                  "opening_completed": [True, True], "opening_steps": steps,
                                  "game_seconds": frame.seconds, "initial_tick": initial_tick, "final_tick": after.tick})
                checked.append({"map": name, "split": group, "geometry": geometry, "cases": cases})
                if progress:
                    progress(f"✓ {group} | {name} | 双方开局/陆地连通检查通过")
    finally:
        engine.close()
    return {"passed": True, "backend": "chrono", "engine": engine.hello["engine"],
            "assets_fingerprint": assets["fingerprint"], "checked": checked,
            "tested_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": perf_counter()-start,
            "note": "预检只检查真实地图兼容性，不生成评估成绩，不计入PPO预算。"}
