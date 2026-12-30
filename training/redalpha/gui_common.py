"""Local GUI configuration and bounded, trusted artifact references (stdlib only)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tomllib
from uuid import uuid4


PROJECT = Path(__file__).resolve().parents[1]
VERSION = "2.0.0"
RULES = ("rule:balanced", "rule:rush", "rule:economy", "rule:defense", "rule:tech", "rule:random", "rule:idle")
RULE_LABELS = dict(zip(RULES, ("均衡型", "快速推进型", "经济发展型", "基地防守型", "科技发展型", "随机测试", "静止测试")))
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
JOB_ID = re.compile(r"^[0-9a-f]{24}$")
LIVE_STATES = {"queued", "running", "pausing"}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default=None, *, limit=64*1024*1024):
    try:
        if not path.is_file() or path.stat().st_size > limit:
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_name(name: str) -> str:
    if not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or ".." in name:
        raise ValueError("运行名称仅允许 1～80 个英文、数字、点、下划线或短横线")
    # Reserved Windows device names and trailing periods are invalid.
    if name.endswith(".") or name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1,10)], *[f"LPT{i}" for i in range(1,10)]}:
        raise ValueError("该名称不适合作为跨平台运行目录")
    return name


@dataclass(frozen=True)
class Paths:
    project: Path = PROJECT
    data: Path = PROJECT / "gui_data"

    def __post_init__(self):
        object.__setattr__(self, "project", self.project.resolve())
        object.__setattr__(self, "data", self.data.resolve())

    @property
    def jobs(self): return self.data / "jobs"

    @property
    def runs(self): return self.data / "runs"

    @property
    def exports(self): return self.data / "exports"

    @property
    def settings(self): return self.data / "settings.json"

    def job(self, key):
        if not isinstance(key, str) or not JOB_ID.fullmatch(key):
            raise ValueError("任务编号无效")
        path = (self.jobs/key).resolve()
        if not path.is_relative_to(self.jobs.resolve()):
            raise ValueError("任务路径越界")
        return path

    def ref(self, path: Path) -> str:
        path = path.resolve()
        if path.is_relative_to(self.data): return "d:" + path.relative_to(self.data).as_posix()
        if path.is_relative_to(self.project): return "p:" + path.relative_to(self.project).as_posix()
        raise ValueError("文件不在本程序的工作区内")

    def resolve(self, ref: str) -> Path:
        if not isinstance(ref, str) or len(ref) > 800 or ref[:2] not in ("p:", "d:"):
            raise ValueError("文件引用无效")
        name = ref[2:]
        pp = PurePosixPath(name)
        if not name or pp.is_absolute() or "\\" in name or ":" in name or any(p in (".", "..") for p in name.split("/")):
            raise ValueError("不允许越界文件路径")
        root = self.data if ref.startswith("d:") else self.project
        path = (root / pp).resolve()
        if not path.is_relative_to(root): raise ValueError("不允许越界文件路径")
        return path

    def run(self, ref: str) -> Path:
        path = self.resolve(ref)
        if path.parent not in (self.runs.resolve(), (self.project/"runs").resolve()):
            raise ValueError("运行目录必须位于程序的 runs 目录")
        safe_name(path.name)
        return path

    def new_run(self, name: str, prefix: str):
        name = safe_name(name or (prefix+"_"+datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:5]))
        path = (self.runs/name).resolve()
        if path.parent != self.runs.resolve(): raise ValueError("运行目录越界")
        if path.exists(): raise ValueError("运行名称已存在，请续训选定的运行或使用新名称")
        return path

    def interpreter(self):
        venv = self.project / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        return str(venv) if venv.is_file() else sys.executable


def defaults(project: Path = PROJECT) -> dict:
    standard = tomllib.loads((project/"config.example.toml").read_text(encoding="utf-8"))
    formal = tomllib.loads((project/"config.evolution_1m.toml").read_text(encoding="utf-8"))
    game = standard["game"]
    game.update(balanced_cycle=False, backend="toy")
    training = standard["training"]

    plan = formal["evolution"]
    plan["seed_model"] = "p:" + plan.pop("seed_checkpoint")
    for g in (game, formal["game"]):
        g.pop("mix_dir", None)
        g.pop("node", None)
    return {"resource": {"mix_dir": "", "confirmed": False}, "formal_game": formal["game"],
            "evolution": plan, "game": game, "training": training,
            "evaluation": {"actor": "rule:balanced", "opponents": ["rule:balanced","rule:rush", "rule:defense"],
                           "players": list(RULES[:5]), "matches": 24, "seed": 34001, "replay": True,"strategy":False,"search":False}}


def normalize_settings(data, project: Path = PROJECT):
    """Accept only typed, bounded fields; real dataclass validation runs in the worker."""
    base = defaults(project)
    if not isinstance(data, dict) or set(data) != set(base):
        raise ValueError("配置文件结构不匹配 V2")
    out = {}
    for section, expected in base.items():
        got = data[section]
        if not isinstance(got, dict) or set(got) != set(expected):
            raise ValueError(f"配置字段不匹配：{section}")
        clean = {}
        for k, v in got.items():
            example = expected[k]
            if isinstance(example, bool): ok = isinstance(v, bool)
            elif isinstance(example, int): ok = type(v) is int and -1 <= v <= 2**31-1
            elif isinstance(example, float): ok = type(v) in (int,float) and math.isfinite(v) and abs(v) <= 1e9
            elif isinstance(example, str): ok = isinstance(v,str) and len(v)<=4096 and "\x00" not in v
            elif isinstance(example, list): ok = isinstance(v,list) and len(v)<=128 and all(isinstance(x,str) and 0<len(x)<=800 and "\x00" not in x for x in v)
            else: ok = False
            if not ok: raise ValueError(f"配置参数类型或范围无效: {section}.{k}")
            clean[k] = v
        out[section] = clean
    for section in ("game", "formal_game"):
        g = out[section]
        if g["backend"] not in ("toy","chrono") or g["opening"] not in ("guided","learn"):
            raise ValueError("游戏后端或开局模式无效")
        if g["faction"] not in ("random","allied","soviet") or g["opponent_faction"] not in ("random","allied","soviet"):
            raise ValueError("国家选择无效")
    if out["formal_game"]["backend"] != "chrono": raise ValueError("正式计划不允许教学后端")
    if out["evolution"]["device"] not in ("cpu","cuda","auto") or out["training"]["device"] not in ("cpu","cuda","auto"):
        raise ValueError("计算设备无效")
    return out


def settings_or_default(paths: Paths):
    raw = read_json(paths.settings)
    try: return normalize_settings(raw, paths.project) if raw is not None else defaults(paths.project)
    except ValueError: return defaults(paths.project)


def run_paths(paths: Paths):
    result = []
    for base in (paths.runs, paths.project/"runs"):
        if base.is_dir():
            for p in base.iterdir():
                if not p.is_dir() or p.is_symlink() or not SAFE_NAME.fullmatch(p.name): continue
                if (p/"evolution_state.json").is_file() or (p/"run.json").is_file(): result.append(p)
    return sorted(set(result), key=lambda p:p.stat().st_mtime, reverse=True)


def model_catalog(paths: Paths):
    candidates = [paths.project/"examples/chrono_seed/seed_best.zip", paths.project/"examples/chrono_seed/seed_latest.zip"]
    for p in run_paths(paths):
        candidates.extend(p/name for name in ("latest.zip","best.zip","recovery.zip"))
        candidates.extend((p/"league").glob("*.zip"))
        candidates.extend((p/"checkpoints").glob("*.zip"))
    candidates.extend((paths.data/"models").glob("*.zip"))
    result = []
    for p in dict.fromkeys(candidates):
        if not p.is_file() or p.is_symlink(): continue
        meta = read_json(p.with_suffix(".meta.json"), {}, limit=1024*1024)
        if not isinstance(meta,dict) or meta.get("algorithm")!="MaskablePPO" or meta.get("backend") not in ("toy","chrono") or type(meta.get("num_timesteps")) is not int: continue
        try: ref=paths.ref(p)
        except ValueError: continue
        result.append({"ref":ref,"name":p.name,"backend":meta["backend"],"steps":meta["num_timesteps"],
                       "formal_steps":meta.get("formal_new_steps"),"score":meta.get("score"),"schema":meta.get("schema"),
                       "gamma":meta.get("gamma"),"opening":meta.get("game_config",{}).get("opening"),
                       "sha256":meta.get("sha256"),"created":meta.get("created_utc"),"bytes":p.stat().st_size,
                       "source":"V1 旧模型（仅归档）" if p.parent.name=="chrono_seed" else "正式检查点" if "checkpoints" in p.parts else
                         "联赛权重" if "league" in p.parts else "已导入" if p.parent.name=="models" else "故障恢复参考" if p.name=="recovery.zip" else "训练权重"})
    return sorted(result, key=lambda x:(x["steps"],x["created"] or ""), reverse=True)


def model_file(paths: Paths, ref: str, backend: str | None=None) -> Path:
    item=next((m for m in model_catalog(paths) if m["ref"]==ref),None)
    if item is None: raise ValueError("请选择模型库中的完整可信模型")
    if backend and backend!=item["backend"]: raise ValueError("模型与当前游戏后端不匹配；教学模型不能用于正式引擎")
    return paths.resolve(ref)


def actor_spec(paths: Paths, value: str, backend: str, *, curriculum=False):
    if value == "supalosa":
        from .policy import rival_engine
        return rival_engine(value, backend)
    if value in RULES or (curriculum and value in ("mixed","curriculum","curriculum-supalosa")): return value
    return str(model_file(paths,value,backend))


@contextmanager
def file_lock(path: Path, *, blocking=False):
    """OS-released process lock; no deletion or PID guessing on crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+b")
    try:
        f.seek(0,2)
        if f.tell()==0: f.write(b"0"); f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try: yield
        finally:
            f.seek(0)
            if os.name=="nt": msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(f.fileno(),fcntl.LOCK_UN)
    finally: f.close()


def lock_held(path: Path):
    try:
        with file_lock(path): return False
    except OSError: return True


def resource_hint(resource: dict):
    """Fast structural check only. No engine and no scanning of developer fixtures."""
    raw = resource.get("mix_dir", "")
    if not raw: return {"state":"missing", "message":"尚未设置合法原版游戏资源目录", "files":[]}
    try:
        root=Path(raw).expanduser().resolve()
        if any(x.lower() in {"_ra2_test_reference","headless-mix","test-fixture","fixtures"} for x in root.parts):
            return {"state":"blocked","message":"正式游戏操作不允许使用开发测试素材","files":[]}
        if not root.is_dir(): return {"state":"missing","message":"目录不存在","files":[]}
        actual={p.name.lower():p for p in root.iterdir() if p.is_file()}
        rows=[]
        for name,minimum in (("ra2.mix",1048576),("language.mix",131072),("multi.mix",131072)):
            size=actual[name].stat().st_size if name in actual else 0
            rows.append({"name":name,"bytes":size,"ok":size>=minimum})
        ok=all(r["ok"] for r in rows) and resource.get("confirmed") is True
        return {"state":"candidate" if ok else "blocked","files":rows,
                "message":"基础文件齐全，仍需真实引擎与地图预检" if ok else "资源不完整或尚未确认合法使用"}
    except OSError as e:
        return {"state":"blocked","message":str(e),"files":[]}
