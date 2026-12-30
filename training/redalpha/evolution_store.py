"""Immutable checkpoints and atomic committed progress for long offline training runs."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4
from typing import Any

from .policy import meta_path, read_meta, save_model, sha256_file, write_json


RUN_SCHEMA = "redalpha-evolution-2.0"


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def relative_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError("训练状态缺少路径")
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("训练状态路径越出本运行目录")
    return p


@contextmanager
def exclusive_run(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".evolution.lock"
    token = uuid4().hex
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("训练目录已锁定：请确认旧进程是否仍运行，勿同时启动第二个训练器") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "token": token, "started_utc": utc()}, f)
        yield
    finally:
        # Remove only the lock owned by this process, never another session's lock.
        try:
            if json.loads(lock.read_text(encoding="utf-8")).get("token") == token:
                lock.unlink()
        except (OSError, ValueError):
            pass


def load_state(root: Path) -> dict:
    file = root / "evolution_state.json"
    if not file.is_file():
        raise ValueError("没有已提交的正式训练状态")
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("schema") != RUN_SCHEMA:
        raise ValueError("正式训练状态版本不匹配")
    return data


def save_state(root: Path, state: dict) -> None:
    state["updated_utc"] = utc()
    write_json(root / "evolution_state.json", state)


def validated_checkpoint(root: Path, state: dict, signature: str, rollout: int, target: int) -> Path:
    if state.get("signature") != signature or state.get("target_new_steps") != target:
        raise ValueError("资源、地图、模型种子或训练配置已改变；不能混用旧运行")
    n = state.get("committed_new_steps")
    if type(n) is not int or not 0 <= n <= target or n % rollout:
        raise ValueError("已提交的正式步数不是完整 rollout")
    p = relative_file(root, state["checkpoint"])
    m = read_meta(p, "chrono")
    actual = sha256_file(p)
    if actual != m.get("sha256") or actual != state.get("checkpoint_sha256"):
        raise ValueError("已提交模型的SHA-256校验失败")
    if (int(m["num_timesteps"]) != int(state["seed_base_steps"]) + n
            or m.get("formal_new_steps") != n or m.get("formal_signature") != signature):
        raise ValueError("已提交模型的计数/正式计划与运行状态不符")
    return p


def commit_checkpoint(root: Path, state: dict, model: Any, new_steps: int, *,
                      rollout: int, extra: dict) -> Path:
    """Only a fully optimized rollout is passed here. Pointer changes after ZIP+metadata verify."""
    if not 0 <= new_steps <= state["target_new_steps"] or new_steps % rollout:
        raise ValueError("不能提交不完整的 PPO rollout")
    if int(model.num_timesteps) != int(state["seed_base_steps"]) + new_steps:
        raise ValueError("模型内部采样计数与正式新增步数不一致")
    previous = state.get("committed_new_steps", -1)
    if new_steps < previous:
        raise ValueError("正式进度不能回退")
    if new_steps == previous and state.get("checkpoint"):
        return validated_checkpoint(root, state, state["signature"], rollout, state["target_new_steps"])
    name = f"checkpoint_{new_steps:012d}_{uuid4().hex[:8]}.zip"
    target = root / "checkpoints" / name
    p = save_model(model, target, "chrono", formal_new_steps=new_steps,
                   formal_signature=state["signature"], formal_target=state["target_new_steps"], **extra)
    m = read_meta(p, "chrono")
    actual = sha256_file(p)
    if actual != m.get("sha256"):
        raise ValueError("检查点保存后校验失败")
    state["committed_new_steps"] = new_steps
    state["checkpoint"] = str(p.relative_to(root))
    state["checkpoint_sha256"] = actual
    state.setdefault("checkpoint_history", []).append({
        "new_steps": new_steps, "path": state["checkpoint"], "sha256": actual,
    })
    save_state(root, state)
    return p


def freeze_copy(source: Path, destination: Path) -> Path:
    """Publish a unique complete model; never overwrite a previously frozen opponent."""
    m = read_meta(source, "chrono")
    expected = m.get("sha256")
    if sha256_file(source) != expected:
        raise ValueError("冻结源权重校验失败")
    if destination.exists():
        if sha256_file(destination) != expected:
            raise ValueError(f"不可覆盖已冻结权重: {destination.name}")
        if not meta_path(destination).exists():
            write_json(meta_path(destination), m)
        existing = read_meta(destination, "chrono")
        if existing.get("sha256") == expected:
            return destination
        raise ValueError(f"冻结模型元数据冲突: {destination.name}")
    if meta_path(destination).exists():
        pending = json.loads(meta_path(destination).read_text(encoding="utf-8"))
        if pending.get("sha256") != expected:
            raise ValueError(f"不可覆盖未完整发布的其它冻结权重: {destination.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.parent / f".{destination.name}.{uuid4().hex}.tmp"
    shutil.copyfile(source, tmp)
    if sha256_file(tmp) != expected:
        raise ValueError("冻结复制校验失败")
    write_json(meta_path(destination), m)
    tmp.replace(destination)
    return destination
