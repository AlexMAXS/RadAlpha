"""训练进程的 CUDA 校验和端到端设备选择。"""

import torch as th
import numpy as np
import time, statistics, json, hashlib, random
from pathlib import Path
from dataclasses import asdict
from .policy import write_json


def probe():
    result = {"torch": str(th.__version__), "cuda": th.version.cuda, "available": False}
    try:
        if not th.cuda.is_available():
            return result
        result.update(name=th.cuda.get_device_name(0), vram=th.cuda.get_device_properties(0).total_memory)
        x = th.ones(1024, 512, device="cuda", requires_grad=True)
        (x.T @ x).mean().backward()
        th.cuda.synchronize()
        result["available"] = bool(th.isfinite(x.grad).all())
    except Exception as exc:
        result["error"] = str(exc)
    return result


def verify(model, device, updated=False):
    if model.device.type != device or any(p.device.type != device for p in model.policy.parameters()):
        raise RuntimeError(f"学习器未运行在 {device}")
    if updated and device == "cuda":
        moments = [v["exp_avg"] for v in model.policy.optimizer.state.values() if "exp_avg" in v]
        if not moments or any(v.device.type != "cuda" for v in moments):
            raise RuntimeError("CUDA 优化器未完成 GPU 更新")


def resolve(device):
    if device == "cpu":
        return device
    info = probe()
    if info["available"]:
        return "cuda"
    if device == "cuda":
        raise RuntimeError(f"CUDA 探针失败 {info}")
    return "cpu"


def choose(game, spec, make_env, make_model, cache):
    if spec.device != "auto":
        return resolve(spec.device)
    info = probe()
    if not info["available"]:
        return "cpu"
    key = hashlib.sha256(json.dumps([info, asdict(game), asdict(spec)], sort_keys=True).encode()).hexdigest()
    path = Path(cache) / f"device_{key}.json"
    if path.is_file():
        return json.loads(path.read_text())["selected"]
    state = random.getstate(), np.random.get_state(), th.get_rng_state(), th.cuda.get_rng_state_all()
    records = {}
    try:
        weights = None
        for device in ("cpu", "cuda"):
            vec = make_env()
            try:
                model = make_model(vec, device)
                if weights is None:
                    weights = {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
                else:
                    model.policy.load_state_dict(weights)
                sync = th.cuda.synchronize if device == "cuda" else lambda: None
                rollout = model.n_steps * spec.workers
                model.learn(rollout)
                verify(model, device, True)
                if device == "cuda":
                    th.cuda.reset_peak_memory_stats()
                times = []
                original = model.train

                def timed():
                    sync()
                    middle = time.perf_counter()
                    original()
                    sync()
                    times.append(
                        dict(
                            sample=middle - start,
                            update=time.perf_counter() - middle,
                            total=time.perf_counter() - start,
                        )
                    )

                model.train = timed
                for _ in range(3):
                    sync()
                    start = time.perf_counter()
                    model.learn(rollout, reset_num_timesteps=False)
                records[device] = dict(
                    rounds=times,
                    fps=statistics.median(rollout / r["total"] for r in times),
                    peak=th.cuda.max_memory_allocated() if device == "cuda" else 0,
                )
                del original, model
            finally:
                vec.close()
        selected = "cuda" if records["cuda"]["fps"] >= 1.05 * records["cpu"]["fps"] else "cpu"
        write_json(path, dict(selected=selected, probe=info, records=records))
        return selected
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        th.set_rng_state(state[2])
        th.cuda.set_rng_state_all(state[3])
