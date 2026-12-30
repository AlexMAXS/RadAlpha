"""100万步进化课程与冠军晋级门槛；纯配置逻辑，不启动游戏。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any


WEIGHT_NAMES = ("weak", "rule", "recent", "history", "champion")


@dataclass(frozen=True)
class Stage:
    code: str
    label: str
    minimum_progress: float
    minimum_score: float
    weights: tuple[float, float, float, float, float]

    def mapping(self) -> dict[str, float]:
        return dict(zip(WEIGHT_NAMES, self.weights))


STAGES = (
    Stage("S1", "适应新地图", 0.00, 0.00, (0.30, 0.40, 0.15, 0.10, 0.05)),
    Stage("S2", "对手多样化", 0.10, 0.40, (0.15, 0.35, 0.20, 0.15, 0.15)),
    Stage("S3", "历史模型联赛", 0.35, 0.47, (0.05, 0.30, 0.20, 0.20, 0.25)),
    Stage("S4", "冠军强化", 0.70, 0.53, (0.00, 0.20, 0.25, 0.25, 0.30)),
)


def choose_stage(new_steps: int, goal: int, champion_score: float | None) -> Stage:
    if goal <= 0 or not 0 <= new_steps <= goal:
        raise ValueError("正式训练步数超出计划")
    progress = new_steps / goal
    selected = STAGES[0]
    for stage in STAGES[1:]:
        if (progress >= stage.minimum_progress and champion_score is not None
                and champion_score >= stage.minimum_score):
            selected = stage
        else:
            break
    return selected


def curriculum(stage: Stage, champion: str, committed: int, target: int, score: float | None) -> dict:
    data = {
        "version": 2, "stage": stage.code, "label": stage.label,
        "weights": stage.mapping(), "champion": champion,
        "committed_new_steps": committed, "target_new_steps": target, "champion_validation_score": score,
    }
    validate_curriculum(data)
    return data


def validate_curriculum(data: dict) -> None:
    if data.get("version") != 2 or data.get("stage") not in {s.code for s in STAGES}:
        raise ValueError("课程文件版本/阶段无效")
    weights = data.get("weights", {})
    if set(weights) != set(WEIGHT_NAMES):
        raise ValueError("联赛类别配置错误")
    values = [float(weights[k]) for k in WEIGHT_NAMES]
    if any(not math.isfinite(x) or x < 0 for x in values) or abs(sum(values) - 1) > 1e-9:
        raise ValueError("联赛概率必须非负且总和为1")
    path = data.get("champion", "")
    if not isinstance(path, str) or Path(path).name != path or not path.startswith("champion_") or not path.endswith(".zip"):
        raise ValueError("冠军必须是联赛目录内的冻结模型")


def promotion_screen(candidate: dict[str, Any], incumbent: dict[str, Any], *,
                     margin: float, map_tolerance: float, max_invalid: float) -> tuple[bool, list[str]]:
    """实际评估分数选择，不使用训练期混合对手胜率。"""
    reasons = []
    if set(candidate["by_map"]) != set(incumbent["by_map"]):
        raise ValueError("候选/冠军验证地图不一致")
    c, old = candidate["overall"], incumbent["overall"]
    if float(c["score"]) - float(old["score"]) < margin - 1e-12:
        reasons.append(f"独立得分提升不足 {margin:.1%}")
    if margin == 0 and c["score"] <= old["score"]:
        reasons.append("独立得分未提高")
    if float(c["invalid_rate"]) > max_invalid:
        reasons.append("指令拒绝率超过阈值")
    for name in candidate["by_map"]:
        if candidate["by_map"][name]["score"] + map_tolerance < incumbent["by_map"][name]["score"] - 1e-12:
            reasons.append(f"地图 {name} 的得分下降超出容许值")
    return not reasons, reasons


def head_to_head_pass(report: dict, threshold: float) -> bool:
    return float(report["overall"]["score"]) >= threshold
