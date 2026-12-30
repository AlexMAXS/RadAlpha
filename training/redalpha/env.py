"""Gymnasium 环境：双方同规则，本方模型只收到本方观测。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from .backend import make_backend
from .core import (
    Action,
    ACTION_LABELS,
    Frame,
    GameConfig,
    N_ACTIONS,
    N_FEATURES,
    State,
    RewardLedger,
    HISTORY,
)
from .policy import OpponentPool
from .rules import opening_action, opening_ready


class RedAlphaEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        config: GameConfig,
        opponent: str = "mixed",
        *,
        league_dir: str = "",
        self_play: bool = False,
        replay_dir: str = "",
        reward_version: str = "v2",
        opponent_pool: str = "v2",
        pool_best_model: str = "",
        pool_latest_model: str = "",
    ):
        super().__init__()
        config.validate()
        self.config = config
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(N_FEATURES,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.render_mode = None
        self.reward_version = reward_version
        self.pool = OpponentPool(
            config.backend, opponent, league_dir, self_play, opponent_pool, pool_best_model, pool_latest_model
        )
        self.replay_dir = Path(replay_dir).expanduser().resolve() if replay_dir else None
        self.backend = None
        self.frame: Frame | None = None
        self.episode_index = 0
        self.invalid_actions = 0
        self.episode_steps = 0
        self.opening_steps = 0
        self.opening_completed = (False, False)
        self.opening_time = 0.0
        self._balanced_cases: list[dict[str, Any]] = []

    @property
    def state(self) -> State:
        if self.frame is None:
            raise RuntimeError("尚未 reset")
        return self.frame.players[0]

    def set_progress(self, steps):
        self.pool.steps = steps

    def policy_obs(self, side=0):
        return np.concatenate(self.history[side])

    def action_masks(self) -> np.ndarray:
        return self.state.masks()

    def _info(self) -> dict[str, Any]:
        assert self.frame is not None
        return {
            "swap_slots": self.spec["swap_slots"],
            "first_damage": self.first_damage,
            "miner_damage": self.miner_damage,
            "refinery_damage": self.refinery_damage,
            "caps": dict(self.ledger.caps),
            "backend": self.config.backend,
            "map": self.frame.map_name,
            "outcome": self.frame.outcome,
            "reason": self.frame.reason,
            "game_seconds": self.frame.seconds,
            "tick": self.frame.tick,
            "opponent": self.opponent.name,
            "pool_category": self.pool.category or self.opponent.name,
            "seed": self.spec["seed"],
            "learner_faction": self.spec["factions"][0],
            "rival_faction": self.spec["factions"][1],
            "episode_steps": self.episode_steps,
            "invalid_actions": self.invalid_actions,
            "opening": self.config.opening,
            "opening_steps": self.opening_steps,
            "opening_seconds": self.opening_time,
            "opening_completed": list(self.opening_completed),
            "cash": round(self.state["cash"], 2),
            "army": int(self.state["army"]),
            "base": int(self.state["base"]),
            "miners": int(self.state["miners"]),
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.spec = self.config.reset_spec(self.np_random, seed=seed)
        if self.config.balanced_cycle:
            if seed is not None:
                self._balanced_cases.clear()
            if not self._balanced_cases:
                cases = self.config.balanced_cases()
                self._balanced_cases = [cases[int(i)] for i in self.np_random.permutation(len(cases))]
            self.spec.update(self._balanced_cases.pop())
        if options and "spec" in options:
            self.spec.update(options["spec"])
        self.rival_rng = np.random.default_rng(int(self.np_random.integers(0, 2**63 - 1)))
        self.spec["search"] = getattr(self, "search", False)
        self.opponent = self.pool.choose(self.rival_rng)
        reset = getattr(self.opponent, "reset", None)
        if callable(reset):
            reset()
        self.spec["rival_engine"] = "supalosa" if self.opponent.name == "supalosa" else "alpha"
        if self.backend is None:
            self.backend = make_backend(self.config)
        self.frame = self.backend.reset(self.spec)
        self.episode_index += 1
        self.invalid_actions = self.episode_steps = 0
        self.opening_steps = 0
        self.opening_time = 0.0
        self.opening_completed = (False, False)
        if self.config.opening == "guided":
            autonomous = self.spec["rival_engine"] == "supalosa"
            limit = min(self.config.opening_seconds, self.spec["max_seconds"] * 0.5)
            while not self.frame.done and self.frame.seconds < limit:
                sides = self.frame.players
                self.opening_completed = (opening_ready(sides[0]), opening_ready(sides[1]))
                if self.opening_completed[0] and (autonomous or self.opening_completed[1]):
                    break
                rival = int(Action.WAIT) if autonomous else opening_action(sides[1])
                self.frame = self.backend.step(opening_action(sides[0]), rival)
                self.opening_steps += 1
            if self.frame.done:
                raise RuntimeError("基础开局阶段意外结束；请核对地图、起始单位及对局时限")
            self.opening_completed = tuple(opening_ready(s) for s in self.frame.players)
            self.opening_time = self.frame.seconds
            self.frame = self.backend.rebase()
        from collections import deque

        self.history = [deque([s.encode()] * HISTORY, maxlen=HISTORY) for s in self.frame.players]
        self.actions = {}
        self.ledger = RewardLedger(self.reward_version, self.spec["max_seconds"], self.frame.seconds)
        self.first_damage = None
        self.miner_damage = self.refinery_damage = 0.0
        return self.policy_obs(), self._info()

    def step(self, action: int):
        if self.frame is None or self.frame.done or self.backend is None:
            raise RuntimeError("对局已结束或未初始化")
        requested = int(np.asarray(action).item())
        previous = self.state
        valid = 0 <= requested < N_ACTIONS and previous.mask[requested]
        actual = requested if valid else int(Action.WAIT)
        rival_state = self.frame.players[1]
        rival = self.opponent.act(rival_state, self.rival_rng, self.policy_obs(1))
        if not 0 <= rival < N_ACTIONS or not rival_state.mask[rival]:
            rival = int(Action.WAIT)
        start = self.frame.seconds
        self.frame = self.backend.step(actual, rival)
        rejected = not valid or not self.frame.executed[0]
        self.invalid_actions += int(rejected)
        self.episode_steps += 1
        for history, state in zip(self.history, self.frame.players):
            history.append(state.encode())
        e = self.frame.exchange[0]
        if self.first_damage is None and (e.dealt or e.taken):
            self.first_damage = self.frame.seconds
        self.miner_damage += e.miner_dealt
        self.refinery_damage += e.refinery_dealt
        reward = self.ledger.step(
            e, self.frame.seconds - start, self.frame.outcome, self.frame.reason, self.config.shaping
        )
        stats = self.actions.setdefault(
            str(requested), dict(requests=0, masked=0, stale=0, submitted=0, members=0)
        )
        stats["requests"] += 1
        stats["masked"] += int(not valid)
        stats["stale"] += int(valid and rejected)
        stats["submitted"] += int(not rejected)
        stats["members"] += sum(self.frame.squads)
        info = self._info()
        info["squads"] = self.frame.squads
        if self.frame.done:
            info["action_stats"] = self.actions
        info.update(
            {
                "rejection": "mask" if not valid else "stale" if rejected else "",
                "requested_action": requested,
                "action": actual,
                "action_label": ACTION_LABELS[actual],
                "action_executed": bool(valid and self.frame.executed[0]),
            }
        )
        if self.frame.done and self.replay_dir:
            target = self.replay_dir / f"match_{self.episode_index:05d}_{self.spec['seed']}"
            info["replay"] = self.backend.save_replay(target)
        return self.policy_obs(), reward, self.frame.terminal, self.frame.truncated, info

    def close(self):
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        self.frame = None
