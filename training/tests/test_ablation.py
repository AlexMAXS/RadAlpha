from pathlib import Path

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from redalpha.cli import parser, train_spec_from_args
from redalpha.core import Exchange, GameConfig, RewardLedger
from redalpha.env import RedAlphaEnv
from redalpha.policy import OpponentPool, POOL_V21, save_model
from redalpha.trainer import EnvFactory, resume_model


def parse(flags=""):
    return train_spec_from_args(parser().parse_args(["train", "--backend", "toy", *flags.split()]))


@pytest.mark.parametrize(
    "version,win,timeout,draw,cost",
    [
        ("v2", 1, -0.45, -0.25, 0.00005),
        ("v21", 1.2, -0.70, -0.35, 0.00008),
    ],
)
def test_rewards(version, win, timeout, draw, cost):
    ledger = RewardLedger(version)
    assert ledger.step(Exchange(), 100) == pytest.approx(-100 * cost)
    assert ledger.step(Exchange(), 1100, "win") == pytest.approx(win - 1100 * cost)
    for outcome, reason, value in [("draw", "time_limit", timeout), ("draw", "", draw), ("loss", "", -1)]:
        assert RewardLedger(version).step(Exchange(), 0, outcome, reason) == value


def test_speed_and_damage():
    assert RewardLedger("v21").step(Exchange(), 0, "win") == pytest.approx(1.30)
    ledger = RewardLedger("v21", 600, elapsed=60)
    ledger.step(Exchange(), 120)
    assert ledger.step(Exchange(), 120, "win") == pytest.approx(1.25 - 120 * 0.00008)
    assert RewardLedger().step(Exchange(1000, 1000), 0) == pytest.approx(0.002)
    assert RewardLedger().step(Exchange(30000, 30000), 0) == pytest.approx(0.03)
    assert RewardLedger().step(Exchange(), 2000) == pytest.approx(-0.06)
    for side, sign in [("dealt", 1), ("taken", -1)]:
        ledger = RewardLedger("v21")
        assert ledger.step(Exchange(**{side: 1000}), 0) == pytest.approx(sign * 0.01)
        assert ledger.step(Exchange(**{side: 30000}), 0) == pytest.approx(sign * 0.14)


def test_worker():
    spec = parse("--reward-version v21")
    env = EnvFactory(GameConfig(), "rule:idle", "", False, 1, spec)()
    try:
        env.reset(seed=1)
        assert env.unwrapped.ledger.cfg.win == 1.2
        assert env.observation_space.shape == (904,)
        assert env.action_space.n == 30
    finally:
        env.close()


def test_fixed_pool(monkeypatch):
    assert POOL_V21 == dict(
        supalosa=0.25, rule=0.15, switching=0.15, best=0.15, latest=0.10, early=0.10, recent=0.10
    )
    pool = OpponentPool("chrono", "curriculum", "local", True, "v21", "best.zip", "latest.zip")
    monkeypatch.setattr(
        pool, "_snapshots", lambda directory=None: list(map(Path, "123456")) if directory else [Path("7")]
    )
    monkeypatch.setattr(pool, "_cached", lambda p: Path(p).stem)
    monkeypatch.setattr("redalpha.policy.read_meta", lambda p, backend: {"num_timesteps": int(p.name)})
    rng = np.random.default_rng(123)
    seen = set()
    for _ in range(500):
        actor = pool.choose(rng)
        seen.add(pool.category)
        if pool.category == "early":
            assert actor in ("1", "2")
        elif pool.category == "recent":
            assert actor == "7"
        elif pool.category in ("best", "latest"):
            assert actor == pool.category
    assert seen == set(POOL_V21)


def test_resume(tmp_path):
    vec = DummyVecEnv([lambda: RedAlphaEnv(GameConfig())])
    try:
        model = MaskablePPO(
            "MlpPolicy",
            vec,
            n_steps=16,
            batch_size=16,
            learning_rate=0.0009,
            ent_coef=0.01,
            gae_lambda=0.88,
            target_kl=0.05,
            device="cpu",
        )
        model.num_timesteps = 123
        path = save_model(model, tmp_path / "latest.zip", "toy")
        old = resume_model(path, "toy", vec, "cpu", parse())
        assert (old.learning_rate, old.ent_coef, old.target_kl, old.gae_lambda) == (0.0009, 0.01, 0.05, 0.88)
        spec = parse(
            "--learning-rate 0.0001 --ent-coef 0.008 --target-kl 0.02 --gae-lambda 0.98 "
            "--n-steps 32 --batch-size 32 --epochs 4 --seed 42"
        )
        new = resume_model(path, "toy", vec, "cpu", spec)
        assert new.num_timesteps == 123
        assert new.learning_rate == new.lr_schedule(0.5) == 0.0001
        assert all(group["lr"] == 0.0001 for group in new.policy.optimizer.param_groups)
        assert new.gae_lambda == new.rollout_buffer.gae_lambda == 0.98
        assert (new.ent_coef, new.target_kl, new.n_epochs, new.seed) == (0.008, 0.02, 4, 42)
        assert new.rollout_buffer.buffer_size == new.batch_size == 32
    finally:
        vec.close()


@pytest.mark.parametrize("reward", ["v2", "v21"])
@pytest.mark.parametrize("pool", ["v2", "v21"])
def test_ablation_cli(reward, pool):
    flags = (
        "train --backend chrono --resume runs/v2/latest.zip --steps 1000000 --workers 16 "
        "--device auto --n-steps 512 --batch-size 1024 --hidden 512 --epochs 4 --gamma 0.999 "
        "--eval-matches 24 --eval-opponents rule:balanced,rule:rush,supalosa --seed 42 "
        "--bc-episodes 0 --learning-rate 0.0001 --ent-coef 0.008 --target-kl 0.02 --gae-lambda 0.98 "
        f"--reward-version {reward} --opponent-pool {pool}"
    )
    if pool == "v21":
        flags += " --pool-best-model runs/v2/best.zip --pool-latest-model runs/v2/latest.zip"
    spec = train_spec_from_args(parser().parse_args(flags.split()))
    spec.validate()
    assert (spec.reward_version, spec.opponent_pool) == (reward, pool)
    assert spec.eval_opponents == ("rule:balanced", "rule:rush", "supalosa")
    assert spec.bc_episodes == 0
    assert {"learning_rate", "ent_coef", "target_kl", "gae_lambda"} <= set(spec.resume_keys)
