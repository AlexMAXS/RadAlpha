import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from redalpha.core import GameConfig
from redalpha.env import RedAlphaEnv
from redalpha.policy import (
    ModelActor, OpponentPool, get_actor, load_model, save_model, read_meta,
)


class LearningTests(unittest.TestCase):
    def test_real_ppo_parameters_change_save_resume_and_selfplay(self):
        th.set_num_threads(1)
        cfg = GameConfig(max_minutes=0.5)
        vec = DummyVecEnv([lambda: RedAlphaEnv(cfg, "rule:random")])
        vec2 = None
        try:
            model = MaskablePPO("MlpPolicy", vec, n_steps=16, batch_size=16, n_epochs=2,
                                seed=43, policy_kwargs={"net_arch": [32, 32]}, device="cpu", gamma=cfg.gamma)
            before = [p.detach().clone() for p in model.policy.parameters()]
            model.learn(total_timesteps=64)
            after = list(model.policy.parameters())
            self.assertEqual(model.num_timesteps, 64)
            self.assertTrue(any(not th.equal(x, y.detach()) for x, y in zip(before, after)))
            with TemporaryDirectory() as directory:
                d = Path(directory)
                path = save_model(model, d / "snapshot_000000000064_a.zip", "toy")
                self.assertEqual(read_meta(path)["num_timesteps"], 64)
                with self.assertRaises(ValueError):
                    load_model(path, "chrono")
                env = RedAlphaEnv(cfg, "rule:idle")
                try:
                    env.reset(seed=3)
                    actor = get_actor(str(path), "toy")
                    self.assertTrue(env.state.mask[actor.act(env.state, env.np_random,env.policy_obs())])
                finally:
                    env.close()
                pool = OpponentPool("toy", "mixed", str(d), True)
                rng = np.random.default_rng(44)
                self.assertTrue(any(isinstance(pool.choose(rng), ModelActor) for _ in range(15)))
                vec2 = DummyVecEnv([lambda: RedAlphaEnv(cfg)])
                restored = load_model(path, "toy", env=vec2)
                self.assertEqual(restored.num_timesteps, 64)
                restored.learn(total_timesteps=16, reset_num_timesteps=False)
                self.assertEqual(restored.num_timesteps, 80)
                # The user-created temporary checksum test verifies mismatch fails before loading.
                with path.open("ab") as f:
                    f.write(b"checksum change")
                with self.assertRaises(ValueError):
                    load_model(path, "toy")
        finally:
            vec.close()
            if vec2: vec2.close()
