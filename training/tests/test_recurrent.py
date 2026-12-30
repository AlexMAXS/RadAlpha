"""记忆策略迁移、状态、序列梯度与辅助任务。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from redalpha.cli import parser, train_spec_from_args
from redalpha.trainer import AblationConfig, train

from redalpha.core import GameConfig, SCALES
from redalpha.export import export_onnx
from redalpha.probe import run_probe
from redalpha.env import RedAlphaEnv
from redalpha.migrate import migrate_model
from redalpha.policy import ModelActor, OpponentPool, load_model, meta_path, read_meta, save_model, write_json
from redalpha.recurrent import (
    HybridPolicy, MaskedRecurrentPPO, MemoryConfig, _SpacesEnv, aux_coef_at, aux_labels, aux_loss,
    frame_evidence, group_lrs, param_counts, SequenceRolloutBuffer,
)


def make_policy(transformer=True):
    env = _SpacesEnv()
    cfg = MemoryConfig(hidden=32, window=5, transformer=transformer)
    policy = HybridPolicy(env.observation_space, env.action_space, lambda _: 0.001, memory_config=cfg)
    # 打开残差，确保状态错误能影响策略和价值输出。
    for layer in (policy.mlp_extractor.res_pi, policy.mlp_extractor.res_vf):
        torch.nn.init.normal_(layer.weight, std=0.02)
    return policy


class RecurrentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_migration(self):
        with TemporaryDirectory() as directory:
            old = MaskablePPO("MlpPolicy", _SpacesEnv(), device="cpu", n_steps=8, batch_size=8,
                              policy_kwargs=dict(net_arch=dict(pi=[512, 512], vf=[512, 512])))
            old.num_timesteps = 1234
            src = save_model(old, Path(directory) / "old", "toy")
            dst = Path(directory) / "new.zip"
            report = migrate_model(src, dst, "toy", verify_obs=32)
            self.assertLessEqual(report["max_logits_diff"], 1e-5)
            self.assertLessEqual(report["max_value_diff"], 1e-5)
            self.assertEqual(report["argmax_agreement"], 1)
            self.assertEqual(param_counts(old)["total_training"], 1467935)
            self.assertEqual(report["param_counts"]["old_tower"], 1467935)
            self.assertLessEqual(report["param_counts"]["total_training"], 2_000_000)
            model = load_model(dst, "toy")
            self.assertEqual(model.num_timesteps, 1234)
            self.assertEqual(read_meta(dst)["migrated_from"]["sha256"], read_meta(src)["sha256"])
            self.assertFalse(model.policy.optimizer.state)
            bad = Path(directory) / "bad.zip"
            original = HybridPolicy.logits_values

            def changed(*args):
                logits, value, state = original(*args)
                return logits, value + 0.01, state

            with patch.object(HybridPolicy, "logits_values", changed), self.assertRaisesRegex(ValueError, "等价"):
                migrate_model(src, bad, "toy", transformer=False, verify_obs=2)
            self.assertFalse(bad.exists())
            self.assertFalse(meta_path(bad).exists())

    @torch.no_grad()
    def test_sequence_and_history(self):
        for transformer in (True, False):
            policy = make_policy(transformer)
            net = policy.mlp_extractor
            obs = torch.randn(3, 13, 904)
            starts = torch.zeros(3, 13, dtype=torch.bool)
            starts[0, [2, 8]] = True
            starts[1, 6] = True
            seq = net.sequence(obs, starts, warmup=0)
            state = policy.initial_state(3)
            for i in range(13):
                pi, vf, mem, state = net.step(obs[:, i], state, starts[:, i])
                for head, latent, key in ((policy.action_net, pi, "latent_pi"), (policy.value_net, vf, "latent_vf")):
                    torch.testing.assert_close(head(latent), head(seq[key][:, i]), atol=1e-5, rtol=0)
                torch.testing.assert_close(mem, seq["mem"][:, i], atol=1e-5, rtol=0)
            rebuilt = policy.state_from_history(obs[..., -226:], starts)
            for key in vars(state):
                for other in (rebuilt, seq["final_state"]):
                    torch.testing.assert_close(getattr(state, key), getattr(other, key), atol=1e-5, rtol=0)
            # 左填充长度、前缀内开局、有效段首帧开局和窗口溢出。
            lengths = torch.tensor([5, 0, 6])
            cut = net.sequence(obs[:, 6:], starts[:, 6:], obs[:, :6, -226:], starts[:, :6], 6, lengths)
            torch.testing.assert_close(cut["mem"], seq["mem"][:, 6:], atol=1e-5, rtol=0)
            empty = policy.state_from_history([[], obs[1, :2, -226:]], [[], starts[1, :2]])
            self.assertEqual(empty.hist_len.tolist(), [0, 2])

    @torch.no_grad()
    def test_reset(self):
        net = make_policy().mlp_extractor
        state = net.initial_state(2)
        for _ in range(7):
            state = net.step(torch.randn(2, 904), state)[-1]
        obs = torch.randn(2, 904)
        fresh = net.step(obs, net.initial_state(2))
        continued = net.step(obs, state)
        mixed = net.step(obs, state, [True, False])
        for i, ref in enumerate((fresh, continued)):
            for x, y in zip(mixed[:3], ref[:3]):
                torch.testing.assert_close(x[i], y[i], atol=1e-6, rtol=0)
            for name in vars(state):
                self.assertTrue(torch.equal(getattr(mixed[-1], name)[i], getattr(ref[-1], name)[i]))
        state.reset_mask([True, False])
        self.assertEqual(state.hist_len.tolist(), [0, 5])
        for tensor in vars(state).values():
            self.assertFalse(tensor[0].count_nonzero())

    def test_masks_and_gradients(self):
        for transformer in (True, False):
            policy = make_policy(transformer)
            obs = torch.randn(4, 7, 904)
            masks = torch.rand(4, 7, 30) < 0.3
            masks[..., 0] = True
            starts = torch.zeros(4, 7, dtype=torch.bool)
            starts[1, 0] = True
            starts[2, 3] = True
            dist, _, _ = policy.get_distribution(obs.flatten(0, 1), masks.flatten(0, 1))
            self.assertFalse(dist.distribution.probs[~masks.flatten(0, 1)].count_nonzero())
            actions = dist.sample().reshape(4, 7)
            self.assertTrue(masks.gather(-1, actions[..., None]).all())
            prefix = torch.randn(4, 6, 226, requires_grad=True)
            out = policy.evaluate_actions_sequence(obs, actions, masks, starts, prefix, None, 2,
                                                   torch.tensor([6, 6, 1, 0]))
            self.assertTrue(out["log_prob"].isfinite().all())
            (out["log_prob"].mean() + out["values"].mean()).backward()
            net = policy.mlp_extractor
            modules = [net.encoder, net.lstm, net.res_pi, net.res_vf]
            if transformer:
                modules.extend([net.transformer, net.gate])
                self.assertGreater(prefix.grad[0, -4:].abs().sum(), 0)
                for pad in (prefix.grad[0, :2], prefix.grad[1], prefix.grad[2, :-1], prefix.grad[3]):
                    self.assertFalse(pad.count_nonzero())
            else:
                self.assertIsNone(prefix.grad)
            for module in modules:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))

    def test_region_memory_with_persistent_buildings(self):
        # 四局共享常驻敌矿场，只有前三帧的敌方力量位置不同。
        frames = np.zeros((4, 54, 226), dtype=np.float32)
        grid = frames[:, :, 34:].reshape(4, 54, 16, 12)
        grid[:, :, 0, 5] = 1 / SCALES[34 + 5]
        grid[:, :, 0, 9] = 1 / SCALES[34 + 9]
        for q, (cell, channel) in enumerate(zip((5, 6, 9, 10), (1, 3, 7, 1))):
            grid[q, :3, cell, channel] = (1 if channel == 7 else 1200) / SCALES[34 + channel]
        starts = np.zeros(frames.shape[:2], dtype=bool)
        starts[:, 0] = True
        region, valid, _, _ = aux_labels(frames.reshape(-1, 226), starts.ravel())
        np.testing.assert_array_equal(np.bincount(region[valid]), [47] * 4)
        for q, labels in enumerate(region.reshape(4, 54)):
            self.assertEqual(labels.tolist(), [-1] * 6 + [q] * 47 + [-1])
        # 所有有效查询的完整四帧栈逐元素相同，无法从当前观测区分象限。
        stacks = frames.reshape(-1, 226)[np.flatnonzero(valid)[:, None] + np.arange(-3, 1)]
        np.testing.assert_array_equal(stacks, np.broadcast_to(stacks[0], stacks.shape))

    def test_labels_and_loss(self):
        frames = np.zeros((60, 226), dtype=np.float32)
        frames[0, 34 + 12 * 15 + 3] = 1200 / 6000
        frames[0, 34 + 7] = 1 / 6
        frames[0, 18:21] = [5 / 40, 4 / 30, 2 / 20]
        np.testing.assert_allclose(frame_evidence(frames[0])["region_evidence"], [1, 0, 0, 1200])
        starts = np.zeros(60, dtype=bool)
        region, valid, unit, seen = aux_labels(frames, starts)
        self.assertEqual(np.flatnonzero(valid).tolist(), list(range(5, 51)))
        self.assertEqual(region[5], 3)
        self.assertEqual(unit[5].tolist(), [1, 2, 1])
        self.assertFalse(seen[51].any())
        frames[6, 34 + 1] = frames[6, 34 + 12 * 3 + 1] = 1200 / 12000
        frames[6, 18] = 6 / 40
        starts[13] = True
        labels = aux_labels(frames, starts)
        region, valid, unit, seen = labels
        self.assertEqual(region[6:12].tolist(), [-1, -1, -1, -1, 3, -1])
        self.assertEqual(unit[9].tolist(), [-1, 2, 1])
        self.assertEqual(unit[11].tolist(), [2, 2, 1])
        self.assertFalse(valid[13:].any() or seen[13:].any())
        r = torch.zeros(60, 4, requires_grad=True)
        u = torch.zeros(60, 9, requires_grad=True)
        loss, _ = aux_loss(r, r, u, *labels)
        self.assertAlmostEqual(loss.item(), np.log(12) / 2, places=6)
        empty, _ = aux_loss(r, r, u, *aux_labels(frames * 0, starts))
        empty.backward()
        self.assertEqual(empty.item(), 0)
        self.assertFalse(r.grad.count_nonzero() or u.grad.count_nonzero())

    def test_schedules(self):
        for t, pi, vf in ((49999, 0, 0), (50000, 1e-5, 2.5e-5), (99999, 1e-5, 2.5e-5),
                          (100000, 2.5e-5, 5e-5)):
            rates = group_lrs(t, 50000)
            self.assertEqual((rates["old_pi"], rates["old_vf"]), (pi, vf))
        self.assertEqual(group_lrs(0, 0), dict(old_pi=2.5e-5, old_vf=5e-5, residual=5e-4, memory=3e-4, aux=3e-4))
        for t, res, mem in ((100000, 3e-4, 2e-4), (200000, 1e-4, 1e-4), (300000, 1e-4, 1e-4)):
            rates = group_lrs(t, 0)
            self.assertEqual((rates["residual"], rates["memory"], rates["aux"]), (res, mem, mem))
        for t, expected in ((9, .05), (10, .03), (19, .03), (20, .015), (29, .015), (30, .005)):
            self.assertAlmostEqual(aux_coef_at(t, .05, 30), expected)

    def test_persistence_actor_and_pool(self):
        model = MaskedRecurrentPPO("HybridPolicy", _SpacesEnv(), memory_config=dict(hidden=32, window=7),
                                   n_steps=8, device="cpu")
        torch.nn.init.normal_(model.policy.mlp_extractor.res_pi.weight, std=0.1)
        self.assertEqual({g["name"]: g["lr"] for g in model.policy.optimizer.param_groups}, group_lrs(0))
        obs = np.random.default_rng(42).normal(size=(6, 904)).astype(np.float32)
        with TemporaryDirectory() as directory:
            model.predict(obs[0])
            path = save_model(model, Path(directory) / "snapshot_test", "toy")
            loaded = load_model(path, "toy", rollout_overrides=dict(n_steps=16))
            self.assertEqual(loaded.n_steps, 16)
            model.reset_state()
            for frame in obs:
                a, state = model.predict(frame, deterministic=True)
                b, restored = loaded.predict(frame, deterministic=True)
                self.assertEqual(a, b)
                torch.testing.assert_close(state.h, restored.h)
            actor = ModelActor(loaded)
            actor.search = True
            with self.assertRaisesRegex(ValueError, "thinking/search"):
                actor.act(None, None, obs[0])
            actor.search = False
            env = RedAlphaEnv(GameConfig())
            self.addCleanup(env.close)
            with patch.object(env.pool, "choose", return_value=actor):
                env.reset(seed=5)
                env.step(0)
                self.assertEqual(loaded.policy._state.hist_len.item(), 1)
                env.reset(seed=6)
                self.assertEqual(loaded.policy._state.hist_len.item(), 0)
            pool = OpponentPool("toy", "mixed", directory, True)
            with self.assertWarns(UserWarning):
                self.assertEqual(pool._snapshots(), [])
            meta = read_meta(path)
            self.assertEqual(meta["arch"], "recurrent")
            for key, value in (("arch", "mlp"), ("state_version", 0), ("transformer", 1), ("window", 0)):
                write_json(meta_path(path), dict(meta, **{key: value}))
                with self.assertRaises(ValueError):
                    read_meta(path)
            write_json(meta_path(path), dict(meta, window=8))
            with self.assertRaises(ValueError):
                load_model(path, "toy")

    def test_buffer_gae(self):
        buf = SequenceRolloutBuffer(3, 2, gamma=0.5, gae_lambda=0.5)
        for t in range(3):
            buf.add(np.zeros((2, 904)), [0, 0], [t+1]*2, [t != 1, t == 0],
                    torch.ones(2, 1), torch.zeros(2), np.ones((2, 30)))
        buf.compute_returns_and_advantage(torch.tensor([4., 4.]), [False, True])
        expected = np.array([[0.75, 1.], [1., 2.], [4., 2.]])
        np.testing.assert_allclose(buf.advantages, expected)
        np.testing.assert_allclose(buf.returns, expected + 1)

    def test_buffer_slices(self):
        buf = SequenceRolloutBuffer(11, 2, window=4, warmup=2, bptt=4)
        frames = [np.zeros((n, 226), np.float32) for n in (2, 6)]
        for i, f in enumerate(frames):
            f[:, -1] = 100*i + np.arange(-len(f), 0)
            f[-1, 18] = 0.05
        buf.set_prefix(frames, [np.zeros(len(f), bool) for f in frames])
        self.assertTrue(buf.prefix_starts[0, :4].all())
        for t in range(11):
            obs = np.zeros((2, 904))
            obs[:, -1] = (t, 100+t)
            buf.add(obs, [0]*2, [0]*2, [False]*2, [0]*2, [0]*2, np.ones((2, 30)))
        buf.finalize_aux()
        self.assertEqual(buf.unit_valid.sum(), 14)
        rng = np.random.default_rng(7)
        offsets = set()
        for _ in range(6):
            seen = []
            for b in buf.get(12, rng):
                for row, mask in enumerate(b["valid_mask"]):
                    ids = b["obs"][row, mask, -1].long().tolist()
                    seen.extend(ids)
                    env, t = divmod(ids[0], 100)
                    if t == 0:
                        offsets.add(int(mask.long().argmax()))
                    n = min(5, len(frames[env])+t)
                    self.assertEqual(int(b["prefix_lens"][row]), n)
                    self.assertEqual(b["prefix_frames"][row, -n:, -1].tolist(), list(range(ids[0]-n, ids[0])))
            self.assertEqual(sorted(seen), list(range(11)) + list(range(100, 111)))
        self.assertGreater(len(offsets), 1)

    def test_sequence_ppo(self):
        vec = DummyVecEnv([lambda: RedAlphaEnv(GameConfig(max_minutes=2))]*2)
        self.addCleanup(vec.close)
        model = MaskedRecurrentPPO("HybridPolicy", vec, n_steps=64, batch_size=128, seed=42, device="cpu",
                                   memory_config=MemoryConfig(hidden=32, memory_dim=32))
        weight = model.policy.mlp_extractor.res_pi.weight
        before = weight.detach().clone()
        model.learn(256)
        self.assertFalse(torch.equal(weight, before))
        self.assertEqual(model.num_timesteps, 256)
        self.assertEqual(model._illegal_actions, 0)
        self.assertTrue(model.audit_metrics and np.isfinite(list(model.audit_metrics.values())).all())
        self.assertEqual(model.aux_metrics["region_valid"], model.rollout_buffer.region_valid.sum())
        self.assertEqual(model.aux_metrics["unit_valid"], model.rollout_buffer.unit_valid.sum())
        with TemporaryDirectory() as directory:
            path = save_model(model, Path(directory)/"trained", "toy")
            self.assertEqual(read_meta(path)["arch"], "recurrent")
            loaded = load_model(path, "toy", env=vec)
            self.assertFalse(any(loaded._history))
            self.assertEqual(loaded.audit_metrics, model.audit_metrics)
            obs = vec.reset()
            masks = np.stack(vec.env_method("action_masks"))
            for m in (model, loaded):
                m.reset_state()
            a, state = model.predict(obs, deterministic=True, action_masks=masks)
            b, other = loaded.predict(obs, deterministic=True, action_masks=masks)
            np.testing.assert_array_equal(a, b)
            torch.testing.assert_close(state.h, other.h)
            loaded.learn(128, reset_num_timesteps=False)
            self.assertEqual(loaded.num_timesteps, 384)

    def test_cli_defaults(self):
        def parse(*args):
            return train_spec_from_args(parser().parse_args(["train", "--backend", "toy", *args]))
        self.assertEqual(parse(), AblationConfig())
        cfg = parse("--arch", "recurrent", "--transformer", "off")
        self.assertFalse(cfg.transformer)
        self.assertEqual((cfg.epochs, cfg.batch_size, cfg.ent_coef, cfg.gae_lambda, cfg.target_kl),
                         (3, 1024, 0.008, 0.98, 0.02))
        self.assertEqual(parse("--arch", "recurrent", "--epochs", "4").epochs, 4)

    def test_trainer_recurrent(self):
        with TemporaryDirectory() as directory, patch("redalpha.trainer.imitation") as bc:
            root = Path(directory)
            spec = AblationConfig(arch="recurrent", workers=1, steps=256, eval_every=0, checkpoint_every=64,
                                  n_steps=64, batch_size=128, hidden=32, memory_dim=32, epochs=1)
            report = train(GameConfig(max_minutes=1), spec, root)
            bc.assert_not_called()
            self.assertEqual(report["num_timesteps"], 256)
            self.assertEqual(read_meta(root/"latest.zip")["arch"], "recurrent")
            self.assertFalse(list((root/"league").glob("snapshot*")))

    def test_trainer_init_from(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = MaskablePPO("MlpPolicy", _SpacesEnv(), device="cpu", gamma=0.999, n_steps=8, batch_size=8,
                              policy_kwargs=dict(net_arch=[32, 32]))
            old.num_timesteps = 123
            src = save_model(old, root/"old", "toy")
            spec = AblationConfig(arch="recurrent", init_from=str(src), workers=1, steps=64, eval_every=0,
                                  n_steps=64, batch_size=64, memory_dim=32, window=8, transformer=False, epochs=1)
            def probe(game, config, make_vec, build, cache):
                vec = make_vec()
                try:
                    self.assertEqual(build(vec, "cpu").num_timesteps, 123)
                finally:
                    vec.close()
                return "cpu"

            with patch("redalpha.devices.choose", probe), patch(
                "redalpha.migrate.migrate_model", wraps=migrate_model
            ) as migrate:
                report = train(GameConfig(max_minutes=1), spec, root/"run")
                migrate.assert_called_once()
            self.assertEqual(report["num_timesteps"], 187)
            self.assertEqual(read_meta(root/"run/init_migrated.zip")["num_timesteps"], 123)
            self.assertFalse(read_meta(root/"run/latest.zip")["transformer"])

    def test_recurrent_resume_and_evaluation(self):
        from dataclasses import replace

        with TemporaryDirectory() as directory:
            root = Path(directory)
            game = GameConfig(max_minutes=0.5)
            spec = AblationConfig(arch="recurrent", workers=1, steps=32, n_steps=16, batch_size=32,
                                  eval_every=16, eval_matches=1, eval_opponents=("rule:idle",),
                                  hidden=32, memory_dim=32, epochs=1, bptt=8)
            from redalpha.trainer import TrainingCallback

            evaluate_model = TrainingCallback.evaluate_model
            def check_history(callback):
                history = callback.model._history
                evaluate_model(callback)
                self.assertIs(callback.model._history, history)
                self.assertTrue(history[0])

            with patch.object(TrainingCallback, "evaluate_model", check_history):
                train(game, spec, root)
            latest = str(root/"latest.zip")
            resumed = replace(spec, steps=16, eval_every=0, resume_keys=("learning_rate",))
            result = train(game, resumed, root, resume=latest)
            self.assertEqual(result["num_timesteps"], 48)
            self.assertEqual(result["illegal_actions"], 0)
            self.assertTrue(result["audit_metrics"])
            with self.assertRaisesRegex(ValueError, "互斥"):
                train(game, replace(spec, init_from=latest), root, resume=latest)

    def test_probe_memory(self):
        with self.assertRaises(ValueError):
            run_probe(gap_steps=3)
        report = run_probe(episodes=120)
        self.assertEqual(report["gap_steps"], 20)
        self.assertEqual(report["baseline"], 0.25)
        self.assertEqual(report["test_episodes"], 36)
        for key in ("accuracy", "shuffled_accuracy"):
            self.assertTrue(0 <= report[key] <= 1)

    def _save_small_recurrent(self, directory):
        model = MaskedRecurrentPPO("HybridPolicy", _SpacesEnv(), device="cpu", n_steps=8,
                                   memory_config=dict(hidden=32, memory_dim=32, transformer=False))
        return save_model(model, Path(directory) / "small", "toy")

    def test_probe_checkpoint(self):
        with TemporaryDirectory() as directory:
            report = run_probe(self._save_small_recurrent(directory), episodes=40)
            self.assertFalse(report["transformer"])
            self.assertTrue(0 <= report["aux_head_accuracy"] <= 1)

    def test_export_recurrent(self):
        with TemporaryDirectory() as directory:
            path = self._save_small_recurrent(directory)
            with self.assertRaisesRegex(ValueError, "ONNX.*延后"):
                export_onnx(path, Path(directory) / "small.onnx")

    def test_init_from_gamma_mismatch(self):
        with TemporaryDirectory() as directory:
            old = MaskablePPO("MlpPolicy", _SpacesEnv(), device="cpu", gamma=0.95, n_steps=8, batch_size=8)
            path = save_model(old, Path(directory) / "old", "toy")
            spec = AblationConfig(arch="recurrent", init_from=str(path))
            with self.assertRaisesRegex(ValueError, "gamma"):
                train(GameConfig(gamma=0.999), spec, Path(directory) / "run")

    def test_migrated_freeze_from_migration_point(self):
        # 旧模型步数远超冻结期时，迁移后旧塔仍须冻结 5 万步（相对调度）。
        with TemporaryDirectory() as directory:
            old = MaskablePPO("MlpPolicy", _SpacesEnv(), device="cpu", gamma=0.999, n_steps=8,
                              batch_size=8, policy_kwargs=dict(net_arch=[32, 32]))
            old.num_timesteps = 10_000_000
            src = save_model(old, Path(directory) / "old", "toy")
            dst = Path(directory) / "new.zip"
            migrate_model(src, dst, "toy", verify_obs=8)
            vec = DummyVecEnv([lambda: RedAlphaEnv(GameConfig(max_minutes=1))])
            self.addCleanup(vec.close)
            model = load_model(dst, "toy", env=vec,
                               rollout_overrides=dict(n_steps=64, batch_size=64))
            self.assertEqual(model.schedule_origin, 10_000_000)
            tower = model.policy.mlp_extractor.pi_tower[0].weight
            residual = model.policy.mlp_extractor.res_pi.weight
            tower_before, residual_before = tower.detach().clone(), residual.detach().clone()
            model.learn(64, reset_num_timesteps=False)
            self.assertTrue(torch.equal(tower, tower_before))
            self.assertFalse(torch.equal(residual, residual_before))
            rates = {g["name"]: g["lr"] for g in model.policy.optimizer.param_groups}
            self.assertEqual(rates, group_lrs(64))
