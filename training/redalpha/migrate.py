"""将旧双塔迁移到零残差记忆策略。"""

import numpy as np
import torch
from torch import nn

from .policy import load_model, read_meta, save_model
from .recurrent import MaskedRecurrentPPO, MemoryConfig, _SpacesEnv, param_counts


@torch.no_grad()
def _verify(old, new, count, seed):
    rng = np.random.default_rng(seed)
    logits_diff = value_diff = matches = 0
    for offset in range(0, count, 256):
        batch = min(count - offset, 256)

        def observations():
            return torch.from_numpy(rng.normal(0, 0.5, (batch, 904)).clip(-1, 1).astype(np.float32))

        state = new.initial_state(batch)
        for _ in range(20):
            state = new.mlp_extractor.step(observations(), state)[-1]
        obs = observations()
        pi, vf = old.mlp_extractor(old.extract_features(obs))
        logits, value = old.action_net(pi), old.value_net(vf)
        actual, estimate, _ = new.logits_values(obs, state)
        dl = (actual - logits).abs().max().item()
        dv = (estimate - value).abs().max().item()
        if not (dl <= 1e-5 and dv <= 1e-5):
            raise ValueError(f"迁移等价验证失败，logits 差 {dl}，价值差 {dv}")
        logits_diff, value_diff = max(logits_diff, dl), max(value_diff, dv)
        matches += (actual.argmax(1) == logits.argmax(1)).sum().item()
    if matches != count:
        raise ValueError("迁移等价验证失败，动作不一致")
    return dict(max_logits_diff=logits_diff, max_value_diff=value_diff, argmax_agreement=matches / count)


def migrate_model(src, dst, backend, transformer=True, memory_dim=128, window=64, verify_obs=4096, seed=0):
    if verify_obs < 1:
        raise ValueError("至少需要一个验证样本")
    meta = read_meta(src, backend)
    if meta["algorithm"] != "MaskablePPO":
        raise ValueError("仅支持从旧 MLP 迁移")
    old = load_model(src, backend)
    towers = old.policy.mlp_extractor
    pi, vf = towers.policy_net, towers.value_net
    if any(len(t) != 4 or not isinstance(t[0], nn.Linear) or not isinstance(t[2], nn.Linear)
           or not isinstance(t[1], nn.Tanh) or not isinstance(t[3], nn.Tanh) for t in (pi, vf)):
        raise ValueError("旧模型须为两层 Tanh 双塔")
    hidden = pi[0].out_features
    if any(t[i].out_features != hidden for t in (pi, vf) for i in (0, 2)):
        raise ValueError("双塔各层宽度须一致")
    cfg = MemoryConfig(hidden=hidden, transformer=transformer, memory_dim=memory_dim, window=window)
    env = _SpacesEnv(old.observation_space, old.action_space)
    new = MaskedRecurrentPPO("HybridPolicy", env, memory_config=cfg, gamma=old.gamma, device="cpu", seed=seed)
    net = new.policy.mlp_extractor
    net.pi_tower.load_state_dict(pi.state_dict())
    net.vf_tower.load_state_dict(vf.state_dict())
    new.policy.action_net.load_state_dict(old.policy.action_net.state_dict())
    new.policy.value_net.load_state_dict(old.policy.value_net.state_dict())
    assert all(not p.count_nonzero() for layer in (net.res_pi, net.res_vf) for p in layer.parameters())
    report = _verify(old.policy, new.policy, verify_obs, seed)
    new.num_timesteps = old.num_timesteps
    new.schedule_origin = old.num_timesteps
    path = save_model(new, dst, backend, migrated_from=dict(sha256=old._checkpoint_digest, steps=old.num_timesteps),
                      game_config=meta.get("game_config", {"decision_seconds": old._decision_seconds}))
    return dict(report, param_counts=param_counts(new), dst=str(path))
