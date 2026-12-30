"""并联残差记忆策略与有状态推理。"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.utils import explained_variance
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from .core import FRAME_FEATURES, N_ACTIONS, POLICY_FEATURES, SCALES

SCHEMA_RECURRENT = "redalpha-v2.1-226x4-30-recurrent"
STATE_VERSION = 1


@dataclass(frozen=True)
class MemoryConfig:
    frame_features: int = FRAME_FEATURES
    hidden: int = 512
    memory_dim: int = 128
    window: int = 64
    heads: int = 4
    ffn_dim: int = 256
    transformer: bool = True
    aux: bool = True

    def __post_init__(self):
        if self.heads < 1 or self.memory_dim < 1 or self.memory_dim % self.heads or self.window < 1:
            raise ValueError("记忆维度须为头数的正整数倍，窗口至少为 1")


def _config(value):
    return value if isinstance(value, MemoryConfig) else MemoryConfig(**(value or {}))


@dataclass
class MemoryState:
    h: torch.Tensor
    c: torch.Tensor
    hist: torch.Tensor
    hist_len: torch.Tensor

    @classmethod
    def zeros(cls, batch, device, dtype, config=MemoryConfig()):
        h = torch.zeros(batch, config.memory_dim, device=device, dtype=dtype)
        return cls(h, torch.zeros_like(h), h.new_zeros(batch, config.window, config.memory_dim),
                   torch.zeros(batch, device=device, dtype=torch.long))

    def detach(self):
        return MemoryState(self.h.detach(), self.c.detach(), self.hist.detach(), self.hist_len.detach())

    @torch.no_grad()
    def reset_mask(self, mask):
        mask = torch.as_tensor(mask, device=self.h.device, dtype=torch.bool).reshape(-1)
        for tensor in (self.h, self.c, self.hist, self.hist_len):
            tensor[mask] = 0


class _Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.memory_dim
        self.heads = config.heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.rel_bias = nn.Parameter(torch.zeros(self.heads, config.window))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, config.ffn_dim), nn.SiLU(), nn.Linear(config.ffn_dim, d))

    def forward(self, query, frames, distances, valid):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = split(self.q(query)), split(self.k(frames)), split(self.v(frames))
        scores = (q @ k.transpose(-2, -1)) / q.size(-1) ** 0.5
        scores = scores + self.rel_bias[:, distances.clamp(0, self.rel_bias.size(1) - 1)]
        weights = scores.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        x = self.norm1(query + self.o((weights @ v).transpose(1, 2).flatten(2)))
        return self.norm2(x + self.ffn(x))


class HybridExtractor(nn.Module):
    def __init__(self, config=MemoryConfig()):
        super().__init__()
        self.config = cfg = _config(config)
        d, width = cfg.memory_dim, cfg.hidden

        def tower():
            return nn.Sequential(nn.Linear(POLICY_FEATURES, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())

        self.pi_tower, self.vf_tower = tower(), tower()
        self.encoder = nn.Sequential(nn.Linear(cfg.frame_features, d), nn.LayerNorm(d), nn.SiLU())
        self.lstm = nn.LSTMCell(d, d)
        if cfg.transformer:
            self.transformer = _Transformer(cfg)
            self.gate = nn.Linear(2 * d, d)
            nn.init.normal_(self.gate.weight, std=0.001)
            nn.init.zeros_(self.gate.bias)
        self.norm = nn.LayerNorm(d)
        self.res_pi, self.res_vf = nn.Linear(d, width), nn.Linear(d, width)
        for layer in (self.res_pi, self.res_vf):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if cfg.aux:
            self.aux_region = nn.Linear(d, 4)
            self.aux_unit = nn.Linear(d, 9)

    def initial_state(self, batch):
        weight = self.encoder[0].weight
        return MemoryState.zeros(batch, weight.device, weight.dtype, self.config)

    def encode_frame(self, frame226):
        return self.encoder(frame226)

    def _cell(self, enc, h, c, starts):
        reset = starts[:, None]
        return self.lstm(enc, (h.masked_fill(reset, 0), c.masked_fill(reset, 0)))

    def _run(self, obs, starts, prefix, lengths, h, c):
        """前缀有效帧靠右，输出缓存有效帧靠左。单步与序列共用边界。"""
        p, t, window = prefix.size(1), obs.size(1), self.config.window
        enc = self.encode_frame(obs[..., -self.config.frame_features:])
        frames = torch.cat((prefix, enc), dim=1)
        hidden = []
        for i in range(t):
            h, c = self._cell(enc[:, i], h, c, starts[:, i])
            hidden.append(h)
        hs = torch.stack(hidden, dim=1)

        positions = torch.arange(p + t, device=obs.device)
        # 每个 query 的最早合法位置取局首、有效前缀起点和窗口左界的最大值。
        first = torch.where(starts, positions[p:], p - lengths[:, None]).cummax(1).values
        first = torch.maximum(first, positions[p:] - window + 1)
        fused = hs
        if self.config.transformer:
            distances = positions[p:, None] - positions
            valid = (distances >= 0) & (positions >= first[..., None])
            trans = self.transformer(enc + hs, frames, distances, valid)
            gate = self.gate(torch.cat((hs, trans), dim=-1)).sigmoid()
            fused = gate * hs + (1 - gate) * trans
        mem = self.norm(fused)
        indices = first[:, -1:] + torch.arange(window, device=obs.device)
        rows = torch.arange(len(obs), device=obs.device)[:, None]
        hist = frames[rows, indices.clamp_max(p + t - 1)].masked_fill((indices >= p + t)[..., None], 0)
        state = MemoryState(h, c, hist, p + t - first[:, -1])
        return dict(latent_pi=self.pi_tower(obs) + self.res_pi(mem),
                    latent_vf=self.vf_tower(obs) + self.res_vf(mem), mem=mem, final_state=state)

    def step(self, obs904, state, episode_starts=None):
        batch, window = len(obs904), self.config.window
        starts = torch.zeros(batch, 1, device=obs904.device, dtype=torch.bool)
        if episode_starts is not None:
            starts = torch.as_tensor(episode_starts, device=obs904.device, dtype=torch.bool).reshape(batch, 1)
        idx = state.hist_len[:, None] + torch.arange(1 - window, 0, device=obs904.device)
        prefix = state.hist[torch.arange(batch, device=obs904.device)[:, None], idx.clamp_min(0)]
        out = self._run(obs904[:, None], starts, prefix, state.hist_len.clamp_max(window - 1), state.h, state.c)
        return out["latent_pi"][:, 0], out["latent_vf"][:, 0], out["mem"][:, 0], out["final_state"]

    def sequence(self, obs_seq, episode_starts, prefix_frames=None, prefix_starts=None, warmup=16, prefix_lens=None):
        batch, device = len(obs_seq), obs_seq.device
        state = self.initial_state(batch)
        h, c = state.h, state.c
        lengths, prefix = state.hist_len, state.hist[:, :0]
        if prefix_frames is not None and prefix_frames.size(1):
            p = prefix_frames.size(1)
            lengths = lengths + p if prefix_lens is None else torch.as_tensor(prefix_lens, device=device).long()
            pos = torch.arange(p, device=device)
            valid = pos >= p - lengths[:, None]
            resets = torch.zeros_like(valid) if prefix_starts is None else torch.as_tensor(
                prefix_starts, device=device, dtype=torch.bool
            ) & valid
            lengths = torch.minimum(lengths, p - torch.where(resets, pos, 0).amax(1))
            encoded = self.encode_frame(prefix_frames.masked_fill(~valid[..., None], 0))
            with torch.no_grad():
                for i in range(max(0, p - warmup), p):
                    h, c = self._cell(encoded[:, i].detach(), h, c, resets[:, i])
                    h, c = h * valid[:, i:i+1], c * valid[:, i:i+1]
            prefix = encoded[:, max(0, p - self.config.window + 1):]
            lengths = lengths.clamp_max(prefix.size(1))
        starts = torch.as_tensor(episode_starts, device=device, dtype=torch.bool)
        return self._run(obs_seq, starts, prefix, lengths, h, c)

    @torch.no_grad()
    def state_from_history(self, frames_list, starts_list):
        """逐环境重放真实历史，不补造帧。"""
        state = self.initial_state(len(frames_list))
        for i, (frames, starts) in enumerate(zip(frames_list, starts_list, strict=True)):
            if not len(frames):
                continue
            frames = torch.as_tensor(frames, device=state.h.device, dtype=state.h.dtype)
            starts = torch.as_tensor(starts, device=state.h.device, dtype=torch.bool)
            last = starts.nonzero().flatten()
            enc = self.encode_frame(frames[int(last[-1]) if len(last) else 0:])
            h, c = state.h[i], state.c[i]
            for frame in enc:
                h, c = self.lstm(frame, (h, c))
            n = min(len(enc), self.config.window)
            state.h[i], state.c[i] = h, c
            state.hist[i, :n], state.hist_len[i] = enc[-n:], n
        return state

    def param_counts(self):
        return param_counts(self)


def group_lrs(num_timesteps, freeze_tower_steps=50_000):
    t, freeze = num_timesteps, freeze_tower_steps
    pi, vf = 2.5e-5, 5e-5
    if t < freeze:
        pi = vf = 0.0
    elif freeze and t < freeze + 50_000:
        pi, vf = 1e-5, 2.5e-5
    remaining = max(0, 200_000 - t) / 200_000
    # MVP 门控与记忆支路共用学习率。
    memory = (1 + 2 * remaining) / 10_000
    return dict(old_pi=pi, old_vf=vf, residual=(1 + 4 * remaining) / 10_000, memory=memory, aux=memory)


def aux_coef_at(t, base=0.05, decay_steps=500_000):
    if 3 * t < decay_steps:
        return base
    if 3 * t < 2 * decay_steps:
        return base * 0.6
    return base * (0.3 if t < decay_steps else 0.1)


def _group(name):
    name = name.removeprefix("mlp_extractor.")
    if name.startswith(("pi_tower.", "action_net.")):
        return "old_pi"
    if name.startswith(("vf_tower.", "value_net.")):
        return "old_vf"
    if name.startswith("res_"):
        return "residual"
    return "aux" if name.startswith("aux_") else "memory"


def param_counts(model):
    module = getattr(model, "policy", model)
    total = sum(p.numel() for p in module.parameters())
    if isinstance(module, (HybridPolicy, HybridExtractor)):
        old = sum(p.numel() for n, p in module.named_parameters() if _group(n).startswith("old_"))
        aux = sum(p.numel() for n, p in module.named_parameters() if _group(n) == "aux")
    else:
        old, aux = total, 0
    return dict(old_tower=old, memory_inference=total - old - aux, aux=aux,
                total_inference=total - aux, total_training=total)


class HybridPolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, memory_config=None, **kwargs):
        self.memory_config = _config(memory_config)
        super().__init__(*args, **kwargs)
        self._state = None

    def _build(self, lr_schedule):
        self.mlp_extractor = HybridExtractor(self.memory_config)
        self.action_net = nn.Linear(self.memory_config.hidden, N_ACTIONS)
        self.value_net = nn.Linear(self.memory_config.hidden, 1)
        groups = {k: dict(name=k, params=[], lr=v) for k, v in group_lrs(0).items()}
        for name, param in self.named_parameters():
            groups[_group(name)]["params"].append(param)
        self.optimizer = torch.optim.Adam(list(groups.values()), eps=1e-5)

    def param_counts(self):
        return param_counts(self)

    def initial_state(self, batch):
        return self.mlp_extractor.initial_state(batch)

    def state_from_history(self, frames_list, starts_list):
        return self.mlp_extractor.state_from_history(frames_list, starts_list)

    def reset_state(self, batch=1):
        self._state = self.initial_state(batch)

    def _step(self, obs, state, episode_starts):
        if state is not None:
            return self.mlp_extractor.step(obs, state, episode_starts)
        if self._state is None or len(self._state.h) != len(obs):
            self.reset_state(len(obs))
        result = self.mlp_extractor.step(obs, self._state, episode_starts)
        self._state = result[-1].detach()
        return result

    def _distribution(self, latent, masks):
        dist = self._get_action_dist_from_latent(latent)
        if masks is not None:
            dist.apply_masking(masks)
        return dist

    def forward(self, obs, deterministic=False, action_masks=None, state=None, episode_starts=None):
        pi, vf, _, new = self._step(obs, state, episode_starts)
        dist = self._distribution(pi, action_masks)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, self.value_net(vf), dist.log_prob(actions), new

    def get_distribution(self, obs, action_masks=None, state=None, episode_starts=None):
        """同时返回分布、新状态和记忆，旧版单返回值模仿学习仅适用于 MLP。"""
        pi, _, mem, new = self._step(obs, state, episode_starts)
        return self._distribution(pi, action_masks), new, mem

    def predict_values(self, obs, state=None, episode_starts=None):
        _, vf, _, new = self._step(obs, state, episode_starts)
        return self.value_net(vf), new

    def _predict(self, obs, deterministic=False, action_masks=None):
        dist, _, _ = self.get_distribution(obs, action_masks)
        return dist.get_actions(deterministic=deterministic)

    def logits_values(self, obs, state, episode_starts=None):
        pi, vf, _, new = self._step(obs, state, episode_starts)
        return self.action_net(pi), self.value_net(vf), new

    def evaluate_actions_sequence(self, obs_seq, actions, action_masks, episode_starts,
                                  prefix_frames=None, prefix_starts=None, warmup=16, prefix_lens=None):
        net = self.mlp_extractor
        seq = net.sequence(obs_seq, episode_starts, prefix_frames, prefix_starts, warmup, prefix_lens)
        shape = obs_seq.shape[:2]
        masks = None if action_masks is None else action_masks.reshape(-1, N_ACTIONS)
        dist = self._distribution(seq["latent_pi"].flatten(0, 1), masks)
        mem = seq["mem"]
        return dict(values=self.value_net(seq["latent_vf"]).squeeze(-1),
                    log_prob=dist.log_prob(actions.reshape(-1)).reshape(shape),
                    entropy=dist.entropy().reshape(shape), mem=mem,
                    aux_region_logits=net.aux_region(mem) if net.config.aux else None,
                    aux_unit_logits=net.aux_unit(mem) if net.config.aux else None)


def frame_evidence(frame226):
    """按协议还原战力和数量，象限依次为左上、右上、左下、右下。"""
    raw = np.asarray(frame226) * SCALES
    grid = raw[..., 34:].reshape(*raw.shape[:-1], 4, 4, 12)
    # 已探开的建筑可持续可见。只统计敌地面、空中战力和矿车数。
    force = grid[..., 1] + grid[..., 3] + grid[..., 7]
    regions = force.reshape(*raw.shape[:-1], 2, 2, 2, 2).sum(axis=(-3, -1))
    return dict(region_evidence=regions.reshape(*raw.shape[:-1], 4), unit_counts=raw[..., 18:21])


def aux_labels(frames, episode_starts):
    """仅从同局失视窗口取最近证据，排除四帧内已暴露的答案。"""
    evidence = frame_evidence(frames)
    regions, units = evidence["region_evidence"], evidence["unit_counts"]
    region = np.full(len(frames), -1, dtype=np.int64)
    unit = np.full((len(frames), 3), -1, dtype=np.int64)
    seen = np.column_stack((regions.max(axis=1) > 0, units > 0))
    latest = np.full(4, -100)
    start = 0
    for t, reset in enumerate(episode_starts):
        if reset:
            start = t
            latest.fill(-100)
        if t - start < 5:
            continue
        latest[seen[t - 5]] = t - 5
        valid = (latest >= t - 50) & ~seen[t - 3:t + 1].any(axis=0)
        if valid[0]:
            scores = regions[latest[0]]
            if np.isclose(scores, scores.max()).sum() == 1:
                region[t] = scores.argmax()
        for b, threshold in enumerate((6, 4, 3)):
            if valid[b + 1]:
                unit[t, b] = 2 if round(units[latest[b + 1], b]) >= threshold else 1
    return region, region >= 0, unit, unit >= 0


def aux_loss(mem, region_logits, unit_logits, region_label, region_valid, unit_label, unit_valid):
    """各兵种独立求均值，空项保留零梯度。"""
    def ce(logits, labels, valid):
        labels = torch.as_tensor(labels, device=mem.device, dtype=torch.long)
        valid = torch.as_tensor(valid, device=mem.device, dtype=torch.bool)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.masked_fill(~valid, -1).flatten(),
                               ignore_index=-1, reduction="sum")
        return loss / valid.sum().clamp_min(1)

    region = ce(region_logits, region_label, region_valid)
    units = unit_logits.reshape(-1, 3, 3)
    unit = torch.stack([ce(units[:, b], unit_label[..., b], unit_valid[..., b]) for b in range(3)]).mean()
    return (region + unit) * 0.5, dict(region_loss=region.detach(), unit_loss=unit.detach(),
                                      region_valid=region_valid.sum(), unit_valid=unit_valid.sum())


def _numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


class SequenceRolloutBuffer:
    """时间优先存储，按环境切片。只保留原始观测和真实历史帧。"""

    def __init__(self, n_steps, n_envs, obs_shape=(POLICY_FEATURES,), action_dim=N_ACTIONS,
                 gamma=0.999, gae_lambda=0.98, device="cpu", bptt=64, warmup=16, window=64):
        if bptt < 1 or warmup < 0 or window < 1:
            raise ValueError("序列长度、预热或窗口不合法")
        self.n_steps, self.n_envs = shape = (n_steps, n_envs)
        self.bptt, self.warmup, self.window = bptt, warmup, window
        self.gamma, self.gae_lambda, self.device = gamma, gae_lambda, device
        self.observations = np.zeros((*shape, *obs_shape), np.float32)
        self.actions = np.zeros(shape, np.int64)
        self.action_masks = np.zeros((*shape, action_dim), bool)
        self.episode_starts = np.zeros(shape, bool)
        self.rewards, self.values, self.log_probs, self.advantages, self.returns = (
            np.zeros(shape, np.float32) for _ in range(5)
        )
        self.region_label = np.full(shape, -1, np.int64)
        self.unit_label = np.full((*shape, 3), -1, np.int64)
        self.reset()

    def reset(self):
        self.pos = 0
        self.full = False
        self.region_label.fill(-1)
        self.unit_label.fill(-1)
        self.region_valid = self.region_label >= 0
        self.unit_valid = self.unit_label >= 0
        self.set_prefix([[]] * self.n_envs, [[]] * self.n_envs)

    def set_prefix(self, prefix_frames_list, prefix_starts_list):
        self.prefix_lens = np.array([len(x) for x in prefix_frames_list], dtype=np.int64)
        p = self.prefix_lens.max()
        self.prefix_frames = np.zeros((self.n_envs, p, FRAME_FEATURES), np.float32)
        self.prefix_starts = np.ones((self.n_envs, p), bool)
        for i, n in enumerate(self.prefix_lens):
            if n:
                self.prefix_frames[i, -n:] = prefix_frames_list[i]
                self.prefix_starts[i, -n:] = prefix_starts_list[i]

    def add(self, obs, actions, rewards, episode_starts, values, log_probs, action_masks):
        i = self.pos
        self.observations[i], self.action_masks[i] = obs, action_masks
        for dst, src in zip((self.actions, self.rewards, self.episode_starts, self.values, self.log_probs),
                            (actions, rewards, episode_starts, values, log_probs)):
            dst[i] = _numpy(src).reshape(-1)
        self.pos += 1
        self.full = self.pos == self.n_steps

    def compute_returns_and_advantage(self, last_values, dones):
        next_value = _numpy(last_values).reshape(-1)
        done = _numpy(dones).reshape(-1)
        gae = 0
        for i in reversed(range(self.pos)):
            discount = self.gamma * np.logical_not(done)
            delta = self.rewards[i] + discount * next_value - self.values[i]
            gae = delta + discount * self.gae_lambda * gae
            self.advantages[i] = gae
            next_value, done = self.values[i], self.episode_starts[i]
        self.returns[:] = self.advantages + self.values

    def _history(self, env, end, limit):
        start = max(0, end - limit)
        n = min(self.prefix_lens[env], limit - (end - start))
        left = self.prefix_frames.shape[1] - n
        frames = self.observations[start:end, env, -FRAME_FEATURES:]
        starts = self.episode_starts[start:end, env]
        return (np.concatenate((self.prefix_frames[env, left:], frames)),
                np.concatenate((self.prefix_starts[env, left:], starts)))

    def finalize_aux(self):
        for env in range(self.n_envs):
            frames, starts = self._history(env, self.pos, self.pos + 50)
            for dst, labels in zip((self.region_label, self.region_valid, self.unit_label, self.unit_valid),
                                   aux_labels(frames, starts)):
                dst[:self.pos, env] = labels[-self.pos:]

    def get(self, batch_size_tokens, rng, *, compact=False):
        if not self.full:
            raise ValueError("需要完整 rollout")
        t = self.bptt
        offset = int(rng.integers(t))
        slices = [(env, i) for env in range(self.n_envs) for i in range(-offset, self.n_steps, t)]
        rng.shuffle(slices)
        size = max(1, batch_size_tokens // t)
        fields = dict(obs=self.observations, actions=self.actions, masks=self.action_masks,
                      episode_starts=self.episode_starts, advantages=self.advantages, returns=self.returns,
                      old_log_probs=self.log_probs, old_values=self.values, region_label=self.region_label,
                      region_valid=self.region_valid, unit_label=self.unit_label, unit_valid=self.unit_valid)
        for first in range(0, len(slices), size):
            group = slices[first:first + size]
            shape = (len(group), t)
            batch = {k: np.zeros(shape + v.shape[2:], v.dtype) for k, v in fields.items()}
            batch["valid_mask"] = np.zeros(shape, bool)
            batch["masks"].fill(True)
            batch["episode_starts"].fill(True)
            batch["region_label"].fill(-1)
            batch["unit_label"].fill(-1)
            histories = [self._history(e, max(i, 0), self.window - 1 + self.warmup) for e, i in group]
            lengths = np.array([len(f) for f, _ in histories])
            p = lengths.max()
            batch["prefix_lens"] = lengths
            batch["prefix_frames"] = np.zeros((len(group), p, FRAME_FEATURES), np.float32)
            batch["prefix_starts"] = np.ones((len(group), p), bool)
            for row, (env, i) in enumerate(group):
                lo, hi = max(i, 0), min(i + t, self.n_steps)
                # 训练时将首片左 pad 移到右侧，避免虚假帧推进 LSTM 或截断真实前缀。
                pad = 0 if compact else lo - i
                dst = slice(pad, pad + hi - lo)
                batch["valid_mask"][row, dst] = True
                for key, source in fields.items():
                    batch[key][row, dst] = source[lo:hi, env]
                left = p - lengths[row]
                batch["prefix_frames"][row, left:], batch["prefix_starts"][row, left:] = histories[row]
            yield {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}


class _SpacesEnv(gym.Env):
    """仅用于按协议空间构造模型。"""
    def __init__(self, observation_space=None, action_space=None):
        self.observation_space = observation_space or gym.spaces.Box(-1, 1, (POLICY_FEATURES,), np.float32)
        self.action_space = action_space or gym.spaces.Discrete(N_ACTIONS)

    def reset(self, **kwargs):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError


class MaskedRecurrentPPO(MaskablePPO):
    """带动作掩码和历史重建的序列 PPO。"""
    policy_aliases = {"HybridPolicy": HybridPolicy}

    def __init__(self, policy, env, *, memory_config=None, bptt=64, warmup=16, aux_memory_coef=0.05,
                 aux_decay_steps=500_000, freeze_tower_steps=50_000, policy_kwargs=None, **kwargs):
        options = dict(policy_kwargs or {})
        self.memory_config = _config(memory_config if memory_config is not None else options.get("memory_config"))
        options["memory_config"] = asdict(self.memory_config)
        self.bptt, self.warmup = bptt, warmup
        self.aux_memory_coef, self.aux_decay_steps = aux_memory_coef, aux_decay_steps
        self.freeze_tower_steps = freeze_tower_steps
        # 分组 LR 与辅助系数按记忆架构自身步数调度；迁移时由 migrate_model
        # 设为旧模型步数，冻结期从迁移点重新起算，续训经保存恢复。
        self.schedule_origin = 0
        self._illegal_actions = 0
        self.audit_metrics = {}
        self.aux_metrics = {}
        defaults = dict(gamma=0.999, gae_lambda=0.98, ent_coef=0.008, target_kl=0.02, clip_range=0.2,
                        max_grad_norm=0.5, vf_coef=0.5, n_epochs=3, batch_size=1024)
        super().__init__(policy, env, policy_kwargs=options, **(defaults | kwargs))

    def _setup_model(self):
        super()._setup_model()
        self.rollout_buffer = SequenceRolloutBuffer(
            self.n_steps, self.n_envs, self.observation_space.shape, self.action_space.n, self.gamma,
            self.gae_lambda, self.device, self.bptt, self.warmup, self.memory_config.window)
        self._rng = np.random.default_rng(self.seed)
        self.reset_state()

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            "_mem_state", "_history", "rollout_buffer", "_last_obs", "_last_episode_starts", "_rng"
        ]

    def reset_state(self):
        self.policy.reset_state()
        self._mem_state = self.policy.initial_state(self.n_envs)
        self._history = [deque(maxlen=256) for _ in range(self.n_envs)]

    @torch.no_grad()
    def predict(self, observation, state=None, episode_start=None, deterministic=False, action_masks=None):
        self.policy.set_training_mode(False)
        obs, vectorized = self.policy.obs_to_tensor(observation)
        actions, _, _, new = self.policy(obs.float(), deterministic, action_masks, state, episode_start)
        result = actions.cpu().numpy()
        return (result if vectorized else result.squeeze(0)), new

    def _setup_learn(self, total_timesteps, callback=None, reset_num_timesteps=True, *args, **kwargs):
        if reset_num_timesteps or self._last_obs is None:
            self.reset_state()
        return super()._setup_learn(total_timesteps, callback, reset_num_timesteps, *args, **kwargs)

    @torch.no_grad()
    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps, use_masking=True):
        if not use_masking:
            raise ValueError("RedAlpha 采样必须启用动作掩码")
        self.policy.set_training_mode(False)
        rollout_buffer.reset()
        callback.on_rollout_start()
        frames = [np.asarray([f for f, _ in history], np.float32).reshape(-1, FRAME_FEATURES)
                  for history in self._history]
        starts = [np.asarray([s for _, s in history], bool) for history in self._history]
        self._mem_state = self.policy.state_from_history(frames, starts)
        # 短注意力窗口也需要保留辅助标签的完整失视窗口。
        limit = max(50, self.memory_config.window - 1 + self.warmup)
        rollout_buffer.set_prefix([f[-limit:] for f in frames], [s[-limit:] for s in starts])
        for n_steps in range(n_rollout_steps):
            action_masks = get_action_masks(env)
            obs = torch.as_tensor(self._last_obs, device=self.device)
            actions, values, log_probs, self._mem_state = self.policy(
                obs, action_masks=action_masks, state=self._mem_state, episode_starts=self._last_episode_starts)
            actions = actions.cpu().numpy()
            illegal = int(np.count_nonzero(~action_masks[np.arange(env.num_envs), actions].astype(bool)))
            self._illegal_actions += illegal
            if illegal:
                raise RuntimeError("策略采样了掩码外动作")
            new_obs, rewards, dones, infos = env.step(actions)
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            rollout_buffer.add(self._last_obs, actions, rewards, self._last_episode_starts,
                               values, log_probs, action_masks)
            for i, history in enumerate(self._history):
                history.append((self._last_obs[i, -FRAME_FEATURES:].copy(), self._last_episode_starts[i]))
            # VecEnv 自动重置，超时与终局都截断 GAE。
            self._last_obs, self._last_episode_starts = new_obs, dones
        last_values, _ = self.policy.predict_values(torch.as_tensor(new_obs, device=self.device),
                                                     self._mem_state, dones)
        rollout_buffer.compute_returns_and_advantage(last_values, dones)
        rollout_buffer.finalize_aux()
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def _evaluate_batch(self, b):
        return self.policy.evaluate_actions_sequence(
            b["obs"], b["actions"], b["masks"], b["episode_starts"], b["prefix_frames"],
            b["prefix_starts"], self.warmup, b["prefix_lens"])

    @torch.no_grad()
    def _audit(self, seed, clip):
        # 在任何更新之前复用首轮切片，隔离参数变化造成的偏差。
        errors = []
        for b in self.rollout_buffer.get(self.batch_size, np.random.default_rng(seed), compact=True):
            errors.append((self._evaluate_batch(b)["log_prob"] - b["old_log_probs"])[b["valid_mask"]])
        delta = torch.cat(errors).cpu().numpy()
        absolute = np.abs(delta)
        self.audit_metrics = dict(mean_abs=float(absolute.mean()), p95=float(np.percentile(absolute, 95)),
                                  p99=float(np.percentile(absolute, 99)),
                                  clip_changed=float((np.abs(np.exp(delta) - 1) > clip).mean()))
        for key, value in self.audit_metrics.items():
            self.logger.record("audit/" + key, value)

    def train(self):
        self.policy.set_training_mode(True)
        optimizer = self.policy.optimizer
        relative_steps = max(0, self.num_timesteps - getattr(self, "schedule_origin", 0))
        rates = group_lrs(relative_steps, self.freeze_tower_steps)
        for group in optimizer.param_groups:
            group["lr"] = rates[group["name"]]
            self.logger.record("train/lr_" + group["name"], group["lr"])
        coef = aux_coef_at(relative_steps, self.aux_memory_coef, self.aux_decay_steps)
        clip = self.clip_range(self._current_progress_remaining)
        vf_clip = None if self.clip_range_vf is None else self.clip_range_vf(self._current_progress_remaining)
        buf = self.rollout_buffer
        self.aux_metrics = dict(region_valid=int(buf.region_valid.sum()), unit_valid=int(buf.unit_valid.sum()))
        metrics = []
        stop = False
        for epoch in range(self.n_epochs):
            seed = self._rng.integers(2**32)
            if epoch == 0:
                self._audit(seed, clip)
            for b in buf.get(self.batch_size, np.random.default_rng(seed), compact=True):
                out = self._evaluate_batch(b)
                valid = b["valid_mask"]
                adv = b["advantages"][valid]
                if self.normalize_advantage and adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                delta = out["log_prob"][valid] - b["old_log_probs"][valid]
                ratio = delta.exp()
                policy_loss = -torch.minimum(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                values = out["values"][valid]
                if vf_clip is not None:
                    old = b["old_values"][valid]
                    values = old + (values - old).clamp(-vf_clip, vf_clip)
                value_loss = F.mse_loss(values, b["returns"][valid])
                entropy_loss = -out["entropy"][valid].mean()
                auxiliary = values.new_zeros(())
                if self.memory_config.aux:
                    auxiliary, _ = aux_loss(out["mem"], out["aux_region_logits"], out["aux_unit_logits"],
                                            b["region_label"], b["region_valid"], b["unit_label"], b["unit_valid"])
                loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss + coef * auxiliary
                with torch.no_grad():
                    kl = ((ratio - 1) - delta).mean()
                    fraction = ((ratio - 1).abs() > clip).float().mean()
                    metrics.append(torch.stack((policy_loss, value_loss, entropy_loss, auxiliary, kl, fraction, loss)))
                if self.target_kl is not None and kl.item() > 1.5 * self.target_kl:
                    stop = True
                    break
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                optimizer.step()
            self._n_updates += 1
            if stop:
                break
        names = ("policy_gradient_loss", "value_loss", "entropy_loss", "aux_loss", "approx_kl", "clip_fraction", "loss")
        for name, value in zip(names, torch.stack(metrics).mean(0).tolist()):
            self.logger.record("train/" + name, value)
        for key, value in self.aux_metrics.items():
            self.logger.record("train/aux_" + key, value)
        self.logger.record("train/aux_coef", coef)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/explained_variance", explained_variance(buf.values.flatten(), buf.returns.flatten()))
        self.logger.record("train/clip_range", clip)
        if vf_clip is not None:
            self.logger.record("train/clip_range_vf", vf_clip)
