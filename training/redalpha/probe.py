"""冻结记忆后，用独立合成局测试敌方力量象限的可读性。"""

import torch
from torch import nn

from .core import FRAME_FEATURES, SCALES
from .policy import load_model
from .recurrent import HybridExtractor, MemoryConfig


@torch.no_grad()
def _memories(extractor, labels, gap_steps, rng):
    results = []
    for region in labels.split(32):
        batch = len(region)
        frames = torch.randn(batch, 3 + gap_steps, FRAME_FEATURES, generator=rng) * 0.01
        grid = frames[:, :, 34:].reshape(batch, -1, 4, 4, 12)
        grid[..., 1] = grid[..., 3] = grid[..., 7] = 0
        # 每象限选一个固定格，展示敌方地面战力。
        grid[torch.arange(batch), :3, 2 * (region // 2), 2 * (region % 2), 1] = 1200 / SCALES[34 + 1]
        # 首帧补齐四帧栈，每行是一局，最后一次观测证据在 t=2。
        padded = torch.cat((frames[:, :1].expand(-1, 3, -1), frames), dim=1)
        obs = padded.unfold(1, 4, 1).transpose(-1, -2).flatten(2)
        starts = torch.zeros(frames.shape[:2], dtype=torch.bool)
        starts[:, 0] = True
        results.append(extractor.sequence(obs, starts)["mem"][:, -1].clone())
    return torch.cat(results)


@torch.random.fork_rng(devices=[])
def run_probe(model_path=None, backend="toy", episodes=400, gap_steps=20, seed=0, transformer=True) -> dict:
    if episodes < 4 or gap_steps < 4:
        raise ValueError("至少需要 4 局，gap_steps 至少为 4，以免当前四帧泄漏答案")
    rng = torch.Generator().manual_seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if model_path is None:
        extractor = HybridExtractor(MemoryConfig(transformer=transformer))
    else:
        extractor = load_model(model_path, backend).policy.mlp_extractor
        if not isinstance(extractor, HybridExtractor):
            raise ValueError("probe-memory 需要 recurrent 模型")
    extractor.eval().requires_grad_(False)
    labels = torch.randint(4, (episodes,), generator=rng)
    mem = _memories(extractor, labels, gap_steps, rng)
    split = int(episodes * 0.7)
    train, test = mem[:split], mem[split:]
    std, mean = torch.std_mean(train, dim=0)
    features = (mem - mean) / std.clamp_min(1e-6)
    head = nn.Linear(mem.size(1), 4)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(head(features[:split]), labels[:split])
        loss = loss + 0.01 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)

    def accuracy(logits):
        return (logits.argmax(1) == labels[split:]).sum().item() / len(test)

    with torch.no_grad():
        # 随机顺序循环移位，保证每个查询都配到另一局，允许象限偶然相同。
        order = torch.randperm(len(test), generator=rng)
        shuffled = torch.empty_like(order)
        shuffled[order] = order.roll(1)
        logits = head(features[split:])
        report = dict(episodes=episodes, train_episodes=split, test_episodes=len(test),
                      gap_steps=gap_steps, backend=backend, seed=seed, transformer=extractor.config.transformer,
                      model=str(model_path) if model_path is not None else None,
                      accuracy=accuracy(logits), baseline=0.25, shuffled_accuracy=accuracy(logits[shuffled]))
        if model_path is not None and hasattr(extractor, "aux_region"):
            report["aux_head_accuracy"] = accuracy(extractor.aux_region(test))
        return report
