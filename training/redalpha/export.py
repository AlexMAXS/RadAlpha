"""可选 ONNX 导出：带动作掩码的确定性推理，不需要游戏输入设备模拟。"""

from pathlib import Path
import numpy as np
import torch as th

from .core import SCHEMA_ID, N_FEATURES, N_ACTIONS, SCALES, FEATURES
from .policy import load_model, read_meta, write_json, sha256_file


def export_onnx(checkpoint: str, output: Path) -> Path:
    meta = read_meta(checkpoint)
    if meta.get("arch") == "recurrent":
        raise ValueError("recurrent 模型的 ONNX 导出已延后，当前仅支持 MLP")
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("先安装可选依赖: python -m pip install onnx") from exc
    model = load_model(checkpoint, meta["backend"])
    policy = model.policy.eval()

    class MaskedPolicy(th.nn.Module):
        def __init__(self):
            super().__init__()
            self.extractor = policy.features_extractor
            self.actor = policy.mlp_extractor.policy_net
            self.head = policy.action_net

        def forward(self, obs, mask):
            logits = self.head(self.actor(self.extractor(obs)))
            masked = th.where(mask, logits, th.full_like(logits, -1e9))
            return masked, th.argmax(masked, dim=1)

    wrapper = MaskedPolicy().eval()
    output = output.expanduser().resolve()
    if output.suffix != ".onnx":
        raise ValueError("输出文件扩展名必须为 .onnx")
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = th.zeros((1, N_FEATURES), dtype=th.float32)
    mask = th.ones((1, N_ACTIONS), dtype=th.bool)
    th.onnx.export(
        wrapper,
        (dummy, mask),
        str(output),
        input_names=["observation", "action_mask"],
        output_names=["masked_logits", "action"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "observation": {0: "batch"},
            "action_mask": {0: "batch"},
            "masked_logits": {0: "batch"},
            "action": {0: "batch"},
        },
    )
    onnx.checker.check_model(onnx.load(str(output)))
    value_path = output.with_name("value.onnx" if output.name.lower() != "value.onnx" else "critic.onnx")
    critic = th.nn.Sequential(
        policy.vf_features_extractor, policy.mlp_extractor.value_net, policy.value_net
    ).eval()
    th.onnx.export(
        critic,
        dummy,
        str(value_path),
        input_names=["observation"],
        output_names=["value"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"observation": {0: "batch"}, "value": {0: "batch"}},
    )
    onnx.checker.check_model(onnx.load(str(value_path)))
    # Compare the exported wrapper with SB3 on deterministic inputs.
    rng = np.random.default_rng(2026)
    obs = rng.uniform(-1, 1, (128, N_FEATURES)).astype(np.float32)
    masks = rng.random((128, N_ACTIONS)) > 0.5
    masks[:, 0] = True
    expected, _ = model.predict(obs, action_masks=masks, deterministic=True)
    with th.no_grad():
        _, actual = wrapper(th.as_tensor(obs), th.as_tensor(masks))
    np.testing.assert_array_equal(expected, actual.cpu().numpy())
    runtime_verified = False
    try:
        import onnxruntime as ort
    except ImportError:
        pass
    else:
        runtime = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
        _, deployed = runtime.run(None, {"observation": obs, "action_mask": masks})
        np.testing.assert_array_equal(expected, deployed)
        vf = ort.InferenceSession(str(value_path), providers=["CPUExecutionProvider"])
        with th.no_grad():
            expected_values = policy.predict_values(th.as_tensor(obs)).cpu().numpy()
        np.testing.assert_allclose(
            expected_values, vf.run(None, {"observation": obs})[0], rtol=1e-5, atol=1e-5
        )
        runtime_verified = True
    # Keep this distinct from a same-stem SB3 *.zip's required *.meta.json.
    write_json(
        output.with_name(output.name + ".meta.json"),
        {
            "schema": SCHEMA_ID,
            "backend": meta["backend"],
            "input_features": N_FEATURES,
            "value": value_path.name,
            "value_sha256": sha256_file(value_path),
            "policy_sha256": sha256_file(output),
            "checkpoint_sha256": meta["sha256"],
            "decision_seconds": meta["decision_seconds"],
            "frame_order": ["t-3", "t-2", "t-1", "t"],
            "frame_scales": SCALES.tolist(),
            "summary": [k for k, _ in FEATURES],
            "action_count": N_ACTIONS,
            "checkpoint_steps": meta["num_timesteps"],
            "onnxruntime_verified": runtime_verified,
            "note": "ONNX 模型必须接收真实游戏的同版本观测与合法动作掩码；不得直接代替 aimd.ini。",
        },
    )
    return output
