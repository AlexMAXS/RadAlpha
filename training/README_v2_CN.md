# RedAlpha v2 离线使用

只用于本地 1v1。策略协议为 `redalpha-v2.0-226x4-30`。请为 v2 使用新运行目录。随包的 `examples/chrono_seed` 属于 v1，不能用于 v2 续训、评估或导出。检查点和同名 `.meta.json` 必须配对，只加载可信来源的 ZIP。

## 安装和核验

Windows 选择 `install_windows.cmd cpu` 或 `install_windows.cmd cu126`。无参数重新安装时尝试保留现有 CUDA 构建。cu126 需要兼容的 NVIDIA 驱动。使用项目虚拟环境运行下列命令。ONNX 依赖为可选项。

```shell
python -m pip install -r requirements-onnx.txt
python -m redalpha doctor --backend toy
python -m redalpha doctor --backend chrono
```

没有 MIX 时，第二个 doctor 只核验本地桥接协议。配置环境变量 `REDALPHA_MIX_DIR` 或传入 `--mix-dir` 后才会测试游戏。修改 TypeScript 后在 bridge 目录运行 `npm run build` 和 `npm test`。

## 短流程

```shell
python -m redalpha train --backend toy --workers 2 --steps 256 --n-steps 64 --batch-size 64 --bc-episodes 2 --max-minutes 1 --eval-every 128 --eval-matches 1 --device cpu --run-dir runs/toy_check
python -m redalpha benchmark --backend toy --model runs/toy_check/latest.zip --matches 1 --max-minutes 1 --output runs/toy_check/bench.json
python -m redalpha match --backend toy --model runs/toy_check/latest.zip --opponents rule:rush --strategy --search --output runs/toy_check/match.json
python -m redalpha export-onnx --model runs/toy_check/latest.zip --output runs/toy_check/policy.onnx
```

每个评估对手少于 24 局时不发布 best。短流程使用 latest。导出目录中包含策略图、价值图和清单，建议每个检查点使用独立目录，避免覆盖同名 value.onnx。策略图输入分别为 float32[B,904] 和 bool[B,30]，输出为掩码 logits 及动作。价值图输出为 float32[B,1]。部署时宿主负责按时间顺序堆叠四帧、维护可见情报和复验订单。

## 训练和评估

- 训练参数见 config.example.toml。标准 PPO 的策略和价值网络各两层 512，学习率 0.00025，gamma 0.999，GAE 0.97。默认每 3 游戏秒决策，20 分钟超时。BC 默认 80 局，样本覆盖见 imitation.json。训练时保留 PPO 随机采样。
- `--device auto` 在 CUDA 前反向探针成功时会额外做两设备各 1 轮预热和 3 轮计时。只想做短冒烟可直接指定 cpu。冻结对手在 CPU 运行。标准训练遇到 CUDA OOM 时，auto 关闭并行环境后尝试从完整检查点在当前 Python 进程切到 CPU 一次。
- `--opponent curriculum` 混入中途变招脚本。chrono 可显式选择 `--opponent supalosa`，或用 `--opponent curriculum-supalosa` 在 50 万步后划出 10% 的对局给 Supalosa。toy 不支持 Supalosa。
- benchmark 默认每对手至少 24 局，按地图、阵营、席位完整周期上调。显式 `--matches` 固定局数。默认 chrono 对手为 balanced、rush、defense 和 Supalosa。通过 `--output` 保存 JSON、逐局 JSONL 和 case 清单。正式 evolution 使用独立联赛和精确百万步预算，默认需要先生成 `runs/chrono_v2/best.zip` 或替换配置中的种子路径。
- 模型评估可分别开启 `--strategy` 和 `--search`，默认均关闭。后者要求 3 秒决策，调用 PyTorch 价值塔比较静止、靠近两种情景。只外推可见单位运动、生产付款和队列，不预测火力、击杀或新发现。查看报告 matches 下的 decisions_log 可区分实际评分、预算不足和无效预测。该限时机制面向离线决策，未标定原版 UI 回执延迟。
- 交换量只计持续可见时低于此前最低血量的部分。断视、消失和瞬间死亡不会补估伤害。toy 的战果和每秒步数不能用于推断 chrono 或原版胜率。
