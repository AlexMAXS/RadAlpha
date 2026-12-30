# RedAlpha 循环记忆策略 MVP

## 架构与参数量

每步接收按时间排列的四帧观测。N0 只走双塔，R1 加入 LSTM，H1 再加入因果注意力。每局开始时清空循环状态和历史窗口。

```text
4 × 226 → 904 → 策略塔 / 价值塔（各 512 → 512）→ 分别加残差 → 30 个动作 logits / 价值
                 最新帧 226 → 编码 128 → LSTM 128             ↑
                       编码历史 → Transformer → 门控融合       │
                               ↓                              │
                R1 取 LSTM，H1 取融合结果 → LayerNorm → mem → 两个残差投影
                                                        └→ 象限和单位辅助头
```

H1 用当前编码和 LSTM 隐状态之和查询最近 64 帧，采用 4 头注意力。动作选择仍使用合法动作掩码。迁移复制旧双塔及输出头，两个残差投影初始为零，因此初始策略和价值保持一致。

| 方案 | 推理参数 | 含辅助头 |
| --- | ---: | ---: |
| N0 | 1,467,935 | 不适用 |
| R1 | 1,761,695 | 1,763,372 |
| H1 | 1,927,327 | 1,929,004 |

## 迁移与训练

在 RedAlpha_V1_2_2 目录执行。将 REDALPHA_MIX_DIR 设为本机合法游戏资源目录。示例假设旧模型为 runs/N0/latest.zip，旁边有配套的 .meta.json，后端为 chrono，gamma 为默认 0.999。若不同，请显式传入与源模型一致的 --gamma。只加载可信模型。

单独迁移并检查 logits、价值和动作一致性可用下列命令。改为 --transformer off 可迁移至 R1。

```bash
PY=~/workspace/redalpha/.venv/bin/python
"$PY" -m redalpha migrate-recurrent --backend chrono --model runs/N0/latest.zip --output runs/H1-init.zip --transformer on
```

下面两条命令通过 --init-from 自动迁移旧模型，可跳过单独迁移。两个输出目录应为空或尚未创建。

```bash
"$PY" -m redalpha train --backend chrono --arch recurrent --workers 16 --steps 500000 --init-from runs/N0/latest.zip --transformer off --run-dir runs/R1
"$PY" -m redalpha train --backend chrono --arch recurrent --workers 16 --steps 500000 --init-from runs/N0/latest.zip --transformer on --run-dir runs/H1
```

循环架构默认注入 epochs=3、batch_size=1024、ent_coef=0.008、gae_lambda=0.98 和 target_kl=0.02。分组学习率与辅助损失系数按记忆架构自身步数调度：迁移保留旧模型累计步数作为调度原点，旧塔冻结 5 万步从迁移点起算，续训不重置。

续训时使用 --resume，与 --init-from 互斥。架构配置从检查点读取。保持 gamma、对局时限、奖励塑形和决策间隔一致。下例追加 500000 步，实际步数按完整 rollout 向上取整。

```bash
"$PY" -m redalpha train --backend chrono --arch recurrent --workers 16 --steps 500000 --resume runs/H1/latest.zip --run-dir runs/H1
```

## 记忆探针与对战评估

```bash
"$PY" -m redalpha probe-memory
"$PY" -m redalpha probe-memory --transformer off
"$PY" -m redalpha probe-memory --backend chrono --model runs/H1/latest.zip --episodes 400 --gap-steps 20 --seed 0
```

区域辅助头预测同局 t−50 至 t−5 中最后一次看到敌方力量时得分最高的象限。每格按还原后的敌地面战力、空中战力和矿车数相加（grid 通道 1、3、7），再按象限求和。矿车每辆计 1 分。并列最高、无历史证据或 t−3 至 t 任一帧任一象限仍有敌方力量时跳过。已探开的建筑可能持续可见，因此不计入证据。旧 checkpoint 可续训，旧象限头需适应新目标。

探针只用合成观测，无需启动游戏。无模型时随机初始化记忆，加载模型时使用其保存的 Transformer 设置。为避免四帧栈泄漏，--gap-steps 至少为 4。默认每局在 t=0、1、2 展示同一象限的敌方地面战力，随后撤去证据，在 t=22 查询记忆（每步 3 秒时距最后证据 60 秒）。按局划分 70% 训练集和 30% 测试集，仅用训练集标准化并拟合线性分类器。

accuracy 是测试集四象限准确率，baseline 为 0.25。shuffled_accuracy 将每个测试标签与另一局的记忆配对，同象限仍可能偶然匹配。有象限辅助头时，aux_head_accuracy 直接使用原始记忆评分。比较多个种子和间隔，可检查结果是否稳定。合成记忆可读性不能代替实战胜率。

将 recurrent 模型作为 benchmark 主控。比较 N0、R1 和 H1 时固定地图、开局、对手、种子和场数，并分别保存报告。

```bash
"$PY" -m redalpha benchmark --backend chrono --actor runs/H1/latest.zip --opponents rule:balanced,rule:rush,rule:defense --matches 24 --seed 34001 --output runs/H1/benchmark.json
```

## 已知边界

- chrono 真机吞吐、显存占用尚未测量，辅助标签有效覆盖率也需真机统计。
- recurrent 的 ONNX 导出和序列行为克隆（BC）延后，当前训练跳过 BC。
- 暂不支持 thinking/search。联赛对手只使用旧架构模型快照。
