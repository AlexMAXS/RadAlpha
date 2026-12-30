# RadAlpha — 红色警戒2 强化学习AI

用 Chrono Divide Game API + MaskablePPO 训练的红警2 AI，目标是训练最强红警AI：像人一样用战术、根据敌人实时变招、对战中能思考。

## 结构

- `training/` — 训练系统：226维观测（34汇总+4x4空间网格）x4帧堆叠，30个宏观动作，MaskablePPO双塔MLP，Supalosa强AI对手，课程学习，独立评估，ONNX导出，GUI控制台
- `hongtu-adapter/` — 原版游戏适配层：内存只读感知（迷雾可见过滤，不透视）+ 鼠标键盘执行器 + 中文控制面板，急停保护
- `docs/` — 设计文档：v2架构、执行器与思考层、战术适应、LSTM+Transformer记忆分支、原版接入设计

## 主力模型

ablation-A：vs Supalosa 128局 45胜0负83平，得分率67.6%，零败。
模型权重为二进制文件（约17.7MB），不在本仓库内，见 Releases 或自行训练复现。

## 快速开始

训练需要合法的红警2 v1.006 安装目录（含 ra2.mix / language.mix / multi.mix），本仓库不包含任何EA游戏素材。

```bat
cd training
install_windows.cmd cu126
.venv\Scripts\python.exe -m redalpha doctor --backend chrono --mix-dir "<RA2安装目录>" --maps mp06t2.map
```

详细说明见 `training/README_v2_CN.md` 与 `docs/`。

## 边界

- 只用于单机与朋友知情同意的自定义房验证，不用于陌生人匹配/排位作弊
- 感知严格迷雾可见，不透视；不写游戏内存、不注入DLL、不改游戏文件

## 协议

MIT。Supalosa对手代码为MIT协议，见 training/bridge 内 LICENSE/NOTICE。
