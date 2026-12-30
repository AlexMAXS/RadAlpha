# 赤潮 RED-ALPHA V1.0

> 本文为上一版基础引擎操作说明。V1.1 正式百万步进化请阅读 README_RedAlpha_Evolution_1M_CN.md；旧模式不代表正式多地图训练已启动。

**中文像素风红警2强化学习训练中心 | 本地、离线、可复训、可评估**

本工程采用真实 Chrono Divide 游戏 API 和 Python MaskablePPO，提供规则示范热启动、分层宏观决策、合法动作掩码、并行自我对战、历史模型联赛、独立胜率评估、断点续训和可选 ONNX 导出。

> **重要区别**：Chrono Divide 是《红色警戒2》经典版的复刻游戏引擎，不是原版 `gamemd.exe` 或《尤里的复仇》的运行时外挂。V1.0 只做本地机器人对战与训练，不连接公开网游房间、不读取进程内存、不修改游戏资源。所有双方单位、资金、建造和对局结果都由游戏引擎按相同规则计算。

## 1. 工程包含什么

| 模块 | 说明 |
|---|---|
| CHRONO | 真实游戏引擎后端，通过 Node.js 官方 Game API 启动无界面对局 |
| TOY | 简化教学仿真，验证 Gym、PPO、随机种子和流程，不是红警2游戏引擎 |
| 34维观测 | 资金、电力、基地/队列、己方单位、可见敌方单位、探索比例等 |
| 18类宏动作 | 展开基地、设施生产、矿车、步兵、坦克、对空单位、侦察、集结、推进、撤回、维修 |
| 基础执行器 | 自动摆放已生产好的建筑、合法的矿车维护、队列检查、移动指令冷却 |
| 规则模仿 | 利用规则机器人产生有效示范，通过掩码分类损失预训练策略网络 |
| MaskablePPO | 真实神经网络、Actor/Critic 与优化器；使用动作掩码训练 |
| 课程联赛 | 简单对手 → 多风格规则对手 → 冻结历史模型；整局不替换对手权重 |
| 评估系统 | 胜负平、得分率、Wilson 95% 胜率区间、内部 Elo、独立报告 |
| 模型文件 | SHA-256 校验、后端隔离、最佳/最新/历史权重、可选 ONNX |
| 控制台 | 中文菜单、黄绿红蓝像素风状态、训练进度、近局奖励、状态查看 |

## 2. Windows 快速开始

建议环境：64 位 Python **3.12**、Node.js **20+**、Windows 10/11。CPU 版 PyTorch 就能训练；不需要大语言模型、API Key、云端游戏账户。

1. 解压整个工程到普通目录，例如 `D:\RedAlpha`。
2. 安装 Python 3.12（建议勾选 Add Python to PATH）和 Node.js 20 或更新版本。
3. 双击 `install_windows.cmd`，等待依赖与游戏桥接器构建完成。
4. 双击 `start_windows.cmd`，进入中文菜单。先选 1 或 2 自检。
5. 真实红警2训练选 **3**；教学算法训练选 **4**。

首次安装需要从 PyPI、PyTorch CPU 源、npm 下载依赖。压缩包不包含体积庞大的 Python 环境、node_modules 或任何游戏 MIX 文件。

命令行也可以直接运行：

```cmd
cd /d D:\RedAlpha\RED_ALPHA_V1_0
.venv\Scripts\python.exe -m redalpha doctor --backend toy
.venv\Scripts\python.exe -m redalpha menu
```

如 Python Launcher 只有其他 Python 版本，推荐补装 3.12；也可手工用 3.11/3.12 创建虚拟环境并按照 requirements.txt 安装。

## 3. Linux / Ubuntu 服务器

准备 Python 3.11 或 3.12、`python3-venv`、Node.js 20+，进入工程：

```bash
bash install_linux.sh
bash start_linux.sh
```

安装后以下示例用 `python -m redalpha ...` 简写；先激活虚拟环境：

```bash
source .venv/bin/activate
```

Windows CMD 则运行 `.venv\Scripts\activate.bat`。

小型 VPS 建议先使用 **1 个 worker、1 个 PyTorch 线程**，测量内存与步/秒再增加。8 核及充足内存的机器可从 2～4 个 worker 尝试。每个真实游戏 worker 启动独立 Node 游戏进程，CPU/内存、地图大小和单位数量共同决定吞吐；不承诺固定训练速度。

## 4. 连接真正的红警2游戏引擎

需要自行准备合法原版《红色警戒2》游戏资源目录。把 `--mix-dir` 指向拥有游戏资料的目录（通常包含 `ra2.mix` 等必要 MIX 文件），不要指向 launcher、快捷方式或单个 EXE。

先运行：

```cmd
python -m redalpha doctor --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map
```

Linux 示例：

```bash
python -m redalpha doctor --backend chrono --mix-dir /opt/games/ra2 --maps mp06t2.map
python -m redalpha maps --mix-dir /opt/games/ra2
```

`doctor` 会实际初始化游戏、检查初始基地车、通过游戏 API 发送展开指令并验证 tick 前进。只执行 `doctor --backend chrono` 不填写路径时，仅进行桥接器握手。
开始真实训练前还会预检训练及评估地图，避免因资料缺失在多个训练进程中同时报错。

游戏 API 的地图列表可能包含名义可用但本地资料缺失的地图；以该地图实际 reset 成功为准。V1.0 推荐使用可运行的双人陆战图，暂不推荐水战地图、任务战役或重度 Mod。

## 5. 开始真实强化学习

### 第一阶段：引导开局，学习中后期

建议先在一张验证过的陆地图上训练，然后加入第二、第三张地图。

```cmd
python -m redalpha train --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map --opening guided --opponent curriculum --steps 100000 --workers 2 --decision-seconds 4 --max-minutes 20 --bc-episodes 8 --checkpoint-every 5000 --eval-every 20000 --eval-matches 3 --run-dir runs/real01
```

**开局模式可选：**

- `guided`：除自主行动的 Supalosa 外，双方由相同的基础建设规则完成基地、电厂、矿场、兵营、战车工厂与至少两辆矿车；所需资源全部来自游戏本身。模型从完成开局或引导时限结束后开始学习。引导上限为 `min(opening_seconds, 对局总时限的一半)`，结果中记录双方是否成功完成。引导动作不计入 PPO 决策步数。
- `learn`：从开局基地车开始，由模型自己选择所有宏观动作。训练难度更高，建议在中后期学习和规则示范验证成熟后开启。

真实初训优先 guided，建议每局 16～30 **游戏分钟**；并非真实等待同等分钟，离线仿真不渲染画面。

`curriculum` 会在初期较多匹配 idle（静止对手）与 random（随机合法动作），再逐渐使用五类规则对手和历史模型。guided 中 idle 的含义是完成共同基础开局后不再主动决策。

`mixed` 直接使用多风格规则与历史模型，`rule:rush` 可以指定固定规则对手；也可以传入本人或可信来源生成的模型 ZIP 文件。训练与公开比赛不相连。

`--opponent supalosa` 仅支持离线 `chrono` 后端。这个对手较强，建议完成 `curriculum` 后再挑战。它不会自动加入 `mixed` 或 `curriculum`。使用 `guided` 时只有学习方接受开局引导，Supalosa 从对局开始就自主行动。训练评估可用 `--eval-opponents rule:rush,supalosa`，独立评估可用 `--opponents rule:rush,supalosa`。

对手代码来自 [Supalosa 及贡献者](https://github.com/Supalosa/supalosa-chronodivide-bot/tree/39b987b)，采用 MIT 许可，详见 `bridge/src/supalosa/LICENSE` 和 `NOTICE`。

### 第二阶段：多地图、多国家、自我对战

将已验证的地图用逗号分隔，如：

```cmd
python -m redalpha train --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map,mp02t2.map --eval-maps mp11t2.map --opening guided --steps 1000000 --workers 4 --bc-episodes 10 --checkpoint-every 20000 --eval-every 100000 --eval-matches 10 --run-dir runs/real_multi
```

注意：以上地图只是常用 ID 示例，请用自己资源先 doctor/试局。评估地图不能仅依赖引擎返回的目录列表。

### 第三阶段：加载样板配置和训练

复制 `config.example.toml` 为 `config.local.toml`，按中文注释修改。将 backend 设为 chrono，填写 mix_dir、maps，并推荐 opening="guided"。

```bash
python -m redalpha train-config --config config.local.toml
```

### 不安装红警资源时

```bash
python -m redalpha demo --backend toy --max-minutes 5
python -m redalpha train --backend toy --steps 10000 --workers 2 --max-minutes 8 --bc-episodes 4 --run-dir runs/toy01
```

TOY 模型与 CHRONO 模型有明确后端元数据；软件会拒绝直接跨后端加载，防止把简化仿真的成绩当成真实红警2成绩。

## 6. 训练暂停、继续、评估和录像

通过第二个终端发出安全暂停请求：

```bash
python -m redalpha status --run-dir runs/real01
python -m redalpha plot --run-dir runs/real01
python -m redalpha stop --run-dir runs/real01
```

训练器在下次训练回调检查暂停标记（如果正在独立评估，需先等待本次评估完成），写入最后的模型和状态；也可以使用 Ctrl+C 请求暂停。强制关闭窗口/断电时，请使用上一次已完整保存的 checkpoint。

继续训练（增加的步数，而不是训练总步数）：

```cmd
python -m redalpha train --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map --opening guided --resume runs/real01/latest.zip --run-dir runs/real01 --steps 100000 --workers 2 --bc-episodes 0
```

继续训练保持模型原有的网络、优化器和 gamma；原模型 batch_size 必须与新的 workers×n_steps 兼容。训练代码中的 num_timesteps 是采集的决策数，暂停时最后一批可能还没有被优化器完整消费。恢复会重建游戏，不恢复某一场未结束的仿真。

如需从本工程的实训初始权重继续，使用 `examples/chrono_seed/seed_best.zip` 和同名元数据：

```cmd
python -m redalpha train --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map --opening guided --decision-seconds 4 --max-minutes 16 --resume examples/chrono_seed/seed_best.zip --steps 100000 --workers 2 --n-steps 128 --batch-size 256 --bc-episodes 0 --run-dir runs/from_seed
```

随包种子在一个开发测试地图上短训得到，不是完成版强 AI。自带训练及留出评估报告请见 examples/chrono_seed。不要在两个终端同时让训练器写入同一个 runs 目录。

对指定模型独立评估：

```cmd
python -m redalpha benchmark --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map --opening guided --model runs/real01/best.zip --opponents rule:balanced,rule:rush,rule:economy,rule:defense,rule:tech --matches 20 --output runs/real01/final_benchmark.json
```

`--matches 20` 指**每个对手**20 局。真正评价强度应当保留未见地图、独立种子、不同国家组合，以及足够大的对局数量。训练期间小样本的 best 只是模型筛选工具。

保存真实对局录像：

```cmd
python -m redalpha match --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map --opening guided --model runs/real01/best.zip --opponents rule:rush --replay-dir runs/replays
```

真实引擎会产生 `.rpl`，可由兼容的 Chrono Divide 客户端打开；教学模式保存标记为 toy 的 JSON 轨迹，不是红警录像。

## 7. 模型联赛

```cmd
python -m redalpha league --backend chrono --mix-dir "D:\Games\Red Alert 2" --maps mp06t2.map --opening guided --players runs/real01/best.zip rule:balanced rule:rush rule:tech --matches 5 --output runs/league_report.json
```

每组选手在同一游戏配置下对战；评估交替传入游戏席位顺序。内部 Elo 初始 1000、K=24，仅是本场循环赛参考排名，不是任何公开战网排名。

## 8. 关键参数

| 参数 | 默认 | 含义 |
|---|---:|---|
| backend | toy（train 命令需明确指定） | 教学或真实引擎 |
| opening | learn | 完整学习/引导开局 |
| opening_seconds | 420 | 引导开局上限（游戏秒） |
| decision_seconds | 3.0 | 每个宏观决策的游戏秒数 |
| max_minutes | 20 | 每局最大游戏分钟数 |
| credits | 10000 | 双方同等起始资金 |
| faction / opponent_faction | random | allied / soviet / random |
| steps | 1000000 | PPO 总新增决策步数 |
| workers | 4 | 独立并行环境数量 |
| n_steps | 256 | 每环境 rollout 长度 |
| batch_size | 256 | 要整除 workers × n_steps |
| gamma | 0.995 | 回报折扣 |
| learning_rate | 0.0003 | PPO 学习率 |
| hidden | 256 | 双层策略/价值网络宽度 |
| epochs | 4 | PPO 优化轮数 |
| ent_coef | 0.015 | 探索熵系数 |
| shaping | 0.10 | 势函数奖励系数 |
| bc_episodes | 4 | 规则模仿对局数 |
| checkpoint_every | 20000 | 保存冻结权重间隔 |
| eval_every | 100000 | 独立评估间隔，0 关闭 |
| eval_matches | 2 | 每评估对手局数 |
| opponent | curriculum | 课程、固定或历史对手 |
| self_play | true | 允许冻结联赛；CLI --no-self-play 关闭 |
| device | cpu | cpu/cuda/auto |
| torch_threads | 1 | 每 Torch 进程线程数 |

SB3 通常以完整 rollout 为单位结束训练，因此实际采集步数可能略高于请求步数。

## 9. 学习原理

输入是 34 维固定顺序结构化向量，输出是 18 类离散游戏宏动作。合法性由游戏状态和生产队列动态确定。模型不能生成未解锁的单位、超出预算的生产请求或非法建筑摆放。原始合法动作列表始终保留 WAIT 作为可用操作。

规则模仿只使用有选择且实际接受的决策，采用加权交叉熵优化；胜局示范权重更高。MaskablePPO 随后在真实游戏轨迹上更新策略与价值网络。课程模式保存过去权重，并在每局开始时选择冻结模型，避免单一对手训练。

奖励采用 `r = r_game + shaping × (gamma × Phi(next) − Phi(current))`：

- 真正游戏胜利 +1、失败 -1、游戏平局 0。
- 超时作为 Gymnasium 截断，结果记平局，不根据资金或部队数量虚构获胜。
- Phi 使用己方资产、己方部队、矿车经济、已探索比例及己方基地稳定性，有界且真实终止后的 Phi 为 0。没有“每生产一个单位无限加分”或依据未侦察敌人状态的奖励。

模型不收到对手私有资金、未发现单位或完整游戏世界。观测依赖游戏的玩家可见性规则（红警2经典版 shroud 语义），地形采样和可能出生点属于地图静态布局，不代表对手实际出生点。对局胜负仅使用引擎终局结果。

## 10. 文件结构和模型管理

```
RED_ALPHA_V1_0/
  redalpha/               Python 模型、训练、规则、联赛、后端与 CLI
  bridge/                 TypeScript 红警2桥接，package-lock 固定依赖
  tests/                  Python 与真实引擎可选集成测试
  config.example.toml     中文参数模板
  examples/               训练验证实例（如果附带初训权重，不能视为完成版最强 AI）
  install_windows.cmd / start_windows.cmd
  install_linux.sh / start_linux.sh
  verify_windows.cmd / verify_linux.sh
  runs/                   使用时自动生成，你的本地训练档案
```

每个训练目录包括：

- `run.json`、`sessions.jsonl`：配置和续训记录。
- `status.json`、`episodes.jsonl`：训练状态和逐局结果。
- `imitation.json`：规则模仿曲线。
- `latest.zip` + `latest.meta.json`：最后一次完整保存。
- `best.zip` + `best.meta.json`：独立评估得分率最高的模型（关闭评估时无此项）。
- `league/snapshot_*.zip` + 对应元数据：冻结模型池。
- `evals/`：独立评估报告。

ZIP 模型与同名 .meta.json 必须成对复制；模型有 SHA-256 校验与 backend/schema 校验。SB3 ZIP 包含 Python 序列化对象，只加载自己的或完全可信的模型文件，不能将来源未知的 ZIP 当作安全模型。

可选 ONNX：

```bash
python -m pip install -r requirements-onnx.txt
python -m redalpha export-onnx --model runs/real01/best.zip --output runs/real01/policy.onnx
```

模型输入包括 `observation: float32[batch,34]` 与 `action_mask: bool[batch,18]`，输出合法动作的 logits 和确定性动作。ONNX 不包含原始游戏资源、引擎或游戏连接程序。
ONNX 的元数据为 `policy.onnx.meta.json`，不会覆盖同名 SB3 模型的 `policy.meta.json`。

## 11. 自检、已知限制、后续路线

```bash
bash verify_linux.sh
```

或 Windows 双击 `verify_windows.cmd`。没有游戏资料时，真实引擎集成单测会明确跳过；填写 `REDALPHA_TEST_MIX_DIR` 和 `REDALPHA_TEST_MAP` 后即可执行。

V1.0 的研究范围：经典红警2复刻引擎、本地 1v1、盟军（Americans）/苏军（Russians）、基础陆战宏观策略。尚未实现：

- 原版《尤里的复仇》EXE 注入或直接替换 `aimd.ini` 的模型接口。
- 完整海军、空军、超级武器、全部国家与复杂 Mod。
- CNN 地图张量、LSTM 长期记忆、独立单体微操模型以及多单位联合决策。
- 对真人的正式公开战网机器人、跨机器分布式训练服务。

Chrono Divide Game API 0.80.0 没有向该接口公开原生对局 PRNG seed；Python 的 seed 用于地图/国家/席位及规则策略抽样，真实引擎结果不能保证逐 tick 完全可复现。TOY 后端的同一 seed 给定同样动作可复现。

**模型强度由完整训练和独立评估决定**。短训初始权重不代表已击败 SmartAI 9999C 或人类高手，且两者不运行在同一个引擎上，无法凭本实验直接比较。

## 12. 上游依赖与资源

- Chrono Divide Game API 官方开发样例：https://github.com/chronodivide/game-api-playground
- npm 包：https://www.npmjs.com/package/@chronodivide/game-api
- Stable-Baselines3 Contrib MaskablePPO：https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html
- Gymnasium：https://gymnasium.farama.org/

工程未重新分发游戏引擎 npm 包、游戏原始文件或第三方测试地图。安装脚本从上游拉取程序依赖；用户需自备合法游戏资源。开发验证使用了 Supalosa Chrono Divide Bot 仓库提供的本地开发测试资料，其游戏文件和地图不包含在此工程中。
