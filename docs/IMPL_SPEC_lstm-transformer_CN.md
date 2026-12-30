# RedAlpha LSTM+Transformer MVP 实施规格（Alex 审查定稿，Codex 按此实施）

设计依据：`~/workspace/redalpha/DESIGN_lstm-transformer_CN.md`（收敛方案）。
代码目录：`~/workspace/redalpha/RedAlpha_V1_2_2/`，venv：`~/workspace/redalpha/.venv/bin/python`。
约束：不部署、不正式训练（toy 冒烟除外）、不改 sb3-contrib 源码、不改旧 MLP 行为/旧模型加载。

## 现有实现要点（已核实）
- 观测 904=226x4，最新帧为最后 226 维；动作 30，掩码 WAIT 必合法。
- 旧策略：sb3-contrib MaskablePPO MlpPolicy，net_arch pi/vf 各 [512,512]，Tanh；
  参数名 `mlp_extractor.policy_net.{0,2}`、`mlp_extractor.value_net.{0,2}`、`action_net`、`value_net`(头)。
- `policy.py`: SCHEMA_ID=redalpha-v2.0-226x4-30，read_meta 严格校验，save_model/load_model/get_actor/ModelActor/OpponentPool。
- `trainer.py`: TrainConfig/AblationConfig（dataclass frozen），build() 建 MaskablePPO，TrainingCallback 存 latest/league snapshot/评估，resume_model。
- `env.py`: RedAlphaEnv，history deque 4 帧；reset 时 pool.choose 对手（未调用 opponent.reset()）。
- grid 通道（每 zone 12 维，16 zone，offset 34）：0 own地面战力 1 enemy地面战力 2 own空军 3 enemy空军
  4 own建筑数 5 enemy建筑数 6 own矿车 7 enemy矿车 8 own矿场 9 enemy矿场 10 矿 11 可见比例。
  zone=row*4+col（row=y 分段，col=x 分段）。FEATURES 索引：enemy_infantry=18, enemy_tanks=19, enemy_air=20（缩放 40/30/20）。

## 新模块 redalpha/recurrent.py

### 常量与配置
- `SCHEMA_RECURRENT = "redalpha-v2.1-226x4-30-recurrent"`，`STATE_VERSION = 1`。
- `@dataclass(frozen=True) MemoryConfig`: frame_features=226, hidden=512（旧塔宽）, memory_dim=128,
  window=64 (K), heads=4, ffn_dim=256, transformer=True, aux=True。
  校验：memory_dim % heads == 0，window>=1。

### MemoryState（dataclass，tensor 字段）
- h, c: (B, memory_dim)；hist: (B, K, memory_dim) 已编码帧（时间序，左对齐填充）；hist_len: (B,) long 有效长度。
- 方法：`zeros(batch, device, dtype)` 类方法（在 policy 内构造亦可），`detach()`，`reset_mask(mask)` 原地清零对应行（h/c/hist/hist_len）。
- 状态只在父进程/Actor 内持有，不进观测。

### HybridExtractor(nn.Module) —— 并联残差记忆支路
结构（严格按设计）：
- 旧塔：pi_tower / vf_tower 各 Sequential(Linear(904,hidden), Tanh, Linear(hidden,hidden), Tanh)。
- encoder: Linear(226,memory_dim) + LayerNorm + SiLU。
- lstm: nn.LSTMCell(memory_dim, memory_dim)（单步与序列共用，手动循环以支持 episode 重置）。
- Transformer（transformer=True 时）：单层 4 头，d=memory_dim，FFN 256；
  q/k/v/o 各 Linear(memory_dim,memory_dim)；相对位置偏置 rel_bias: Parameter(heads, window) 零初始化，
  按距离 d=query_pos-key_pos（0..K-1）加到注意力 logits；因果掩码 + episode 掩码 + padding 掩码；
  Query 由 (当前帧编码 + LSTM h) 形成：q_in = enc_t + h_t（LSTM 状态只参与形成 Query）；
  注意力输出残差+LayerNorm，FFN(Linear-SiLU-Linear) 残差+LayerNorm。
- 门控融合：gate = sigmoid(Linear(2*memory_dim, memory_dim))，权重小初始化、bias 0（初始≈0.5）；
  mem = LayerNorm(gate*lstm_h + (1-gate)*trans_out)。transformer=False 时 mem = LayerNorm(lstm_h)（不建 transformer/gate 参数）。
- 残差投影：res_pi / res_vf 各 Linear(memory_dim, hidden)，weight 与 bias **零初始化**。
- latent_pi = pi_tower(obs904) + res_pi(mem)；latent_vf = vf_tower(obs904) + res_vf(mem)。
- 辅助头（aux=True）：aux_region Linear(memory_dim,4)；aux_unit Linear(memory_dim,9)（3 兵种 x 3 档）。
- 方法：
  - `encode_frame(frame226) -> (B,memory_dim)`
  - `step(obs904, state, episode_starts=None) -> (latent_pi, latent_vf, mem, new_state)`：
    episode_starts (B,) bool 为 True 的行先清状态再处理本帧；编码最新 226；LSTMCell 一步；
    hist 追加编码（满 K 时左移）；Transformer 对 hist（含当前）做单 query 注意力。
  - `sequence(obs_seq, episode_starts, prefix_frames=None, prefix_starts=None, warmup=16) -> dict`：
    obs_seq (B,T,904) 有效段；prefix_frames (B,P,226) 有效段之前的历史帧（P<=K-1+warmup 均可，
    内部取最后 K-1 帧作注意力前缀、最后 warmup 帧作 LSTM 预热）；
    prefix_starts (B,P) bool 表示该帧为新局首帧。
    语义：
    * 前缀编码带梯度（注意力 K/V 梯度可反传到 encoder）；
    * LSTM 预热：用 detach 的前缀编码无梯度跑最后 warmup 帧（遇 episode_start 清零），
      得到的 h/c detach 后作为有效段起点；有效段内 LSTM 正常反传（BPTT=T）；
      注意：若有效段首帧 episode_starts=True，则 h/c 清零且注意力不得看前缀。
    * 有效段每步：episode_start 清 h/c 且注意力历史截断（只看本局内帧）；
      注意力 keys = 前缀编码（同局部分）+ 有效段截至当前帧编码，窗口 K，相对距离偏置。
    * 返回 latent_pi/vf (B,T,hidden)、mem (B,T,memory_dim)、final_state（供重建）。
    实现可向量化注意力（B,T,Kmax）掩码矩阵；LSTM 手动循环 T 步。
  - `state_from_history(frames_list, starts_list) -> MemoryState`：每 env 一串 226 帧（可不等长），
    无梯度重放得到 h/c 与 hist（最后 K 帧编码）；空历史给零状态。用于更新后重建与 Actor 预热。
  - `param_counts() -> dict`：old_tower / memory_inference / aux / total_inference / total_training。
    memory_inference 不含辅助头；旧塔含 pi/vf 塔+action/value 头在 policy 层统计时另算（见下）。

### HybridPolicy(MaskableActorCriticPolicy)
- 构造参数新增 memory_config: MemoryConfig | dict（policy_kwargs 传入，SB3 save/load 可 pickle）。
- 覆盖 _build：features_extractor=FlattenExtractor（恒等），mlp_extractor 换成 HybridExtractor，
  action_net Linear(hidden,30)，value_net Linear(hidden,1)，optimizer Adam 按参数组建（见分组 LR），
  distribution 类沿用父类（MaskedCategorical）。
- 参数组命名（optimizer param_groups 带 "name" 键）：old_pi（pi_tower+action_net）、old_vf（vf_tower+value_net头）、
  residual（res_pi/res_vf）、memory（encoder/lstm/transformer/gate/fusion norm）、aux（辅助头）。
  初始 lr：old_pi/old_vf=0（冻结期由算法按步数调，见下；若 freeze=0 算法会立刻设值）、
  residual=5e-4、memory=3e-4、aux=3e-4。weight_decay=0，eps=1e-5（SB3 默认）。
- 状态接口：
  - `initial_state(batch) -> MemoryState`
  - `forward(obs, deterministic=False, action_masks=None, state=None, episode_starts=None)`
    -> (actions, values, log_prob, new_state)；state=None 时用内部状态 `self._state`（单 env 批量自动适配），并回写。
  - `get_distribution(obs, action_masks=None, state=None, episode_starts=None)` -> (dist, new_state, mem)；
    注意父类签名兼容：旧代码 imitation 只用于 MLP，不必兼容其 1 返回值，但 docstring 注明。
  - `evaluate_actions_sequence(obs_seq, actions, action_masks, episode_starts, prefix_frames, prefix_starts, warmup)`
    -> dict(values, log_prob, entropy, mem, aux_region_logits, aux_unit_logits)；掩码分布 log_prob/entropy。
  - `predict_values(obs, state=None, episode_starts=None)` -> (values, new_state)
  - `_predict(obs, deterministic=False, action_masks=None)`：用内部状态单步（供 SB3 predict 路径与 ModelActor）。
  - `reset_state(batch=1)` 清内部状态。
  - `logits_values(obs, state, episode_starts)` 辅助：返回 (logits, value, new_state) 供迁移等价验证。
- 掩码：分布构造必须传 action_masks（父类 MaskableActorCriticPolicy.get_distribution 逻辑复用或等价实现）；
  非法动作概率为 0。

### 辅助标签（纯 numpy，可单测）
- `frame_evidence(frame226) -> dict`：region_evidence (4,) 每象限敌建筑+矿场计数（grid ch5+ch9 按 zone 聚合象限），
  unit_counts (3,) = [enemy_infantry*40, enemy_tanks*30, enemy_air*20]。
- `aux_labels(frames, episode_starts) -> (region_label, region_valid, unit_label, unit_valid)`：
  frames (T,226) 单 env 时间序（含历史前缀+rollout 帧，标签对每个 t 计算）；
  规则：
  * 证据帧 s 须满足 5 <= t-s <= 50（失视窗口），且 s..t 同一局（中间无 episode_start，t 本身若为新局首帧则无效）；
  * region：取窗口内最近一个有敌建筑/矿场证据的帧 s，label=证据最大象限（并列则无效/歧义跳过）；
    若当前 904 暴露帧 t-3..t 任一帧有敌建筑/矿场证据 -> 无效（答案已暴露）；
  * unit：每兵种独立：取窗口内最近一个 count>0 的帧 s，label=分档
    （步兵 0/1-5/6+，坦克 0/1-3/4+，空军 0/1-2/3+；有证据时 label 为 1 或 2 档）；
    若 t-3..t 任一帧该兵种 count>0 -> 该兵种无效；
  * 无证据 -> 无效。label 无效处置 -1。
- `aux_loss(mem, region_logits, unit_logits, region_label, region_valid, unit_label, unit_valid) -> (loss, metrics)`：
  L_mem = 0.5*CE_region(有效样本) + 0.5*mean_b CE_unit_b；无有效样本项为 0（保持梯度图连通，用 logits.sum()*0 兜底）。

### SequenceRolloutBuffer
- 构造：n_steps, n_envs, obs_shape(904,), action_dim=30, gamma, gae_lambda, device, bptt=64, warmup=16, window=64。
- 存储：observations (n_steps,n_envs,904) f32、actions、rewards、episode_starts bool、values、log_probs、
  action_masks (n_steps,n_envs,30) bool、advantages、returns。
- `set_prefix(prefix_frames_list, prefix_starts_list)`：rollout 开始时快照每 env 历史（list of (P_i,226) 与 (P_i,) bool），
  内部 pad 到 P=max(len)（左 pad，pad 帧 episode_start 标记为 True 且另存 prefix_len 供掩码；简化：左 pad 帧
  用零帧且 starts=True，并保证注意力/LSTM 不跨 pad——实现时以 prefix_len 截断每 env 实际长度，pad 到统一 P 后
  在 sequence() 中用 prefix_lens 掩码。若 sequence() 不支持 lens，则 buffer 按 env 分组或统一截取最后 P 帧且
  要求调用方提供等长前缀（算法侧维护等长 deque：每 env 固定保留最近 63+16 帧，不足时以“局首帧重复+start标记”填充？
  不允许伪造帧。定案：sequence() 接受 prefix_lens (B,) long，掩码处理 pad。）
- `add(...)`、`compute_returns_and_advantage(last_values, dones)`：标准 GAE（与 SB3 公式一致），
  episode_starts[t] 表示 t 为新局首帧；dones 为 rollout 末步之后是否结束。
- `finalize_aux()`：用 prefix+rollout 帧为每 (t,env) 计算 aux 标签并存储。
- `get(batch_size_tokens, rng) -> generator[dict]`：每 epoch 随机 offset in [0,bptt)；
  切片起点 range(-offset, n_steps, bptt)；每 env 每片为一条序列（valid 长度<=bptt，左/右 pad 到 bptt，
  valid_mask 标记）；序列张量：obs (S,bptt,904)、actions、masks、episode_starts、advantages、returns、
  old_log_probs、old_values、valid_mask、aux 标签、prefix_frames (S,P,226)、prefix_starts、prefix_lens
  （prefix = 该片起点之前最多 window-1+warmup 帧，来自快照前缀+rollout 帧拼接）。
  按 batch_size_tokens/bptt 条序列组 batch（不足整批的尾批保留，token 数可少于 batch_size）；
  序列顺序每 epoch shuffle。advantages 不做全 buffer 归一化（SB3 在 train 内按 batch 归一化，沿用）。
- 内存：不存 K/V 缓存，只存原始帧。

### MaskedRecurrentPPO(MaskablePPO)
- 类属性 policy_aliases = {"HybridPolicy": HybridPolicy}（SB3 用 policy 类直接传亦可）。
- 构造新增参数：memory_config（dict/MemoryConfig）、bptt=64、warmup=16、aux_memory_coef=0.05、
  aux_decay_steps=500_000、freeze_tower_steps=50_000；其余 PPO 参数透传父类
  （gamma=0.999, gae_lambda=0.98, ent_coef=0.008, target_kl=0.02, clip_range=0.2, max_grad_norm=0.5,
  vf_coef=0.5, n_epochs=3, batch_size=1024 为调用方默认，类默认亦设此值）。
- `_setup_model`：policy=HybridPolicy，rollout_buffer=SequenceRolloutBuffer；
  父进程状态 `self._mem_state`（n_envs 批量）、历史 deque 每 env maxlen=256 存 (frame226, episode_start)。
- `collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)`：仿 MaskablePPO/OnPolicyAlgorithm 实现：
  * 开始时：用历史 deque 经 policy.state_from_history 重建 _mem_state（新参数重建，防漂移）；
    buffer.set_prefix(每 env 最近 window-1+warmup 帧)；
  * 每步：policy.forward(obs, action_masks=env.action_masks(), state, episode_starts) 采样；
    env.step；记录 masks（动作前掩码）；episode_starts 下一步 = dones；
    历史 deque 追加本步观测最新帧（episode_start 标记为本步是否新局首帧）；
    callback.on_step 语义与 SB3 一致（locals 含 infos/dones 等，TrainingCallback 依赖）；
  * 末步价值：predict_values(last_obs, state, episode_starts=dones)；GAE；
  * 非法动作计数：采样动作必须在掩码内，断言/统计 `self._illegal_actions`。
  * 注意 VecEnv autoreset：done 时返回的 obs 已是新局首帧，episode_starts=True 处理。
- `train()`：序列版 PPO 更新：
  * 分组 LR 按 self.num_timesteps 设置（见下）；
  * 每 epoch buffer.get(batch_size)；evaluate_actions_sequence；ratio/clip/value clip（SB3 同公式）、
    entropy、aux 损失（系数按衰减表）、总损失反传、grad clip 0.5、optimizer step；
  * target_kl 早停（approx_kl > 1.5*target_kl 时停，SB3 语义）；
  * 状态陈旧审计：首 epoch 收集 sequence log_prob 与 old_log_probs 在 valid token 上的
    mean_abs/p95/p99/clip 判断改变比例，存 `self.audit_metrics` 并 logger.record("audit/...")；
  * logger 记录常规 PPO 指标 + aux 损失/有效样本数 + 分组 lr。
- 分组 LR 规则（函数 `group_lrs(num_timesteps, freeze_tower_steps)` 纯函数可测）：
  * t < freeze：old_pi=0, old_vf=0；freeze<=t<freeze+50_000：old_pi=1e-5, old_vf=2.5e-5；
    t>=freeze+50_000：old_pi=2.5e-5, old_vf=5e-5。freeze=0 时直接进入第二档起步？定案：freeze=0 表示不冻结，
    old_pi=2.5e-5, old_vf=5e-5 全程（迁移后微调场景）。
  * residual：5e-4 线性衰减到 1e-4（跨度 200_000 步，之后 1e-4）；
    memory/aux：3e-4 线性衰减到 1e-4（同跨度）；gate 在 memory 组内（设计 2e-4->1e-4，MVP 并入 memory 组，注明）。
- aux 系数衰减（纯函数 `aux_coef_at(t, base, decay_steps)`）：t<decay/3: base；<2decay/3: base*0.6；
  <decay: base*0.3；之后 base*0.1。base=0.05 时即 0.05/0.03/0.015/0.005。
- `predict(observation, state=None, episode_start=None, deterministic=False, action_masks=None)`：
  state=None 用内部状态（单 env）；返回 (action, new_state)；与 ModelActor 兼容路径见 policy.py 改造。
- `reset_state()`：清内部状态与历史 deque。
- save/load：SB3 机制；policy_kwargs 含 memory_config dict；算法超参（bptt 等）作为属性被 SB3 保存
  （_saveable / __dict__ 机制确认：SB3 保存除 policy/env/buffer 外的属性；rollout_buffer 不保存需在
  _excluded_save_params 中排除自定义 buffer 与 _mem_state/历史 deque）。

## policy.py 改造
- read_meta：接受 SCHEMA_ID+MaskablePPO（旧）或 SCHEMA_RECURRENT+MaskedRecurrentPPO（新）；
  新 meta 额外校验 arch 字段：arch="recurrent", memory_dim, window, transformer, state_version；
  PROTOCOL_META 维度校验两类都做。旧模型 meta 无 arch 字段视为 mlp。
- save_model：按模型类型写 schema/algorithm/arch 字段（recurrent 时从 model.memory_config 取）；
  签名不变。注意 extra 与 PROTOCOL_META 合并顺序保持。
- load_model：按 meta.algorithm 分发 MaskablePPO / MaskedRecurrentPPO；空间/gamma 校验不变；
  rollout_overrides 同样适用。
- ModelActor：reset() 时若 model 有 reset_state 则调用；act() 若模型为 recurrent 且 search/strategy 开启
  -> raise ValueError("记忆架构首轮不支持 thinking/search")；否则走 model.predict（内部状态推进）。
- OpponentPool._snapshots：只接受旧架构快照作对手（meta arch 缺失或 mlp），recurrent 快照跳过并计入 skipped
  （设计：子进程不加载新架构）。get_actor 对 recurrent 模型仍可作主控 Actor（benchmark 主控）。

## env.py 改造（最小）
- reset 时对手选定后调用 `opponent.reset()`（若存在且可调用；RulePolicy/SwitchingPolicy 无 reset 时跳过；
  检查 rules.py 是否有 reset，有则确认语义无害）。目的：有状态对手跨局清状态，防污染。

## migrate.py（新）+ CLI
- `migrate_model(src, dst, backend, transformer=True, memory_dim=128, window=64, verify_obs=4096, seed=0) -> dict`：
  load 旧模型（read_meta 校验 backend）；建 MaskedRecurrentPPO（stub env 同空间，hidden 取旧 net_arch pi[0]，
  校验 pi/vf 塔宽一致且两层）；拷贝 pi/vf 塔、action/value 头权重；断言残差为零；
  等价验证：随机 obs（N(0,0.5) clip[-1,1]，seed 固定）+ 随机历史状态（先喂 20 步随机帧建状态）下
  旧 logits/value vs 新 logits/value 最大差、argmax 一致率；差>1e-5 报错不保存；
  num_timesteps 继承旧模型；save_model 写新 meta（extra: migrated_from sha256/steps）；
  返回报告 dict（参数量、max diff、argmax 一致率、dst 路径）。
- stub env：recurrent.py 内 `_SpacesEnv(gym.Env)` 仅提供 spaces，reset/step 抛错或返回零（构造算法用）。
- CLI 子命令 `migrate-recurrent --model latest.zip --output new.zip --backend chrono --transformer on|off`，
  打印报告 JSON。

## trainer.py 改造
- AblationConfig 新增字段：arch="mlp"（mlp|recurrent）、transformer=True、freeze_tower_steps=50_000、
  aux_memory_coef=0.05、memory_dim=128、window=64、bptt=64、warmup=16、init_from=""。
  validate：arch 合法；recurrent 时 bptt>=8、warmup>=0、window>=2、memory_dim%4==0、aux>=0、freeze>=0；
  init_from 与 resume 互斥；init_from 仅 recurrent。
- build()：arch=recurrent 时建 MaskedRecurrentPPO（或 resume/init_from 加载）：
  * resume：load_model 分发（meta 须为 recurrent，否则报错提示用 --init-from 迁移）；
  * init_from：migrate_model 到 run_dir/init_migrated.zip 后 load（env=vec），num_timesteps 继承，
    训练步数语义：learn(total_timesteps=steps, reset_num_timesteps=False)；
  * 全新 recurrent：直接构造（随机旧塔，残差零）。
  * recurrent 时跳过 imitation（打印说明，序列 BC 延后），bc_episodes 不生效。
- TrainingCallback.checkpoint：recurrent 模型只存 latest/best，不发布 league snapshot（打印一次说明）；
  metadata 增加 arch 等（train_config 已含）。
- resume_model：recurrent 时 learning_rate 覆盖不适用（分组 LR），忽略并提示；其余覆盖同旧。
- 旧 MLP 路径行为完全不变。

## cli.py 改造
- training_arguments 新增：--arch {mlp,recurrent} 默认 mlp、--transformer {on,off} 默认 on、
  --freeze-tower-steps int 默认 50000、--aux-memory-coef float 默认 0.05、--memory-dim int 默认 128、
  --window int 默认 64、--bptt int 默认 64、--warmup int 默认 16、--init-from 默认 ""。
- train_spec_from_args：transformer on/off -> bool；arch=recurrent 且用户未显式给的
  epochs/batch-size/ent-coef/gae-lambda/target-kl 用设计默认（3/1024/0.008/0.98/0.02）；
  显式判定用 resume_keys（RESUME_FIELDS 含 epochs/batch_size/ent_coef/gae_lambda/target_kl）。
  注意 AblationConfig 字段与 argparse dest 对应关系（train_spec_from_args 按 fields 取值，
  transformer 字段名与 dest 同名但值为 str，需转换；no_self_play 已有特例处理模式）。
- 新增子命令 migrate-recurrent、probe-memory（见下）。

## probe.py（新）+ CLI probe-memory
- 合成探针：生成 episodes 条合成帧序：背景小噪声帧；t=0..2 在随机象限放敌建筑证据（grid ch5）；
  之后无证据；gap_steps=20（60 秒）后查询 mem；用冻结记忆（--model 给定时 load recurrent 模型，
  否则新建随机 HybridExtractor）提取 mem，线性探针（logistic 回归，torch 实现）train/test 按局切分
  （70/30），报告 test 四象限准确率；同时报告：随机基线 25%、打乱历史对照（证据象限与查询错配）、
  若模型有 aux 头则 aux 头直接准确率。输出 JSON dict，CLI 打印。
- 函数 `run_probe(model_path=None, backend="toy", episodes=400, gap_steps=20, seed=0, transformer=True) -> dict`。

## 测试 tests/test_recurrent.py（unittest 风格与现有套件一致）
至少覆盖：
1. 迁移等价：随机旧 MaskablePPO（hidden 512 小步数或直接构造）-> migrate -> logits/V 差<=1e-5、argmax 100%；
   带随机历史状态时仍等价（零残差）。
2. 单步/序列前向等价：同参数、同帧序，step 逐个 vs sequence（无前缀、warmup=0）logits/V/mem 差<=1e-5，
   transformer on 与 off 各一。
3. 状态重置/跨局污染 0：喂 A 局历史后 episode_start 新局，输出与全新状态喂同帧一致（差<=1e-6）；
   批量中一行重置不影响其他行。
4. 掩码：非法动作概率 0、采样动作全合法、evaluate log_prob 有限。
5. BPTT 梯度：sequence 反传后 encoder/lstm/transformer/residual 均有非零梯度；
   warmup 前缀帧对 LSTM 路径无梯度但注意力 K/V 路径有梯度（构造 transformer on 检验 encoder 梯度来源：
   至少断言前缀帧输入 requires_grad 时 grad 非零）。
6. aux 标签：构造帧序验证区域/兵种标签、暴露排除、歧义跳过、跨局无效。
7. buffer：GAE 与手算一致；get 切片覆盖全部 token（valid_mask 并集）、prefix 正确拼接、offset 随机。
8. MaskedRecurrentPPO toy 冒烟：DummyVecEnv 2 env、n_steps=64、batch=128、learn 256 步，
   参数变化、非法动作 0、audit_metrics 存在、save/load 后 predict 一致、meta arch 字段正确。
9. 分组 LR/aux 衰减纯函数边界。
10. 旧模型加载不变：旧 save/load/read_meta 仍过（现有套件覆盖，另加 recurrent meta 被旧校验拒绝的反例：
    篡改 arch 字段报错）。
11. probe 冒烟：episodes=80 快速跑通，输出含 accuracy 字段且在 [0,1]。
12. CLI 参数解析：--arch recurrent 默认值注入（epochs=3 等）、--transformer off。

## 文档
- 新增 README_recurrent_CN.md：架构、迁移命令、R1/H1 训练命令示例（500k 步、16 workers、init-from latest）、
  探针命令、未验证项（chrono 真机吞吐/显存、ONNX、thinking、联赛新架构对手）。
- 不改现有 README。

## 验收
- `cd RedAlpha_V1_2_2 && ~/workspace/redalpha/.venv/bin/python -m pytest tests/ -q`
  基线 51 passed 3 skipped 不回归，新测试全过。
- toy 冒烟脚本实际跑一遍（训练入口 --arch recurrent 小步数）并报告。
- 参数量：旧 1,467,935；新推理约 193 万（以实测为准）；训练含 aux <=200 万。
