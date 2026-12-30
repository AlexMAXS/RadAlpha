# RedAlpha V1.2.3 — Supalosa 强 AI 对手

基于 V1.2.2，新增 Chrono Divide 官方级 AI「Supalosa」作为对手（上游 MIT 协议，源码在 bridge/src/supalosa，含 LICENSE/NOTICE）。

## 用法（仅 chrono 真实引擎，toy 不支持）
训练：
python -m redalpha train --backend chrono --mix-dir "<RA2安装目录>" --maps mp06t2.map --opening guided --opponent supalosa --steps 100000 --workers 2 --run-dir runs/vs_supalosa

评估（可与规则对手混排）：
python -m redalpha benchmark --backend chrono --mix-dir "<RA2安装目录>" --maps mp06t2.map --opening guided --model runs/real01/best.zip --opponents rule:rush,supalosa --matches 10 --output runs/real01/vs_supalosa.json

## 说明
- Supalosa 每 tick 自主决策、自己开局；guided 模式只引导你的模型开局。
- 它明显强于自带 rule 对手，未放进 mixed/curriculum 课程池。建议模型先能稳定打赢 rule:balanced/rush 后，再用它陪练和做评估标杆。
- 仍需合法原版 RA2 资源（ra2.mix/language.mix/multi.mix），本包不含任何游戏资源。
- 已验证：bridge 构建（game-api 0.80）+ 桥接测试 3/3；开发冒烟（上游测试数据，非正式训练）中盟军/苏军 Supalosa 均能自主建电厂、矿场、出兵并击败未训练模型，胜负判定正确。
