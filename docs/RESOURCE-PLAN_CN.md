# RedAlpha 红警2资源准备清单

日期：2026-12-27

## 你上传的包缺什么
RedAlpha V1.2.2 本身不含 EA 原版游戏资源。正式 Chrono Divide 训练至少需要同一原版 RA2 v1.006 安装目录里的：
- ra2.mix（>1 MB 门禁）
- language.mix（>128 KB 门禁）
- multi.mix（>128 KB 门禁）
- 以及引擎所需的其它原版 MIX / 地图 / 规则文件（直接指向完整安装目录最稳）

注意：这是经典版《红色警戒2》，不是《尤里的复仇》单独目录；Steam 版同时含两者时，要选 RA2 本体目录。

## 已核查
- 2026-12-27 检查你的本地 PC 常见位置（Steam / EA Games / Origin Games / D:\Games / D:\SteamLibrary / D:\RedAlpha / C:\Games）：未找到 ra2.mix 等文件；Steam 目录也不存在。
- Steam 官方页：Command & Conquer Red Alert 2 and Yuri's Revenge（App 2229850），通过 The Ultimate Collection 捆绑包购买，美区页当时显示 65% off，$19.88 -> $6.96；支持繁体中文界面/字幕。你的账号区域价格以 Steam 结账页为准。
- EA Play 也是官方入口（当时 $5.99/月起），但订阅到期后使用权会变；长期训练优先买断捆绑包。

## 拿到资源后
1. 在 PC 上安装 Steam 版 RA2（或 EA App 的 Ultimate Collection 里的 RA2）。
2. 运行同目录的 find-ra2-mix.ps1，或让我远程在 PC 上定位 MIX 目录。
3. 把 RedAlpha 解压到例如 D:\RedAlpha，运行 install_windows.cmd。
4. 先做 doctor 预检（地图先用 mp06t2.map，失败再换图）：
   .venv\Scripts\python.exe -m redalpha doctor --backend chrono --mix-dir "<RA2安装目录>" --maps mp06t2.map
5. doctor 通过后再开小步训练验证吞吐，不要直接上百万步。

## 没资源时能先做的
- RedAlpha 自带 TOY 教学后端 + chrono_seed 种子模型，可以先验 GUI / 训练流程，但成绩不能当真实 RA2 成绩。
- OpenRA 的红警1是 EA 免费ware 资源，但与 RedAlpha 的 RA2/Chrono Divide 不兼容，不能替代。

## 网上合法资源（2026-12-27 核查）
- Steam RA2+Yuri（App 2229850，Ultimate Collection 捆绑）：原版 MIX 的合法来源。
- Chrono Divide Game API（npm @chronodivide/game-api 0.80.0）：无头引擎，仍需原版 MIX。
- Supalosa Chrono Divide Bot（GitHub Supalosa/supalosa-chronodivide-bot）：已集成进 Chrono Divide 的规则 AI，可作对手/教师示范。
- Sasha-Cui fork（GitHub sasha-cui/supalosa-chronodivide-bot）：更强的实验分支，带 benchmark/driver，可作强对手评估。
- C&C Labs RA2 Maps：196 张社区地图，扩充训练地图池（注意区分 RA2 与 Yuri 地图，Chrono Divide 只吃经典版）。
- OpenRA-RL（PyPI openra-rl）：红警1免费资源 + Gymnasium 环境，可零成本先练 RL 流程，但与 RedAlpha RA2 不兼容。

## ra2web 网页版实测（2026-12-27）
- game.ra2web.com v0.87.3：免登录、免手动导入资源，自动下载缓存约245MB即可开单机遭遇战；180+地图；AI槽位：弱智/简单/简单海陆/老牧师。
- 速度上限6（实时档），无超实时/无头快进；Player1固定人类，无观察者纯AI对AI；无自定义AI导入入口（MOD SDK不支持ai.ini）。
- 结论：适合对练/录像采集/实战检验，不适合RL训练吞吐。社区 jev-helper 扩展基于 window.werhd 玩家API做AI托管+决策日志导出，可作网页端数据采集/模型接入路线（新版王二火大）。
- 不提取网站下发的游戏资源用于本地训练。
