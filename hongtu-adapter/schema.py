from enum import IntEnum
class Action(IntEnum):
    WAIT = 0
    DEPLOY = 1
    POWER = 2
    REFINERY = 3
    BARRACKS = 4
    FACTORY = 5
    RADAR = 6
    TECH = 7
    DEFENSE = 8
    MINER = 9
    INFANTRY = 10
    TANK = 11
    AA = 12
    SCOUT = 13
    GUARD = 14
    ADVANCE = 15
    RETREAT = 16
    REPAIR = 17
    FOCUS_ARMY = 18
    BREAK_YARD = 19
    BREAK_FACTORY = 20
    BREAK_POWER = 21
    BREAK_REFINERY = 22
    RAID_MINER = 23
    HALF_PUSH = 24
    SPLIT_RAID = 25
    INTERCEPT = 26
    SAVE_MINER = 27
    RECALL_HALF = 28
    PULL_WOUNDED = 29


ACTION_LABELS = (
    "保持计划",
    "展开基地车",
    "建设电厂",
    "建设矿场",
    "建设兵营",
    "建设战车工厂",
    "建设雷达",
    "建设科技中心",
    "建设防御设施",
    "生产矿车",
    "训练步兵",
    "生产主战坦克",
    "生产对空单位",
    "侦察未知区域",
    "集结守卫基地",
    "推进游戏部队",
    "撤回游戏部队",
    "维修基地建筑",
    "集火主力",
    "攻建造厂",
    "攻战车厂",
    "攻电厂",
    "攻矿场",
    "袭矿车",
    "半队推进",
    "双线袭矿",
    "拦截",
    "救矿车",
    "召回半队",
    "撤伤兵",
)
N_ACTIONS = len(Action)

# 只包含己方数据，以及由游戏可见性接口返回的敌方信息。
# 顺序、缩放和 ID 是模型协议；不能悄悄改动后继续加载旧模型。
FEATURES: tuple[tuple[str, float], ...] = (
    ("cash", 30000),
    ("power", 500),
    ("mcv", 2),
    ("base", 2),
    ("power_plants", 8),
    ("refineries", 6),
    ("miners", 12),
    ("barracks", 5),
    ("factories", 5),
    ("radar", 2),
    ("tech", 2),
    ("defenses", 12),
    ("infantry", 40),
    ("tanks", 30),
    ("aa", 20),
    ("army", 60),
    ("asset_value", 60000),
    ("base_health", 1),
    ("enemy_infantry", 40),
    ("enemy_tanks", 30),
    ("enemy_air", 20),
    ("enemy_structures", 30),
    ("enemy_value", 60000),
    ("visible_enemy", 1),
    ("danger", 1),
    ("intel_age", 120),
    ("build_busy", 1),
    ("infantry_busy", 1),
    ("vehicle_busy", 1),
    ("exploration", 1),
    ("time_s", 1800),
    ("faction", 1),
    ("own_combat_value", 40000),
    ("unit_health", 1),
)
GRID_SCALES = (12000, 12000, 6000, 6000, 12, 12, 6, 6, 3, 3, 1, 1) * 16
FRAME_FEATURES = 226
HISTORY = 4
POLICY_FEATURES = FRAME_FEATURES * HISTORY
N_FEATURES = POLICY_FEATURES
