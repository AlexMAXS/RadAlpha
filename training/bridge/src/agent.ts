import {
    Bot,
    PlayerApi,
    GameApi,
    UnitData,
    TechnoRules,
    Tile,
    ObjectType,
    OrderType,
    QueueType,
    QueueStatus,
    QueueData,
    FactoryType,
    SpeedType,
} from "@chronodivide/game-api";
import { ACTION_COUNT, COUNTRY, Faction, Macro, PlayerSnapshot } from "./schema.js";

// Original RA2 rule IDs are resolved through the engine's own available-production API.
// No custom unit stats, resource bonuses, memory reads or hidden opponent information.
const NAMES: Record<Faction, Partial<Record<Macro, string[]>>> = {
    allied: {
        [Macro.POWER]: ["GAPOWR"],
        [Macro.REFINERY]: ["GAREFN"],
        [Macro.BARRACKS]: ["GAPILE"],
        [Macro.FACTORY]: ["GAWEAP"],
        [Macro.RADAR]: ["GAAIRC"],
        [Macro.TECH]: ["GATECH"],
        [Macro.DEFENSE]: ["GAPILL", "NASAM"],
        [Macro.MINER]: ["CMIN"],
        [Macro.INFANTRY]: ["E1"],
        [Macro.TANK]: ["MTNK"],
        [Macro.AA]: ["FV"],
    },
    soviet: {
        [Macro.POWER]: ["NAPOWR", "NANRCT"],
        [Macro.REFINERY]: ["NAREFN"],
        [Macro.BARRACKS]: ["NAHAND"],
        [Macro.FACTORY]: ["NAWEAP"],
        [Macro.RADAR]: ["NARADR"],
        [Macro.TECH]: ["NATECH"],
        [Macro.DEFENSE]: ["NALASR", "NAFLAK"],
        [Macro.MINER]: ["HARV"],
        [Macro.INFANTRY]: ["E2"],
        [Macro.TANK]: ["HTNK"],
        [Macro.AA]: ["HTK"],
    },
};
const PRODUCE: Macro[] = [
    Macro.POWER,
    Macro.REFINERY,
    Macro.BARRACKS,
    Macro.FACTORY,
    Macro.RADAR,
    Macro.TECH,
    Macro.DEFENSE,
    Macro.MINER,
    Macro.INFANTRY,
    Macro.TANK,
    Macro.AA,
];
const QUEUES = [QueueType.Structures, QueueType.Armory, QueueType.Infantry, QueueType.Vehicles];
const AA_NAMES = new Set(["FV", "HTK", "FLAKT"]);
const RADAR_NAMES = new Set(["GAAIRC", "NARADR"]);
const TECH_NAMES = new Set(["GATECH", "NATECH"]);

export function ratio(u: Pick<UnitData, "hitPoints" | "maxHitPoints">): number {
    return u.maxHitPoints > 0 ? Math.max(0, Math.min(1, u.hitPoints / u.maxHitPoints)) : 0;
}
export function valueOf(u: UnitData): number {
    const price = u.rules.cost;
    return Math.max(0, Number.isFinite(price) ? price : 0) * ratio(u);
}
export function busy(q: QueueData | undefined): boolean {
    return !q || q.status !== QueueStatus.Idle || q.size > 0;
}
const distance = (a: { rx: number; ry: number }, b: { rx: number; ry: number }) =>
    Math.hypot(a.rx - b.rx, a.ry - b.ry);
const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0);
const upper = (name: string) => name.toUpperCase();
const isAir = (u: UnitData) => u.type === ObjectType.Aircraft || !!u.rules.consideredAircraft;
const isBuilding = (u: UnitData) => u.type === ObjectType.Building;
const isMCV = (u: UnitData) => ["AMCV", "SMCV"].includes(upper(u.name));
const isAA = (u: UnitData) => !isBuilding(u) && AA_NAMES.has(upper(u.name));
const isCombat = (u: UnitData) =>
    !isBuilding(u) && !!u.rules.isSelectableCombatant && !u.rules.harvester && !isMCV(u);
const isGroundMobile = (u: UnitData) =>
    isCombat(u) && !isAir(u) && !u.rules.naval && u.canMove !== false && !!u.tile;

interface Order {
    ids: number[];
    type: OrderType;
    target?: number;
    x?: number;
    y?: number;
    rule?: string;
}
interface View {
    plans: Order[][];
    own: UnitData[];
    enemy: UnitData[];
    mobile: UnitData[];
    structures: UnitData[];
    queues: Map<QueueType, QueueData>;
    choices: Map<Macro, { rule: TechnoRules; queue: QueueType }>;
    state: PlayerSnapshot;
}

export class PlayerObserver {
    readonly tiles: Tile[] = [];
    readonly mapStartTiles: Tile[] = [];
    private lastSeenAt = -1;
    public lastMoveTick = -99999;
    public lastScoutTick = -99999;
    public lastMoveAction: Macro | null = null;

    constructor(
        private readonly name: string,
        private readonly faction: Faction,
        private readonly player: PlayerApi,
        private readonly api: GameApi,
    ) {
        const game = api;
        // These are map-defined possible slots, not the hidden assigned location of a rival.
        this.mapStartTiles = game.map
            .getStartingLocations()
            .map((p) => game.map.getTile(Math.round(p.x), Math.round(p.y)))
            .filter((t): t is Tile => !!t && !t.occluded);
        const size = game.map.getRealMapSize();
        const stride = Math.max(2, Math.ceil(Math.max(size.width, size.height) / 40));
        for (let y = 0; y < size.height; y += stride) {
            for (let x = 0; x < size.width; x += stride) {
                const tile = game.map.getTile(x, y);
                if (tile && !tile.occluded) this.tiles.push(tile);
            }
        }
    }

    visible(kind: "self" | "enemy"): UnitData[] {
        // Only the official player visibility interface is used. Never GameApi.getAllUnits().
        return [...new Set(this.player.getVisibleUnits(kind))]
            .sort((a, b) => a - b)
            .map((id) => this.api.getUnitData(id))
            .filter((u): u is UnitData => !!u && u.hitPoints > 0);
    }

    getAnchor(own: UnitData[]): Tile | undefined {
        own = own.filter((u) => u.tile);
        return (
            own.find((u) => u.rules.constructionYard)?.tile ||
            own.find(isMCV)?.tile ||
            own.find(isBuilding)?.tile ||
            own[0]?.tile
        );
    }

    private selectRule(action: Macro, available: TechnoRules[]): TechnoRules | undefined {
        const candidates = NAMES[this.faction][action] ?? [];
        for (const name of candidates) {
            const rule = available.find((r) => upper(r.name) === name);
            if (rule) return rule;
        }
        // Limited category fallback for maps with changed rule IDs.
        const predicate: Partial<Record<Macro, (r: TechnoRules) => boolean>> = {
            [Macro.POWER]: (r) => r.type === ObjectType.Building && r.power > 0 && !r.constructionYard,
            [Macro.REFINERY]: (r) => r.type === ObjectType.Building && r.refinery,
            [Macro.BARRACKS]: (r) => r.type === ObjectType.Building && r.factory === FactoryType.InfantryType,
            [Macro.FACTORY]: (r) => r.type === ObjectType.Building && r.factory === FactoryType.UnitType,
            [Macro.DEFENSE]: (r) => r.type === ObjectType.Building && r.isBaseDefense && !r.wall,
            [Macro.MINER]: (r) => r.harvester,
        };
        const f = predicate[action];
        return f ? available.find(f) : undefined;
    }

    collect(includeExploration: boolean, requested?: Macro): View {
        const own = this.visible("self");
        const enemy = this.visible("enemy");
        const structures = own.filter(isBuilding);
        const army = own.filter(isCombat);
        const mobile = own.filter(isGroundMobile).slice(0, 64);
        const theirArmy = enemy.filter(isCombat);
        const anchor = this.getAnchor(own);
        const data = this.player.getPlayerData();
        const time = this.api.getCurrentTick() / Math.max(1, this.api.getBaseTickRate());
        if (enemy.length) this.lastSeenAt = time;
        const count = (f: (u: UnitData) => boolean) => own.filter(f).length;
        const queued = new Map<QueueType, QueueData>(
            QUEUES.map((q) => [q, this.player.production.getQueueData(q)]),
        );
        const state: PlayerSnapshot = {
            grid: Array(192).fill(0),
            events: [],
            cash: Math.max(0, data.credits),
            power: data.power.total - data.power.drain,
            mcv: count(isMCV),
            base: count((u) => u.rules.constructionYard),
            power_plants: structures.filter((u) => u.rules.power > 0 && !u.rules.constructionYard).length,
            refineries: structures.filter((u) => u.rules.refinery).length,
            miners: count((u) => u.rules.harvester),
            barracks: structures.filter((u) => u.rules.factory === FactoryType.InfantryType).length,
            factories: structures.filter((u) => u.rules.factory === FactoryType.UnitType).length,
            radar: structures.filter((u) => RADAR_NAMES.has(upper(u.name))).length,
            tech: structures.filter((u) => TECH_NAMES.has(upper(u.name))).length,
            defenses: structures.filter((u) => u.rules.isBaseDefense && !u.rules.wall).length,
            infantry: army.filter((u) => u.type === ObjectType.Infantry && !isAir(u)).length,
            tanks: army.filter((u) => u.type === ObjectType.Vehicle && !isAir(u) && !isAA(u)).length,
            aa: army.filter(isAA).length,
            army: army.length,
            asset_value: own.reduce((sum, u) => sum + valueOf(u), 0),
            base_health: mean((structures.length ? structures : own.filter(isMCV)).map(ratio)),
            enemy_infantry: theirArmy.filter((u) => u.type === ObjectType.Infantry && !isAir(u)).length,
            enemy_tanks: theirArmy.filter((u) => u.type === ObjectType.Vehicle && !isAir(u)).length,
            enemy_air: theirArmy.filter(isAir).length,
            enemy_structures: enemy.filter(isBuilding).length,
            enemy_value: enemy.reduce((sum, u) => sum + valueOf(u), 0),
            visible_enemy: enemy.length ? 1 : 0,
            danger: anchor
                ? Math.min(1, theirArmy.filter((u) => u.tile && distance(u.tile, anchor) <= 14).length / 8)
                : 0,
            intel_age: this.lastSeenAt < 0 ? 120 : Math.max(0, time - this.lastSeenAt),
            build_busy: Number(busy(queued.get(QueueType.Structures)) || busy(queued.get(QueueType.Armory))),
            infantry_busy: Number(busy(queued.get(QueueType.Infantry))),
            vehicle_busy: Number(busy(queued.get(QueueType.Vehicles))),
            exploration: 0,
            time_s: time,
            faction: this.faction === "allied" ? -1 : 1,
            own_combat_value: army.reduce((sum, u) => sum + valueOf(u), 0),
            unit_health: mean(army.map(ratio)),
            missing_prices: [...own, ...enemy].filter((u) => !Number.isFinite(u.rules.cost) || u.rules.cost < 0)
                .length,
            mask: Array(ACTION_COUNT).fill(false),
        };
        const mask = state.mask;
        mask[Macro.WAIT] = true;
        mask[Macro.DEPLOY] = own.some((u) => isMCV(u) && u.canMove !== false) && !state.base;
        const limits: Partial<Record<Macro, boolean>> = {
            [Macro.POWER]: state.power_plants < 8,
            [Macro.REFINERY]: state.refineries < 6,
            [Macro.BARRACKS]: state.barracks < 4,
            [Macro.FACTORY]: state.factories < 4,
            [Macro.RADAR]: state.radar < 1,
            [Macro.TECH]: state.tech < 1,
            [Macro.DEFENSE]: state.defenses < 12,
            [Macro.MINER]: state.miners < 12,
            [Macro.INFANTRY]: state.infantry < 64,
            [Macro.TANK]: state.tanks < 48,
            [Macro.AA]: state.aa < 32,
        };
        const available = this.player.production.getAvailableObjects();
        const choices = new Map<Macro, { rule: TechnoRules; queue: QueueType }>();
        for (const action of PRODUCE) {
            const rule = this.selectRule(action, available);
            if (
                !rule ||
                !limits[action] ||
                !Number.isFinite(rule.cost) ||
                data.credits < Math.max(0, rule.cost)
            )
                continue;
            const queue = this.player.production.getQueueTypeForObject(rule);
            if (busy(queued.get(queue))) continue;
            mask[action] = true;
            choices.set(action, { rule, queue });
        }
        if (includeExploration) this.grid(state, own, enemy);
        const plans: Order[][] = Array.from({ length: ACTION_COUNT }, () => []);
        const view = { own, enemy, mobile, structures, queues: queued, choices, state, plans };
        const repair = structures
            .filter((u) => u.rules.repairable && !u.hasWrenchRepair && ratio(u) < 0.9)
            .sort((a, b) => ratio(a) - ratio(b))[0];
        if (repair && state.cash >= 200) plans[17] = [{ ids: [repair.id], type: OrderType.Guard }];
        if (mask[1])
            plans[1] = [
                { ids: [own.find((u) => isMCV(u) && u.canMove !== false)!.id], type: OrderType.DeploySelected },
            ];
        for (const [i, c] of choices) plans[i] = [{ ids: [], type: OrderType.Guard, rule: c.rule.name }];
        for (let i = 13; i < ACTION_COUNT; i++) {
            if (requested !== undefined && requested !== i) continue;
            if (i !== 17) plans[i] = this.plan(i, view);
            mask[i] = plans[i].length > 0;
        }
        return view;
    }
    private resources = new Map<string, boolean>();
    private resourceTick = -1;
    hasOre(t: Tile) {
        const tick = this.api.getCurrentTick();
        if (tick !== this.resourceTick) {
            this.resources.clear();
            this.resourceTick = tick;
        }
        const key = t.rx + ":" + t.ry;
        if (!this.resources.has(key)) {
            const r = this.api.map.isVisibleTile(t, this.name) && this.api.map.getTileResourceData(t);
            this.resources.set(key, !!r && r.ore + r.gems > 0);
        }
        return this.resources.get(key)!;
    }

    zone(t: Tile) {
        const { width, height } = this.api.map.getRealMapSize();
        return Math.min(3, Math.floor((4 * t.rx) / width)) + 4 * Math.min(3, Math.floor((4 * t.ry) / height));
    }

    private grid(state: PlayerSnapshot, own: UnitData[], enemy: UnitData[]) {
        const counts = Array(16).fill(0);
        let visible = 0;
        for (const t of this.tiles) {
            const z = this.zone(t);
            counts[z]++;
            if (this.api.map.isVisibleTile(t, this.name)) {
                visible++;
                state.grid[z * 12 + 11]++;
                if (this.hasOre(t)) state.grid[z * 12 + 10]++;
            }
        }
        state.exploration = visible / Math.max(1, this.tiles.length);
        counts.forEach((n, z) => {
            for (const c of [10, 11]) state.grid[z * 12 + c] /= n || 1;
        });
        [own, enemy].forEach((units, i) => {
            for (const u of units)
                if (u.tile) {
                    const k = this.zone(u.tile) * 12 + i;
                    if (isCombat(u)) state.grid[k + (isAir(u) ? 2 : 0)] += valueOf(u);
                    if (isBuilding(u)) state.grid[k + 4]++;
                    if (u.rules.harvester) state.grid[k + 6]++;
                    if (isBuilding(u) && u.rules.refinery) state.grid[k + 8]++;
                }
        });
    }

    private ledger = new Map<string, { price: number; low: number; at: number }>();
    private sampled = -1;
    private events: unknown[] = [];
    private exchange = { dealt: 0, taken: 0, miner_dealt: 0, refinery_dealt: 0 };
    sample(reset = false) {
        const tick = this.api.getCurrentTick();
        if (reset) {
            this.ledger.clear();
            this.sampled = -1;
            this.events = [];
            this.take();
            this.lastSeenAt = -1;
        }
        if (tick === this.sampled) return;
        const own = this.visible("self"),
            enemy = this.visible("enemy");
        const now = tick / Math.max(1, this.api.getBaseTickRate());
        if (enemy.length) this.lastSeenAt = now;
        const home = this.getAnchor(own);
        this.events.push([
            now,
            home ? [home.rx, home.ry] : null,
            enemy
                .filter((u) => u.tile)
                .map((u) => [
                    u.id,
                    this.zone(u.tile),
                    u.tile.rx,
                    u.tile.ry,
                    isCombat(u)
                        ? isAir(u)
                            ? "air"
                            : u.type === ObjectType.Infantry
                              ? "inf"
                              : "vehicle"
                        : u.rules.refinery
                          ? "refinery"
                          : u.rules.harvester
                            ? "miner"
                            : TECH_NAMES.has(upper(u.name))
                              ? "tech"
                              : ["GACSPH", "GAWEAT", "NAIRON", "NAMISL"].includes(upper(u.name))
                                ? "super"
                                : "other",
                ]),
        ]);
        [own, enemy].forEach((units, side) => {
            for (const u of units) {
                const key = [side, u.owner, u.id, u.name].join(":");
                const h = ratio(u);
                const old = this.ledger.get(key);
                const price = old?.price ?? (Number.isFinite(u.rules.cost) ? Math.max(0, u.rules.cost) : 0);
                const d = old && old.at === this.sampled ? price * Math.max(0, old.low - h) : 0;
                this.ledger.set(key, { price, low: Math.min(old?.low ?? 1, h), at: tick });
                const w = u.rules.harvester
                    ? 2
                    : u.rules.refinery
                      ? 1.75
                      : u.rules.constructionYard
                        ? 1.25
                        : isBuilding(u) || isCombat(u)
                          ? 1
                          : 0;
                this.exchange[side ? "dealt" : "taken"] += w * d;
                if (side && w === 2) this.exchange.miner_dealt += d;
                if (side && w === 1.75) this.exchange.refinery_dealt += d;
            }
        });
        this.sampled = tick;
    }
    take() {
        const e = this.exchange;
        this.exchange = { dealt: 0, taken: 0, miner_dealt: 0, refinery_dealt: 0 };
        return e;
    }
    plans: Order[][] = [];
    private forecast(v: View) {
        const size = this.api.map.getRealMapSize(),
            home = this.getAnchor(v.own);
        if (!home) return;
        const rate = this.api.getBaseTickRate();
        const production: Record<string, number[]> = {};
        for (const [k, { rule }] of v.choices) {
            const duration =
                ((this.api.rules.general.buildSpeed * 60 * rule.cost) / 1000) * rule.buildTimeMultiplier;
            if (Number.isFinite(duration) && duration > 0) production[k] = [rule.cost, duration];
        }
        const moves: Record<string, number[][]> = {},
            endpoints: Record<string, Record<string, number[]>> = { enemy: {} };
        const units: number[][] = [];
        let fixed_near = 0;
        const advance = (u: UnitData, x: number, y: number) => {
            const p = u.tile;
            const d = Math.hypot(x - p.rx, y - p.ry);
            const length = Math.min(d, (3 * u.rules.speed * rate) / 256);
            let last = [p.rx, p.ry];
            for (let j = 1; j <= Math.ceil(length * 2); j++) {
                const f = Math.min(j / 2, length) / d;
                const t = this.api.map.getTile(
                    Math.floor(p.rx + (x - p.rx) * f),
                    Math.floor(p.ry + (y - p.ry) * f),
                );
                if (!t || t.occluded || !this.api.map.isVisibleTile(t, this.name) || !this.passable(t, u))
                    break;
                last = [t.rx, t.ry];
            }
            return last;
        };
        [v.mobile, v.enemy].forEach((group, i) => {
            for (const u of group) {
                if (!isGroundMobile(u)) {
                    if (i && u.tile && isCombat(u) && distance(home, u.tile) <= 14) fixed_near++;
                    continue;
                }
                units.push([u.id, i, u.tile.rx, u.tile.ry, (u.rules.speed * rate) / 256, valueOf(u)]);
                if (i) endpoints.enemy[u.id] = advance(u, home.rx, home.ry);
            }
        });
        v.plans.forEach((orders, k) => {
            if (k < 13 || k === 17 || !orders.length) return;
            moves[k] = [];
            endpoints[k] = {};
            for (const o of orders) {
                const t = v.enemy.find((u) => u.id === o.target)?.tile;
                const x = t?.rx ?? o.x,
                    y = t?.ry ?? o.y;
                if (x === undefined || y === undefined) continue;
                for (const id of o.ids) {
                    const u = v.mobile.find((u) => u.id === id)!;
                    moves[k].push([id, x, y]);
                    endpoints[k][id] = advance(u, x, y);
                }
            }
        });
        return {
            production,
            home: [home.rx, home.ry],
            size: [size.width, size.height],
            moves,
            units,
            endpoints,
            fixed_near,
        };
    }
    snapshot(search = false) {
        this.sample();
        const v = this.collect(true);
        if (search) v.state.forecast = this.forecast(v);
        this.plans = v.plans;
        v.state.events = this.events;
        this.events = [];
        return v.state;
    }

    plan(action: Macro, v: View): Order[] {
        const m = v.mobile,
            n = m.length,
            lead = m[0],
            rate = Math.max(1, this.api.getBaseTickRate());
        const tick = this.api.getCurrentTick();
        if (
            !n ||
            tick - this.lastMoveTick < 4 * rate ||
            (this.lastMoveAction === action && tick - this.lastMoveTick < 10 * rate)
        )
            return [];
        const home = this.getAnchor(v.own) ?? lead.tile;
        const enemies = v.enemy.filter((u) => u.tile && !isAir(u));
        const nearest = (units: UnitData[], p = lead.tile) =>
            [...units].sort((a, b) => distance(a.tile, p) - distance(b.tile, p) || a.id - b.id);
        const fast = [...m]
            .sort((a, b) => b.rules.speed - a.rules.speed || a.id - b.id)
            .slice(0, Math.min(6, Math.ceil(n / 3)));
        const half = Math.ceil(n / 2);
        const attack = (target: UnitData | undefined, team = m): Order[] =>
            target ? [{ ids: team.map((u) => u.id), type: OrderType.Attack, target: target.id }] : [];
        const part = (target: UnitData | undefined) =>
            target ? attack(target, nearest(m, target.tile).slice(0, half)) : [];
        const move = (team: UnitData[], tile: Tile | undefined, type: OrderType): Order[] =>
            tile ? [{ ids: team.map((u) => u.id), type, x: tile.rx, y: tile.ry }] : [];
        const far = m.filter((u) => distance(u.tile, home) > 9);
        const priority = (u: UnitData) =>
            (isBuilding(u) ? (u.rules.constructionYard ? 55 : 42) : u.rules.harvester ? -8 : 18) -
            distance(lead.tile, u.tile);
        const ranked = () => [...enemies].sort((a, b) => priority(b) - priority(a) || a.id - b.id);
        const combat = enemies.filter(isCombat);
        const refinery = () => nearest(enemies.filter((u) => isBuilding(u) && u.rules.refinery))[0];
        const miner = () =>
            nearest(
                enemies.filter((u) => u.rules.harvester),
                fast[0].tile,
            )[0];
        switch (action) {
            case Macro.SCOUT:
                return tick - this.lastScoutTick >= 10 * rate
                    ? move([fast[0]], this.explorationTile(fast[0], home), OrderType.Move)
                    : [];
            case Macro.GUARD:
            case Macro.RETREAT: {
                if (!far.length && !(action === 14 && v.state.danger)) return [];
                const tile = this.homeTile(home, lead);
                return tile
                    ? move(m, tile, action === 14 ? OrderType.AttackMove : OrderType.Move)
                    : [{ ids: m.map((u) => u.id), type: OrderType.Guard }];
            }
            case Macro.ADVANCE:
                return enemies.length
                    ? attack(ranked()[0])
                    : move(m, this.explorationTile(lead, home), OrderType.AttackMove);
            case Macro.FOCUS_ARMY:
                return attack(nearest(combat)[0]);
            case Macro.BREAK_YARD:
                return attack(nearest(enemies.filter((u) => u.rules.constructionYard))[0]);
            case Macro.BREAK_FACTORY:
                return attack(
                    nearest(
                        enemies.filter((u) => isBuilding(u) && u.rules.factory === FactoryType.UnitType),
                    )[0],
                );
            case Macro.BREAK_POWER:
                return attack(
                    nearest(
                        enemies.filter((u) => isBuilding(u) && u.rules.power > 0 && !u.rules.constructionYard),
                    )[0],
                );
            case Macro.BREAK_REFINERY:
                return attack(refinery());
            case Macro.RAID_MINER:
                return n >= 2 ? attack(miner(), fast) : [];
            case Macro.HALF_PUSH:
                return n >= 4 ? part(ranked().find(isBuilding)) : [];
            case Macro.SPLIT_RAID:
                return n >= 6 && miner() && refinery()
                    ? [
                          ...attack(miner(), fast),
                          ...attack(
                              refinery(),
                              m.filter((u) => !fast.includes(u)),
                          ),
                      ]
                    : [];
            case Macro.INTERCEPT:
                return v.own.some((u) => u.tile && (isMCV(u) || u.rules.constructionYard))
                    ? part(nearest(combat, home).find((u) => distance(u.tile, home) <= 14))
                    : [];
            case Macro.SAVE_MINER: {
                const pairs = v.own
                    .filter((u) => u.tile && u.rules.harvester)
                    .flatMap((u) => combat.map((t) => ({ u, t, d: distance(u.tile, t.tile) })));
                return part(
                    pairs
                        .filter((p) => p.d <= 8)
                        .sort((a, b) => a.d - b.d || a.u.id - b.u.id || a.t.id - b.t.id)[0]?.t,
                );
            }
            case Macro.RECALL_HALF:
            case Macro.PULL_WOUNDED: {
                if (!v.own.some((u) => u.tile && (isMCV(u) || isBuilding(u)))) return [];
                const team =
                    action === 28
                        ? n >= 4 && far.length >= half
                            ? far
                                  .sort(
                                      (a, b) => distance(b.tile, home) - distance(a.tile, home) || a.id - b.id,
                                  )
                                  .slice(0, half)
                            : []
                        : far.filter((u) => ratio(u) < 0.45);
                return team.length
                    ? move(
                          team,
                          this.homeTile(home, team[0]),
                          action === 28 ? OrderType.AttackMove : OrderType.Move,
                      )
                    : [];
            }
            default:
                return [];
        }
    }
    private passable(tile: Tile, unit: UnitData): boolean {
        return this.api.map.isPassableTile(
            tile,
            unit.rules.speedType ?? SpeedType.Track,
            false,
            unit.type === ObjectType.Infantry,
        );
    }

    private homeTile(anchor: Tile, lead: UnitData): Tile | undefined {
        for (let r = 2; r <= 10; r++) {
            for (let y = -r; y <= r; y++)
                for (let x = -r; x <= r; x++) {
                    if (Math.max(Math.abs(x), Math.abs(y)) !== r) continue;
                    const tile = this.api.map.getTile(anchor.rx + x, anchor.ry + y);
                    if (
                        tile &&
                        !tile.occluded &&
                        this.api.map.isVisibleTile(tile, this.name) &&
                        this.passable(tile, lead)
                    )
                        return tile;
                }
        }
        return undefined;
    }

    private explorationTile(lead: UnitData, anchor: Tile): Tile | undefined {
        // Candidate locations are public map geometry, not enemy positions.
        const possibleStart = this.mapStartTiles
            .filter(
                (tile) =>
                    distance(anchor, tile) > 12 &&
                    distance(lead.tile, tile) > 5 &&
                    !this.api.map.isVisibleTile(tile, this.name),
            )
            .sort((a, b) => distance(lead.tile, a) - distance(lead.tile, b) || a.ry - b.ry || a.rx - b.rx)[0];
        if (possibleStart) return possibleStart;
        let best: Tile | undefined,
            bestScore = -Infinity;
        for (const tile of this.tiles) {
            const d = distance(lead.tile, tile);
            const unknown = !this.api.map.isVisibleTile(tile, this.name);
            if (d < 7 || (!unknown && !this.passable(tile, lead))) continue;
            const outward = distance(anchor, tile);
            const score = (unknown ? 80 : 0) + Math.min(40, outward) - Math.abs(d - 20);
            if (score > bestScore) {
                best = tile;
                bestScore = score;
            }
        }
        return best;
    }
}

export class AlphaBot extends Bot {
    public ready = false;
    public lastExecuted = true;
    public squads: number[] = [];
    private pending: Macro | null = null;
    private api!: GameApi;
    private placementFailures = new Map<QueueType, number>();
    private lastPlacementTick = -99999;
    private lastMiningTick = -99999;
    private observer!: PlayerObserver;

    constructor(
        name: string,
        private readonly faction: Faction,
    ) {
        super(name, COUNTRY[faction]);
    }

    override onGameStart(game: GameApi): void {
        this.api = game;
        this.observer = new PlayerObserver(this.name, this.faction, this.player, game);
        this.ready = true;
    }

    schedule(action: Macro): void {
        if (!this.ready || this.pending !== null) throw new Error("bot is not ready for a decision");
        this.squads = this.observer.plans[action]?.map((o) => o.ids.length) ?? [];
        this.pending = action;
        this.lastExecuted = action === Macro.WAIT;
    }

    discardPending(): void {
        this.pending = null;
    }

    snapshot(search = false): PlayerSnapshot {
        return this.observer.snapshot(search);
    }

    sample(reset = false) {
        this.observer.sample(reset);
    }
    take() {
        return this.observer.take();
    }

    private execute(action: Macro, v: View): boolean {
        if (
            !v.state.mask[action] ||
            JSON.stringify(v.plans[action]) !== JSON.stringify(this.observer.plans[action])
        )
            return false;
        const a = this.player.actions;
        if (action === Macro.WAIT) return true;
        if (action === Macro.DEPLOY) {
            const mcv = v.own.find((u) => isMCV(u) && u.canMove !== false);
            if (!mcv) return false;
            a.orderUnits([mcv.id], OrderType.DeploySelected);
            return true;
        }
        const production = v.choices.get(action);
        if (production) {
            a.queueForProduction(production.queue, production.rule.name, production.rule.type, 1);
            return true;
        }
        if (action === Macro.REPAIR) {
            const building = v.structures
                .filter((u) => u.rules.repairable && !u.hasWrenchRepair && ratio(u) < 0.9)
                .sort((x, y) => ratio(x) - ratio(y))[0];
            if (!building) return false;
            a.toggleRepairWrench(building.id);
            return true;
        }
        for (const o of v.plans[action]) {
            if (o.target !== undefined) a.orderUnits(o.ids, OrderType.Attack, o.target);
            else if (o.x !== undefined) a.orderUnits(o.ids, o.type, o.x, o.y!, false);
            else a.orderUnits(o.ids, OrderType.Guard);
        }
        this.observer.lastMoveTick = this.api.getCurrentTick();
        this.observer.lastMoveAction = action;
        if (action === Macro.SCOUT) this.observer.lastScoutTick = this.observer.lastMoveTick;
        return true;
    }

    private placement(rule: TechnoRules, structures: UnitData[]): Tile | undefined {
        const anchors = [...structures].sort(
            (x, y) => Number(y.rules.constructionYard) - Number(x.rules.constructionYard),
        );
        const seen = new Set<string>();
        for (let r = 1; r <= 9; r++) {
            for (const building of anchors) {
                const p = building.tile;
                if (!p) continue;
                for (let d = -r; d <= r; d++) {
                    for (const [x, y] of [
                        [p.rx + d, p.ry - r],
                        [p.rx + d, p.ry + r],
                        [p.rx - r, p.ry + d],
                        [p.rx + r, p.ry + d],
                    ]) {
                        const key = x + ":" + y;
                        if (seen.has(key)) continue;
                        seen.add(key);
                        if (seen.size > 1800) return undefined;
                        const tile = this.api.map.getTile(x, y);
                        if (
                            tile &&
                            !tile.occluded &&
                            this.api.map.isVisibleTile(tile, this.name) &&
                            this.player.canPlaceBuilding(rule.name, tile)
                        )
                            return tile;
                    }
                }
            }
        }
        return undefined;
    }

    private maintain(): void {
        const tick = this.api.getCurrentTick();
        // Placement is the execution of a queued building, not an independent strategic decision.
        const rate = Math.max(1, this.api.getBaseTickRate());
        if (tick - this.lastPlacementTick >= rate) {
            this.lastPlacementTick = tick;
            for (const queue of [QueueType.Structures, QueueType.Armory]) {
                const q = this.player.production.getQueueData(queue);
                if (!q || q.status !== QueueStatus.Ready || !q.items.length) {
                    this.placementFailures.delete(queue);
                    continue;
                }
                const rule = q.items[0].rules;
                const tile = this.placement(rule, this.observer.visible("self").filter(isBuilding));
                if (tile) {
                    this.player.actions.placeBuilding(rule.name, tile.rx, tile.ry);
                    this.placementFailures.delete(queue);
                } else {
                    const failures = (this.placementFailures.get(queue) ?? 0) + 1;
                    this.placementFailures.set(queue, failures);
                    if (failures >= 45) {
                        // No legal location after 45 simulated seconds: release the blocked queue.
                        this.player.actions.unqueueFromProduction(queue, rule.name, rule.type, 1);
                        this.placementFailures.delete(queue);
                    }
                }
            }
        }
        // Ordinary harvest completion is handled by the engine. Reissue one idle miner order
        // only to currently visible ore/gems (no map-wide hidden-resource feature).
        if (tick - this.lastMiningTick >= rate * 3) {
            this.lastMiningTick = tick;
            const own = this.observer.visible("self");
            const miner = own.find((u) => u.rules.harvester && u.isIdle === true && u.canMove !== false);
            if (!miner || !own.some((u) => u.rules.refinery)) return;
            if (!miner.tile) return;
            const tiles = [...this.observer.tiles];
            for (let y = -8; y <= 8; y++)
                for (let x = -8; x <= 8; x++) {
                    const t = this.api.map.getTile(miner.tile.rx + x, miner.tile.ry + y);
                    if (t && !t.occluded) tiles.push(t);
                }
            const ore = tiles
                .filter((t) => this.observer.hasOre(t))
                .sort(
                    (a, b) => distance(a, miner.tile) - distance(b, miner.tile) || a.ry - b.ry || a.rx - b.rx,
                )[0];
            if (ore) this.player.actions.orderUnits([miner.id], OrderType.Gather, ore.rx, ore.ry, false);
        }
    }

    override onGameTick(game: GameApi): void {
        if (game.isPlayerDefeated(this.name)) {
            this.discardPending();
            return;
        }
        if (this.pending !== null) {
            const action = this.pending;
            this.pending = null;
            this.lastExecuted = this.execute(action, this.observer.collect(false, action));
        }
        this.maintain();
    }
}
