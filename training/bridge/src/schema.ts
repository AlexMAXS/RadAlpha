export const SCHEMA = "redalpha-v2.0-226x4-30";
export const PROTOCOL = 2;
export const FRAME_FEATURES = 226,
    FEATURE_COUNT = FRAME_FEATURES,
    HISTORY = 4,
    POLICY_FEATURES = 904;
export enum Macro {
    WAIT = 0,
    DEPLOY = 1,
    POWER = 2,
    REFINERY = 3,
    BARRACKS = 4,
    FACTORY = 5,
    RADAR = 6,
    TECH = 7,
    DEFENSE = 8,
    MINER = 9,
    INFANTRY = 10,
    TANK = 11,
    AA = 12,
    SCOUT = 13,
    GUARD = 14,
    ADVANCE = 15,
    RETREAT = 16,
    REPAIR = 17,
    FOCUS_ARMY,
    BREAK_YARD,
    BREAK_FACTORY,
    BREAK_POWER,
    BREAK_REFINERY,
    RAID_MINER,
    HALF_PUSH,
    SPLIT_RAID,
    INTERCEPT,
    SAVE_MINER,
    RECALL_HALF,
    PULL_WOUNDED,
}
export const N_ACTIONS = 30,
    ACTION_COUNT = N_ACTIONS;
export type Faction = "allied" | "soviet";
export const COUNTRY: Record<Faction, string> = { allied: "Americans", soviet: "Russians" };
export interface ResetSpec {
    search?: boolean;
    rival_engine?: "alpha" | "supalosa";
    seed: number;
    map_name: string;
    factions: [Faction, Faction];
    swap_slots: boolean;
    decision_seconds: number;
    max_seconds: number;
    credits: number;
    starting_units: number;
}
export interface PlayerSnapshot {
    grid: number[];
    events: unknown[];
    forecast?: Record<string, unknown>;
    cash: number;
    power: number;
    mcv: number;
    base: number;
    power_plants: number;
    refineries: number;
    miners: number;
    barracks: number;
    factories: number;
    radar: number;
    tech: number;
    defenses: number;
    infantry: number;
    tanks: number;
    aa: number;
    army: number;
    asset_value: number;
    base_health: number;
    enemy_infantry: number;
    enemy_tanks: number;
    enemy_air: number;
    enemy_structures: number;
    enemy_value: number;
    visible_enemy: number;
    danger: number;
    intel_age: number;
    build_busy: number;
    infantry_busy: number;
    vehicle_busy: number;
    exploration: number;
    time_s: number;
    faction: number;
    own_combat_value: number;
    unit_health: number;
    missing_prices?: number;
    mask: boolean[];
}
export interface Snapshot {
    squads: number[];
    exchange: Exchange[];
    schema: string;
    players: [PlayerSnapshot, PlayerSnapshot];
    tick: number;
    seconds: number;
    terminal: boolean;
    truncated: boolean;
    outcome: "ongoing" | "win" | "loss" | "draw";
    reason: string;
    map_name: string;
    executed: [boolean, boolean];
}
export function assertAction(value: unknown): asserts value is Macro {
    if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value >= ACTION_COUNT) {
        throw new Error("invalid macro action");
    }
}
export interface Exchange {
    dealt: number;
    taken: number;
    miner_dealt: number;
    refinery_dealt: number;
}
