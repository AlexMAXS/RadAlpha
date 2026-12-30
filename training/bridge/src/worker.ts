import { createInterface } from "node:readline";
import { mkdir, stat } from "node:fs/promises";
import { resolve } from "node:path";
import { cdapi, GameApi, GameInstanceApi } from "@chronodivide/game-api";
import { SupalosaBot } from "./supalosa/bot/bot.js";
import { Countries } from "./supalosa/bot/logic/common/utils.js";
import { AlphaBot, PlayerObserver } from "./agent.js";
import { checkLandMap } from "./mapcheck.js";
import {
    ACTION_COUNT,
    FEATURE_COUNT,
    HISTORY,
    POLICY_FEATURES,
    PROTOCOL,
    SCHEMA,
    Faction,
    Macro,
    ResetSpec,
    Snapshot,
    assertAction,
} from "./schema.js";

import { playerView } from "./playerView.js";
class SupalosaRival extends SupalosaBot {
    private observer?: PlayerObserver;
    readonly lastExecuted = true;

    constructor(
        name: string,
        private readonly faction: Faction,
    ) {
        super(name, faction === "allied" ? Countries.USA : Countries.RUSSIA, [], false);
    }

    override onGameStart(game: GameApi) {
        this.context = { ...this.context, game: playerView(game, this.name) };
        super.onGameStart(this.context.game);
        this.observer = new PlayerObserver(this.name, this.faction, this.player, game);
    }

    override onGameTick(_game: GameApi) {
        super.onGameTick(this.context.game);
    }
    override onGameEvent() {} // Ignore global destruction callbacks.
    sample(reset = false) {
        this.observer!.sample(reset);
    }
    take() {
        return this.observer!.take();
    }
    get ready() {
        return !!this.observer;
    }

    snapshot() {
        if (!this.observer) throw new Error("rival not initialized");
        return this.observer.snapshot();
    }
}

let assets = "";
let game: GameInstanceApi | undefined;
let bots: [AlphaBot, AlphaBot | SupalosaRival] | undefined;
let config: ResetSpec | undefined;
let startTick = 0;
let endOfEpisode = false;

function release() {
    if (game) game.dispose();
    game = undefined;
    bots = undefined;
    config = undefined;
    endOfEpisode = false;
}

function snapshot(): Snapshot {
    if (!game || !bots || !config) throw new Error("reset required");
    const rate = Math.max(1, game.gameApi.getBaseTickRate());
    const tick = game.getCurrentTick();
    const seconds = Math.max(0, (tick - startTick) / rate);
    const terminal = game.isFinished();
    const truncated = !terminal && seconds >= config.max_seconds - 1e-9;
    let outcome: Snapshot["outcome"] = "ongoing";
    if (terminal) {
        // Full game result is used only for the terminal reward/evaluation, not for observations.
        const stats = game.getPlayerStats();
        const first = stats.find((p) => p.name === bots![0].name);
        const second = stats.find((p) => p.name === bots![1].name);
        if (!first || !second) throw new Error("game result missing player stats");
        outcome = first.defeated === second.defeated ? "draw" : first.defeated ? "loss" : "win";
    } else if (truncated) outcome = "draw";
    endOfEpisode = terminal || truncated;
    return {
        schema: SCHEMA,
        squads: bots[0].squads,
        players: [bots[0].snapshot(config.search), bots[1].snapshot()],
        exchange: bots.map((b) => b.take()),
        tick,
        seconds,
        terminal: endOfEpisode,
        truncated: false,
        outcome,
        reason: terminal ? "game_finished" : truncated ? "time_limit" : "",
        map_name: config.map_name,
        executed: [bots[0].lastExecuted, bots[1].lastExecuted],
    };
}

function validateSpec(s: ResetSpec) {
    if (
        !s ||
        (s.rival_engine !== undefined && s.rival_engine !== "alpha" && s.rival_engine !== "supalosa") ||
        typeof s.map_name !== "string" ||
        !s.map_name ||
        s.factions?.length !== 2 ||
        s.factions.some((f) => f !== "allied" && f !== "soviet") ||
        !Number.isInteger(s.seed) ||
        typeof s.swap_slots !== "boolean" ||
        !Number.isFinite(s.decision_seconds) ||
        s.decision_seconds < 0.5 ||
        s.decision_seconds > 30 ||
        !Number.isFinite(s.max_seconds) ||
        s.max_seconds < 6 ||
        s.max_seconds > 7200 ||
        !Number.isInteger(s.credits) ||
        s.credits < 1000 ||
        s.credits > 100000 ||
        !Number.isInteger(s.starting_units) ||
        s.starting_units < 0 ||
        s.starting_units > 10
    ) {
        throw new Error("invalid match configuration");
    }
}

async function reset(spec: ResetSpec): Promise<Snapshot> {
    if (!assets) throw new Error("init with MIX directory first");
    validateSpec(spec);
    release();
    config = spec;
    bots = [
        new AlphaBot("RedAlpha", spec.factions[0]),
        spec.rival_engine === "supalosa"
            ? new SupalosaRival("Rival", spec.factions[1])
            : new AlphaBot("Rival", spec.factions[1]),
    ];
    const modes = cdapi.getAvailableGameModes(spec.map_name);
    if (!modes.length) throw new Error("map does not provide a game mode");
    // This is always an isolated offline bot-vs-bot game. Public/online game creation is absent.
    // API 0.80 does not expose a seed for the native game PRNG; Python's seed controls selectors.
    game = await cdapi.createGame({
        online: false,
        agents: spec.swap_slots ? [bots[1], bots[0]] : bots,
        mapName: spec.map_name,
        gameMode: modes[0],
        shortGame: true,
        mcvRepacks: true,
        cratesAppear: false,
        superWeapons: false,
        gameSpeed: 6,
        credits: spec.credits,
        unitCount: spec.starting_units,
        buildOffAlly: false,
    });
    for (let i = 0; i < 200 && !game.isFinished() && bots.some((b) => !b.ready); i++) await game.update();
    if (bots.some((b) => !b.ready)) throw new Error("bots did not receive onGameStart");
    startTick = game.getCurrentTick();
    return snapshot();
}

async function step(values: unknown): Promise<Snapshot> {
    if (!game || !bots || !config || endOfEpisode) throw new Error("active episode required");
    const rival = bots[1];
    if (
        !Array.isArray(values) ||
        (values.length !== 2 && !(rival instanceof SupalosaRival && values.length === 1))
    ) {
        throw new Error("invalid action count");
    }
    assertAction(values[0]);
    if (values.length === 2) assertAction(values[1]);
    bots[0].schedule(values[0] as Macro);
    if (rival instanceof AlphaBot) rival.schedule(values[1] as Macro);
    const rate = Math.max(1, game.gameApi.getBaseTickRate());
    const current = game.getCurrentTick();
    const target = Math.min(
        startTick + Math.ceil(config.max_seconds * rate),
        current + Math.max(1, Math.round(config.decision_seconds * rate)),
    );
    let updates = 0,
        stalled = 0;
    while (!game.isFinished() && game.getCurrentTick() < target) {
        const before = game.getCurrentTick();
        await game.update();
        if ((game.getCurrentTick() - startTick) % rate === 0) bots.forEach((b) => b.sample());
        stalled = game.getCurrentTick() <= before ? stalled + 1 : 0;
        if (++updates > (target - current + 1) * 20 + 1000 || stalled > 200) {
            throw new Error("game update stalled before requested tick");
        }
    }
    bots[0].discardPending();
    if (rival instanceof AlphaBot) rival.discardPending();
    return snapshot();
}

async function dispatch(method: string, p: Record<string, unknown>): Promise<unknown> {
    switch (method) {
        case "hello":
            return {
                protocol: PROTOCOL,
                schema: SCHEMA,
                actions: ACTION_COUNT,
                features: FEATURE_COUNT,
                history: HISTORY,
                policy_features: POLICY_FEATURES,
                engine: "Chrono Divide Game API 0.80.0",
                mode: "offline-only",
            };
        case "init": {
            const dir = resolve(String(p.mix_dir ?? ""));
            if (!(await stat(dir)).isDirectory()) throw new Error("invalid MIX directory");
            if (assets && assets !== dir) throw new Error("asset directory cannot change inside worker");
            if (!assets) {
                await cdapi.init(dir);
                assets = dir;
            }
            return { engine: "0.80.0", maps: cdapi.getAvailableMaps() };
        }
        case "reset":
            return reset(p.spec as ResetSpec);
        case "rebase":
            bots?.forEach((b) => b.sample(true));
            return snapshot();
        case "step":
            return step(p.actions);
        case "map_info": {
            if (!game || !config) throw new Error("reset before map preflight");
            return { map_name: config.map_name, ...checkLandMap(game.gameApi.map) };
        }
        case "replay": {
            if (!game) throw new Error("no replay available");
            const dir = resolve(String(p.directory));
            await mkdir(dir, { recursive: true });
            return { path: game.saveReplay(dir) };
        }
        default:
            throw new Error("unknown or unsupported local operation");
    }
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
try {
    for await (const line of rl) {
        let id: number | null = null;
        try {
            const req = JSON.parse(line);
            if (!Number.isInteger(req.id) || typeof req.method !== "string") throw new Error("invalid request");
            id = req.id;
            const result = await dispatch(req.method, req.params ?? {});
            process.stdout.write("REDALPHA\t" + JSON.stringify({ id, ok: true, result }) + "\n");
        } catch (e) {
            const message = e instanceof Error ? e.message : String(e);
            const stack = e instanceof Error ? e.stack : undefined;
            if (stack) console.error(stack);
            process.stdout.write("REDALPHA\t" + JSON.stringify({ id, ok: false, error: message }) + "\n");
        }
    }
} finally {
    release();
}
