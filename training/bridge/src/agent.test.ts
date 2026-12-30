import test from "node:test";
import assert from "node:assert/strict";
import {
    FactoryType,
    ObjectType,
    OrderType,
    QueueStatus,
    QueueType,
    GameApi,
    PlayerApi,
} from "@chronodivide/game-api";
import { AlphaBot, PlayerObserver } from "./agent.js";
import { playerView } from "./playerView.js";

function fixture(n = 6) {
    const unit = (id: number, x: number, building = false, extra = {}) => ({
        id,
        name: "U" + id,
        owner: id < 100 ? "Alpha" : "Rival",
        tile: { rx: x, ry: 4 },
        type: building ? ObjectType.Building : ObjectType.Vehicle,
        hitPoints: 100,
        maxHitPoints: 100,
        canMove: true,
        purchaseValue: 9000,
        rules: { cost: 1000, speed: id, isSelectableCombatant: true, ...extra },
    });
    const own = [
        unit(0, 4, true, { constructionYard: true, repairable: true }),
        ...Array.from({ length: n }, (_, i) => unit(i + 1, 15)),
        unit(90, 14, false, { harvester: true }),
    ];
    const enemy = [
        unit(101, 14),
        unit(102, 16, true, { refinery: true }),
        unit(103, 17, false, { harvester: true }),
        unit(104, 18, true, { constructionYard: true }),
        unit(105, 18, true, { factory: FactoryType.UnitType }),
        unit(106, 18, true, { power: 100 }),
    ];
    const tick = { now: 0 };
    const orders: unknown[][] = [];
    const map = {
        getRealMapSize: () => ({ width: 32, height: 32 }),
        getStartingLocations: () => [{ x: 27, y: 27 }],
        getTile: (rx: number, ry: number) => ({ rx, ry }),
        isVisibleTile: (t: { rx: number }) => t.rx < 20,
        getTileResourceData: (t: { rx: number }) => {
            assert.ok(t.rx < 20);
            return { ore: 1, gems: 0 };
        },
        isPassableTile: (t: { rx: number }) => {
            assert.ok(t.rx < 20);
            return true;
        },
    };
    const available: string[] = [];
    const player = {
        getVisibleUnits: (side: string) =>
            side === "self" ? own.map((u) => u.id) : enemy.flatMap((u) => [u.id, u.id]),
        getPlayerData: () => ({ credits: 10000, power: { total: 0, drain: 50 } }),
        actions: {
            queueForProduction: (...args: unknown[]) => orders.push(args),
            toggleRepairWrench: (id: number) => orders.push([id]),
            orderUnits: (...args: unknown[]) => orders.push(args),
        },
        production: {
            getQueueData: () => ({ status: QueueStatus.Idle, size: 0 }),
            getAvailableObjects: () =>
                available.map((name) => ({ name, cost: 500, type: ObjectType.Building })),
            getQueueTypeForObject: () => QueueType.Structures,
        },
    };
    const api = {
        map,
        getCurrentTick: () => tick.now,
        getBaseTickRate: () => 1,
        isPlayerDefeated: () => false,
        getVisibleUnits: (_: string, side: string) => player.getVisibleUnits(side),
        getUnitData: (id: number) => {
            const u = [...own, ...enemy].find((u) => u.id === id);
            assert.ok(u, "hidden id");
            return u;
        },
    } as unknown as GameApi;
    const observer = new PlayerObserver("Alpha", "allied", player as unknown as PlayerApi, api);
    const bot = new AlphaBot("Alpha", "allied");
    Object.assign(bot, { context: { player, game: api } });
    bot.onGameStart(api);
    return { api, observer, own, enemy, tick, orders, bot, available };
}
test("visible-only grid and exchange handle repair, repeated tick and loss of contact", () => {
    const { api, observer, enemy, tick } = fixture();
    const s = observer.snapshot();
    assert.equal(s.grid.length, 192);
    assert.equal(s.enemy_value, 6000);
    assert.equal(s.grid[12 + 1], 1000);
    assert.equal(s.grid[24 + 10], 0.5);
    assert.equal(s.grid[191], 0);
    assert.equal(s.power, -50);
    const miner = enemy[2];
    const sample = (hp: number) => {
        tick.now++;
        miner.hitPoints = hp;
        observer.sample();
        observer.sample();
        return observer.take();
    };
    assert.deepEqual(sample(50), { dealt: 1000, taken: 0, miner_dealt: 500, refinery_dealt: 0 });
    assert.equal(sample(90).dealt, 0);
    assert.equal(sample(50).dealt, 0);
    enemy.splice(2, 1);
    assert.equal(sample(20).dealt, 0);
    const safe = playerView(api, "Alpha");
    assert.equal(safe.getUnitData(103), undefined);
    enemy.push(miner);
    assert.equal(sample(20).dealt, 0);
    assert.equal(sample(10).dealt, 200);
});
test("split orders use visible entities and fail together on stale targets", () => {
    for (const lose of [false, true]) {
        const { api, bot, enemy, orders } = fixture();
        const s = bot.snapshot();
        for (let k = 18; k <= 28; k++) assert.equal(s.mask[k], true, String(k));
        bot.schedule(25);
        if (lose) enemy.splice(1, 1);
        bot.onGameTick(api);
        assert.equal(bot.lastExecuted, !lose);
        assert.deepEqual(
            orders,
            lose
                ? []
                : [
                      [[6, 5], OrderType.Attack, 103],
                      [[1, 2, 3, 4], OrderType.Attack, 102],
                  ],
        );
    }
});
test("motion thresholds and team sizes", () => {
    for (const n of [1, 2, 4, 6, 65]) {
        const { observer, tick, own } = fixture(n);
        own[1].hitPoints = 40;
        const s = observer.snapshot();
        assert.equal(s.mask[23], n >= 2);
        assert.equal(s.mask[24], n >= 4);
        assert.equal(s.mask[25], n >= 6);
        assert.ok(s.mask[29]);
        assert.equal(observer.plans[18][0].ids.length, Math.min(64, n));
        observer.lastMoveTick = 0;
        observer.lastMoveAction = 18;
        tick.now = 3;
        assert.equal(observer.snapshot().mask[19], false);
        tick.now = 4;
        assert.equal(observer.snapshot().mask[19], true);
        assert.equal(observer.snapshot().mask[18], false);
        tick.now = 10;
        assert.equal(observer.snapshot().mask[18], true);
    }
});

test("every macro submits only under its mask", () => {
    for (let action = 0; action < 30; action++) {
        const { api, bot, available, orders, own } = fixture();
        available.push(
            "GAPOWR",
            "GAREFN",
            "GAPILE",
            "GAWEAP",
            "GAAIRC",
            "GATECH",
            "GAPILL",
            "CMIN",
            "E1",
            "MTNK",
            "FV",
        );
        own[0].hitPoints = own[1].hitPoints = 30;
        if (action === 1) {
            own.shift();
            own[0].name = "AMCV";
        }
        assert.equal(bot.snapshot().mask[action], true, String(action));
        bot.schedule(action);
        bot.onGameTick(api);
        assert.ok(bot.lastExecuted);
        assert.equal(orders.length, action === 0 ? 0 : action === 25 ? 2 : 1);
        if (!action) continue;
        const invalid = fixture(0);
        assert.equal(invalid.bot.snapshot().mask[action], false, String(action));
        invalid.bot.schedule(action);
        invalid.bot.onGameTick(invalid.api);
        assert.equal(invalid.bot.lastExecuted, false);
        assert.equal(invalid.orders.length, 0);
    }
});
