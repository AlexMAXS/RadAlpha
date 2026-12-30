import test from "node:test";
import assert from "node:assert/strict";
import { assertAction, ACTION_COUNT, Macro, SCHEMA, FEATURE_COUNT } from "./schema.js";
import { busy, ratio } from "./agent.js";
import { QueueStatus, QueueType } from "@chronodivide/game-api";

test("action protocol protects range and schema", () => {
    assert.equal(SCHEMA, "redalpha-v2.0-226x4-30");
    assert.equal(FEATURE_COUNT, 226);
    assert.equal(ACTION_COUNT, 30);
    assert.doesNotThrow(() => assertAction(Macro.WAIT));
    assert.throws(() => assertAction(-1));
    assert.throws(() => assertAction(30));
    assert.throws(() => assertAction(1.5));
});
test("busy queue and health calculations", () => {
    assert.equal(
        busy({ size: 0, maxSize: 1, status: QueueStatus.Idle, type: QueueType.Structures, items: [] }),
        false,
    );
    assert.equal(
        busy({ size: 1, maxSize: 1, status: QueueStatus.Ready, type: QueueType.Structures, items: [] }),
        true,
    );
    assert.equal(busy(undefined), true);
    assert.equal(ratio({ hitPoints: 40, maxHitPoints: 100 }), 0.4);
    assert.equal(ratio({ hitPoints: 40, maxHitPoints: 0 }), 0);
});

import { readFileSync } from "node:fs";
import { HISTORY, POLICY_FEATURES, PlayerSnapshot } from "./schema.js";
test("shared frame fixture has matching indices and scales", () => {
    const fixture = JSON.parse(readFileSync(new URL("../../tests/frame_v2.json", import.meta.url), "utf8"));
    const player: PlayerSnapshot = fixture.player;
    const summary = [
        30000, 500, 2, 2, 8, 6, 12, 5, 5, 2, 2, 12, 40, 30, 20, 60, 60000, 1, 40, 30, 20, 30, 60000, 1, 1, 120,
        1, 1, 1, 1, 1800, 1, 40000, 1,
    ];
    const channels = [12000, 12000, 6000, 6000, 12, 12, 6, 6, 3, 3, 1, 1];
    const raw = Object.values(player).slice(0, 34).concat(player.grid);
    assert.equal(raw.length, FEATURE_COUNT);
    assert.equal(HISTORY * raw.length, POLICY_FEATURES);
    assert.equal(player.mask.length, ACTION_COUNT);
    raw.forEach((v, i) =>
        assert.ok(Math.abs(v / (summary[i] ?? channels[(i - 34) % 12]) - fixture.encoded[i]) < 1e-6),
    );
});
