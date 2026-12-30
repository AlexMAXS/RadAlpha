import test from "node:test";
import assert from "node:assert/strict";
import type { MapApi } from "@chronodivide/game-api";
import { checkLandMap } from "./mapcheck.js";

// Synthetic geometry test; it uses no game assets or stock map data.
function mock(connected: boolean, slots = 2): MapApi {
    return {
        getRealMapSize: () => ({width:100,height:100}),
        getStartingLocations: () => Array.from({length:slots},(_,i)=>({x:10+i*40,y:15})),
        getTile: (rx:number, ry:number) => ({rx,ry,occluded:false}),
        hasBridgeOnTile: () => false,
        isPassableTile: () => true,
        getReachabilityMap: () => ({getRegionId: ({tile}: {tile:{rx:number}}) => connected ? 1 : tile.rx<30 ? 1 : 2}),
    } as unknown as MapApi;
}
test("static ground connectivity and two-slot map gate", () => {
    assert.equal(checkLandMap(mock(true)).ground_connected,true);
    assert.equal(checkLandMap(mock(false)).ground_connected,false);
    assert.equal(checkLandMap(mock(true,4)).ground_connected,false);
});
