import { MapApi, SpeedType } from "@chronodivide/game-api";

/** Preflight-only public terrain metadata. Never inserted into policy observations. */
export function checkLandMap(map: MapApi) {
    const size = map.getRealMapSize();
    const starts = map.getStartingLocations();
    if (starts.length !== 2) {
        return { players: starts.length, width: size.width, height: size.height,
            ground_connected: false, reason: "expected_exactly_two_map_slots" };
    }
    const reach = map.getReachabilityMap(SpeedType.Track, false);
    const around = (x: number, y: number) => {
        const regions = new Set<number>();
        for (let dx = -3; dx <= 3; dx++) {
            for (let dy = -3; dy <= 3; dy++) {
                const tile = map.getTile(Math.round(x) + dx, Math.round(y) + dy);
                if (!tile || tile.occluded) continue;
                const levels = map.hasBridgeOnTile(tile) ? [false, true] : [false];
                for (const onBridge of levels) {
                    if (!map.isPassableTile(tile, SpeedType.Track, onBridge, false)) continue;
                    const region = reach.getRegionId({ tile, onBridge });
                    if (typeof region === "number" && Number.isFinite(region)) regions.add(region);
                }
            }
        }
        return regions;
    };
    const first = around(starts[0].x, starts[0].y);
    const second = around(starts[1].x, starts[1].y);
    const connected = [...first].some(id => second.has(id));
    return { players: starts.length, width: size.width, height: size.height,
        ground_connected: connected, reason: connected ? "shared_track_region" : "no_shared_track_region" };
}
