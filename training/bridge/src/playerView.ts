import { GameApi, Tile } from "@chronodivide/game-api";

// Third-party mission caches may contain stale IDs. Re-check before dereferencing.
export function playerView(game: GameApi, name: string): GameApi {
    let tick = -1;
    let visible = new Set<number>();
    function allowed() {
        const now = game.getCurrentTick();
        if (now !== tick) {
            visible = new Set([...game.getVisibleUnits(name, "self"), ...game.getVisibleUnits(name, "enemy")]);
            tick = now;
        }
        return visible;
    }
    const map = new Proxy(game.map, {
        get(target, key) {
            const fn = Reflect.get(target, key, target);
            if (key === "getAllTilesResourceData") return () => [];
            if (key === "getObjectsOnTile")
                return (t: Tile) =>
                    target.isVisibleTile(t, name)
                        ? target.getObjectsOnTile(t).filter((id) => allowed().has(id))
                        : [];
            if (key === "getTileResourceData" || key === "isPassableTile")
                return (t: Tile, ...args: unknown[]) =>
                    target.isVisibleTile(t, name)
                        ? fn.call(target, t, ...args)
                        : key === "isPassableTile"
                          ? false
                          : undefined;
            return typeof fn === "function" ? fn.bind(target) : fn;
        },
    });
    return new Proxy(game, {
        get(target, key) {
            if (key === "map" || key === "mapApi") return map;
            if (key === "getAllUnits" || key === "getAllSuperWeaponData" || key === "getNeutralUnits")
                return () => [];
            if (key === "getUnitsInArea")
                return (box: { min: { x: number; y: number }; max: { x: number; y: number } }) =>
                    [...allowed()].filter((id) => {
                        const p = game.getUnitData(id)?.tile;
                        return (
                            p &&
                            p.rx >= box.min.x &&
                            p.rx <= box.max.x &&
                            p.ry >= box.min.y &&
                            p.ry <= box.max.y
                        );
                    });
            if (key === "getPlayerData") return () => game.getPlayerData(name);
            const fn = Reflect.get(target, key, target);
            if (key === "getUnitData" || key === "getGameObjectData")
                return (id: number) => (allowed().has(id) ? fn.call(target, id) : undefined);
            return typeof fn === "function" ? fn.bind(target) : fn;
        },
    });
}
