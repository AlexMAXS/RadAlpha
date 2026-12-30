import { Box2, GameApi, GameMath, MapApi, PlayerData, Vector2 } from "@chronodivide/game-api";
import { Sector, SectorAndDist } from "../map/sectorUtils.js";

export function calculateSectorThreat(startX: number, startY: number, sectorSize: number, gameApi: GameApi, playerData: PlayerData) {
    const visible = new Set([...gameApi.getVisibleUnits(playerData.name, "self"),
        ...gameApi.getVisibleUnits(playerData.name, "enemy")]);
    let threat = 0;
    for (const unitId of visible) {
        if (!visible.has(unitId)) continue;
        const unit = gameApi.getGameObjectData(unitId);
        if (!unit?.tile || !unit.owner || unit.tile.rx<startX||unit.tile.ry<startY||unit.tile.rx>=startX+sectorSize||unit.tile.ry>=startY+sectorSize) {
            continue;
        }
        if (unit.owner === playerData.name) {
            threat -= unit.maxHitPoints ?? 1;
            continue;
        }
        if (gameApi.areAlliedPlayers(playerData.name, unit.owner)) {
            continue;
        }
        threat += unit.maxHitPoints ?? 1;
    }
    return threat;
}

export function calculateDiffuseSectorThreat(sector: Sector, neighbours: SectorAndDist[]) {
    // the objective is for a cell's threat to slowly spread (diffuse) into its neighbouring cells.
    const connectedSectorIds = new Set(sector.connectedSectorIds);
    const totalNeighbourThreat = (sector.threatLevel ?? 0) + neighbours.reduce((acc, cV) => acc + (cV.sector.threatLevel ?? 0), 0);
    // Based on the max of the closest _connected_ sectors
    const maxOfNeighboursThreat = neighbours
        .filter((n) => connectedSectorIds.has(n.sector.id))
        .reduce((pV, cV) => Math.max(pV, (cV.sector.diffuseThreatLevel ?? 0) * cV.dist), 0);
    return Math.max(totalNeighbourThreat, maxOfNeighboursThreat * 0.95);
}

export function calculateMoney(startX: number, startY: number, size: number, mapApi: MapApi,name:string) {
    return mapApi
        .getTilesInRect({ x: startX, y: startY, width: size, height: size})
        .filter(t=>mapApi.isVisibleTile(t,name)).map((t) => mapApi.getTileResourceData(t)).map((t) => t ? t.gems + t.ore : 0)
        .reduce((pV, cV) => pV + cV, 0);
}