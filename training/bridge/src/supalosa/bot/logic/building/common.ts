import { GameApi, PlayerData, TechnoRules } from "@chronodivide/game-api";
import { getPointTowardsOtherPoint, possibleStarts } from "../map/map.js";
import { getDefaultPlacementLocation } from "./buildingRules.js";

export const getStaticDefencePlacement = (game: GameApi, playerData: PlayerData, technoRules: TechnoRules) => {
    // Prefer front towards enemy.
    const candidates = possibleStarts(game, playerData).map(target =>
        getPointTowardsOtherPoint(game, playerData.startLocation, target, 4, 16, 1.5));
    if (candidates.length === 0) {
        return undefined;
    }
    const selectedLocation = candidates[Math.floor(game.generateRandom() * candidates.length)];
    return getDefaultPlacementLocation(game, playerData, selectedLocation, technoRules, false, 2);
};
