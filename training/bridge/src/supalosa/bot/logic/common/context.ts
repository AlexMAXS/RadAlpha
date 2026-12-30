import { BotContext } from "@chronodivide/game-api";
import { MatchAwareness } from "../awareness.js";
import { ActionBatcher } from "../mission/actionBatcher.js";

export interface SupabotContext extends BotContext {
    readonly matchAwareness: MatchAwareness;
}

export interface MissionContext extends SupabotContext {
    readonly actionBatcher: ActionBatcher;
}