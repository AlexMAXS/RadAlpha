import { Mission, MissionAction } from "../../mission.js";
import { DebugLogger } from "../../../common/utils.js";
import { MissionContext } from "../../../common/context.js";

export interface Squad {
    onAiUpdate(context: MissionContext, mission: Mission<any>, logger: DebugLogger): MissionAction;

    getGlobalDebugText(): string | undefined;
}
