import bpy

from .. import properties
from ..core.requirements import Level
from .detect_profile import apply_detection


class WF_CREATE_OT_check_machine(bpy.types.Operator):
    bl_idname = "wf_create.check_machine"
    bl_label = "Check This Computer"
    bl_description = "Compare this computer with the requirements of the local AI engine"

    def execute(self, context: bpy.types.Context) -> set[str]:
        apply_detection(context)
        findings = properties.stored_findings(context.window_manager.wf_create)
        below = [finding.item for finding in findings if finding.level is Level.BELOW_MINIMUM]
        if below:
            self.report({"WARNING"}, f"Below the minimum requirements: {', '.join(below)}")
        else:
            self.report({"INFO"}, "This computer meets the minimum requirements")
        return {"FINISHED"}
