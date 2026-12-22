"""Small, serializable snapshots for arm motion failures."""

from math import isfinite

from .kinematics import Pose, tool_offset


def grasp_failure_diagnostics(cube_position, palm, command, joint_state):
    """Compare the observed grasp target and tool with the commanded pose."""
    tool = palm.transform((tool_offset, 0.0, 0.0))
    cube_in_palm = palm.inverse_transform(cube_position)
    cube_to_tool = tuple(a - b for a, b in zip(cube_position, tool))
    command_error = tuple(a - b for a, b in zip(tool, command))

    def serializable(values):
        return [round(float(value), 6) if isfinite(float(value)) else None for value in values]

    joint_snapshot = {
        "joint_names": list(joint_state["joint_names"]),
        "reference": serializable(joint_state["reference"]),
        "feedback": serializable(joint_state["feedback"]),
        "error": serializable(joint_state["error"]),
    }
    return {
        "cube_world_m": serializable(cube_position),
        "palm_world_m": serializable(palm.position),
        "tool_world_m": serializable(tool),
        "cube_to_tool_world_m": serializable(cube_to_tool),
        "cube_in_palm_m": serializable(cube_in_palm),
        "command_world_m": serializable(command),
        "tool_minus_command_world_m": serializable(command_error),
        "joint_state": joint_snapshot,
    }
