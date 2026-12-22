"""Shared labels and input settings for MobileNetV2-TAP."""

CLASSES = ("background", "summon", "dismiss", "stand", "crouch")
RGB_NHG_COMMANDS = {
    "come_here": "summon",
    "wave": "dismiss",
    "raised_hand": "stand",
    "palm_down_push": "crouch",
}
CLIP_FRAMES = 16
CLIP_SECONDS = 2.0
