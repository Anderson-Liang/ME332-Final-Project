"""Recognize natural arm movements from a single person's video pose landmarks."""

import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time


ARMS = {"left": (11, 13, 15), "right": (12, 14, 16)}
FINGERTIPS = {"left": (17, 19), "right": (18, 20)}


@dataclass(frozen=True)
class ArmMotion:
    outward: float
    elevation: float
    depth: float
    elbow_degrees: float
    visibility: float = 1.0
    hand_outward: float | None = None
    hand_elevation: float | None = None
    hand_swing_degrees: float | None = None
    hand_extension_ratio: float | None = None


@dataclass(frozen=True)
class GestureEvent:
    command: str
    arm: str
    begin_seconds: float
    end_seconds: float
    duration_seconds: float
    features: dict


def mean_arm(samples):
    features = {}
    for field in ArmMotion.__dataclass_fields__:
        values = [getattr(sample, field) for sample in samples]
        features[field] = mean(values) if all(value is not None for value in values) else None
    return ArmMotion(**features)


def directional_efficiency(series, delta):
    travel = sum(abs(a - b) for a, b in zip(series, series[1:]))
    return min(1.0, abs(delta) / max(travel, 1e-6))


def lateral_excursions(values, prominence=0.20):
    """Count alternating half-swings after removing one-frame landmark spikes."""
    smooth = [mean(values[:2])]
    smooth.extend(median(values[i - 1:i + 2]) for i in range(1, len(values) - 1))
    extreme = smooth[0]
    direction = 0
    excursions = 0
    for value in smooth[1:]:
        displacement = value - extreme
        if direction == 0 and abs(displacement) >= prominence:
            direction = 1 if displacement > 0 else -1
            excursions += 1
            extreme = value
        elif direction * displacement > 0:
            extreme = value
        elif direction * displacement <= -prominence:
            direction *= -1
            excursions += 1
            extreme = value
    return excursions


def compact_hand_cue(times, samples, start, end, x_span, y_span, y_efficiency):
    """Recognize hand cues that are smaller than the full arm sweeps."""
    if any(sample.hand_elevation is None or sample.hand_extension_ratio is None
           for sample in samples):
        return None, None
    dy = end.elevation - start.elevation
    finger_heights = [sample.hand_elevation - sample.elevation for sample in samples]
    extension = [sample.hand_extension_ratio for sample in samples]
    if y_efficiency > 0.65 and abs(dy) > 1.5 * x_span:
        # At chest height the upright hand must finish with a short visible hold.
        if dy >= 0.69 and start.elevation <= -1.05 and end.elevation >= -0.66:
            hold_start = next(i for i, timestamp in enumerate(times) if times[-1] - timestamp <= 0.25)
            held = [sample.elevation for sample in samples[hold_start:]]
            palm = extension[hold_start:]
            palm_middle = median(palm)
            stable_palm_frames = sum(value >= 0.21 and abs(value - palm_middle) <= 0.034 for value in palm)
            if (len(held) >= 4 and times[-1] - times[hold_start] >= 0.16
                    and max(held) - min(held) <= 0.10
                    and min(finger_heights[hold_start:]) >= 0.10
                    and stable_palm_frames >= 0.80 * len(palm)):
                return "stand", "raised_hand_hold"
        # A compact press starts with the fingers near horizontal and extends the elbow.
        if (dy <= -0.34 and start.elevation >= -0.83 and end.elevation <= -0.92
                and -0.14 <= mean(finger_heights[:2]) <= 0.13
                and -0.25 <= mean(finger_heights[-2:]) <= 0.07
                and end.elbow_degrees - start.elbow_degrees >= 8.0):
            return "crouch", "palm_down_press"
    # A stationary bent forearm can beckon with a curl and release of the fingers.
    if (y_span <= 0.24 and x_span <= 0.25 and -1.0 <= start.elevation <= 0.0
            and max(sample.elbow_degrees for sample in samples) <= 140.0
            and mean(finger_heights) >= 0.055
            and min(extension) <= 0.225 and max(extension) - min(extension) >= 0.085
            and lateral_excursions(extension, prominence=0.055) >= 2):
        return "summon", "finger_curl"
    return None, None


def classify_window(arm, times, samples):
    start, end = mean_arm(samples[:2]), mean_arm(samples[-2:])
    dx, dy = end.outward - start.outward, end.elevation - start.elevation
    dz = end.depth - start.depth
    elbow = end.elbow_degrees - start.elbow_degrees
    horizontal = [s.outward for s in samples]
    vertical = [s.elevation for s in samples]
    depth = [s.depth for s in samples]
    x_span, y_span = max(horizontal) - min(horizontal), max(vertical) - min(vertical)
    x_efficiency = directional_efficiency(horizontal, dx)
    y_efficiency = directional_efficiency(vertical, dy)
    z_efficiency = directional_efficiency(depth, dz)
    wave_axis = "hand" if all(s.hand_outward is not None for s in samples) else "wrist"
    wave_positions = [s.hand_outward for s in samples] if wave_axis == "hand" else horizontal
    wave_excursions = lateral_excursions(wave_positions)
    tilted_hand = all(
        s.hand_swing_degrees is not None and s.hand_elevation is not None
        and s.hand_elevation > 0.08 for s in samples
    )
    angle_excursions = 0
    angle_span = None
    if tilted_hand:
        angles = [s.hand_swing_degrees for s in samples]
        angle_excursions = lateral_excursions(angles, prominence=22.0)
        angle_span = max(angles) - min(angles)
    command = None
    if abs(dy) > 0.76 and abs(dy) > 1.65 * x_span and y_efficiency > 0.65:
        if start.elevation < -0.25 and end.elevation > 0.25:
            command = "stand"
        elif start.elevation > 0.25 and end.elevation < -0.25:
            command = "crouch"
    elif y_span < 0.55 and min(start.elevation, end.elevation) > -0.35:
        # Raised lateral back-and-forth movement, even if the wrist joint is still.
        if angle_excursions >= 2:
            command = "dismiss"
            wave_axis, wave_excursions = "hand_angle", angle_excursions
        elif min(vertical) > 0.12 and wave_excursions >= 2:
            command = "dismiss"
        elif elbow < -32 and (
            (dx < -0.42 and x_efficiency > 0.64) or (dz > 0.30 and z_efficiency > 0.66)
        ):
            command = "summon"
        elif start.outward < 0.46 and dx > 0.60 and x_efficiency > 0.67 and (
            elbow > 18 or end.elbow_degrees > 140
        ):
            command = "dismiss"
    command_cue = "arm_motion"
    if command is None:
        command, command_cue = compact_hand_cue(times, samples, start, end, x_span, y_span, y_efficiency)
    if command is None:
        return None
    features = {
        "start": asdict(start),
        "end": asdict(end),
        "delta_outward": dx,
        "delta_elevation": dy,
        "delta_depth": dz,
        "delta_elbow_degrees": elbow,
        "outward_range": x_span,
        "elevation_range": y_span,
        "outward_directionality": x_efficiency,
        "elevation_directionality": y_efficiency,
        "depth_directionality": z_efficiency,
        "wave_axis": wave_axis,
        "wave_excursions": wave_excursions,
        "hand_swing_range_degrees": angle_span,
        "command_cue": command_cue,
        "tracked_frames": len(samples),
    }
    return GestureEvent(command, arm, times[0], times[-1], times[-1] - times[0], features)


class GestureRecognizer:
    """Temporal classifier, independent of the camera backend and ROS."""

    def __init__(self, cooldown_seconds=1.35):
        self.history = {arm: deque() for arm in ARMS}
        self.cooldown_seconds = cooldown_seconds
        self.cooldown_until = 0.0
        self.previous_time = -math.inf

    def update(self, timestamp, arms):
        if not math.isfinite(timestamp) or timestamp <= self.previous_time:
            raise ValueError("gesture timestamps must be strictly increasing")
        self.previous_time = timestamp
        if timestamp < self.cooldown_until:
            return None
        candidates = []
        for arm, history in self.history.items():
            sample = arms.get(arm)
            if sample is None or sample.visibility < 0.60:
                history.clear()
                continue
            if history and timestamp - history[-1][0] > 0.25:
                history.clear()
            history.append((timestamp, sample))
            while history and timestamp - history[0][0] > 1.20:
                history.popleft()
            timeline = list(history)
            for index, (begin, _) in enumerate(timeline):
                if timestamp - begin < 0.28 or len(timeline) - index < 5:
                    break
                times, samples = zip(*timeline[index:])
                event = classify_window(arm, times, samples)
                if event is not None:
                    candidates.append(event)
                    break

        if not candidates:
            return None
        # If both arms give conflicting commands, consume the ambiguous motion.
        if len({event.command for event in candidates}) > 1:
            self.cooldown_until = timestamp + 0.35
            for history in self.history.values():
                history.clear()
            return None
        self.cooldown_until = timestamp + self.cooldown_seconds
        for history in self.history.values():
            history.clear()
        return max(candidates, key=lambda event: event.duration_seconds)


def elbow_angle(points):
    shoulder, elbow, wrist = points
    upper = tuple(a - b for a, b in zip(shoulder, elbow))
    fore = tuple(a - b for a, b in zip(wrist, elbow))
    lengths = math.hypot(*upper) * math.hypot(*fore)
    if lengths < 1e-8:
        return None
    dot = sum(a * b for a, b in zip(upper, fore)) / lengths
    return math.degrees(math.acos(min(1.0, max(-1.0, dot))))


def extract_arms(result, height, width):
    if len(result.pose_landmarks) != 1:
        return {}
    marks = result.pose_landmarks[0]
    if len(marks) < 17:
        return {}
    quality = [point.visibility if point.visibility is not None else 0.0 for point in marks]
    if min(quality[11], quality[12]) < 0.60:
        return {}
    screen = [(point.x * width, point.y * height, point.z * width) for point in marks]
    left, right = screen[11], screen[12]
    sideways = (right[0] - left[0], right[1] - left[1])
    span = math.hypot(*sideways)
    if not math.isfinite(span) or span < width * 0.045 or abs(sideways[0]) < span * 0.50:
        return {}
    horizontal = (sideways[0] / span, sideways[1] / span)
    up_sign = math.copysign(1.0, horizontal[0])
    up = (up_sign * horizontal[1], -up_sign * horizontal[0])
    world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None

    motions = {}
    for arm, (shoulder_id, elbow_id, wrist_id) in ARMS.items():
        visibility = min(quality[shoulder_id], quality[elbow_id], quality[wrist_id])
        if visibility < 0.60:
            continue
        shoulder, wrist = screen[shoulder_id], screen[wrist_id]
        difference = tuple((b - a) / span for a, b in zip(shoulder, wrist))
        indices = (shoulder_id, elbow_id, wrist_id)
        points = [(world[i].x, world[i].y, world[i].z) for i in indices] if world else [
            screen[i] for i in indices
        ]
        if not all(math.isfinite(value) for point in points for value in point):
            continue
        if not all(math.isfinite(value) for value in difference):
            continue
        angle = elbow_angle(points)
        if angle is None:
            continue
        sign = -1 if arm == "left" else 1
        hand_outward, hand_elevation, hand_swing, hand_extension = None, None, None, None
        fingers = FINGERTIPS[arm]
        if max(fingers) < len(marks) and min(quality[i] for i in fingers) >= 0.55:
            hand = tuple(mean(screen[i][axis] for i in fingers) for axis in range(2))
            if all(math.isfinite(value) for value in hand):
                hand_offset = tuple((b - a) / span for a, b in zip(shoulder, hand))
                hand_outward = sign * sum(a * b for a, b in zip(horizontal, hand_offset))
                hand_elevation = sum(a * b for a, b in zip(up, hand_offset))
                wrist_outward = sign * sum(a * b for a, b in zip(horizontal, difference))
                wrist_elevation = sum(a * b for a, b in zip(up, difference))
                finger_height = hand_elevation - wrist_elevation
                if finger_height > 0.08:
                    hand_swing = math.degrees(math.atan2(hand_outward - wrist_outward, finger_height))
            if world and max(fingers) < len(world):
                tips = [tuple(getattr(world[i], axis) for axis in "xyz") for i in fingers]
                center = tuple(mean(axis) for axis in zip(*tips))
                forearm_length = math.dist(points[1], points[2])
                hand_length = math.dist(points[2], center)
                if forearm_length > 1e-8 and math.isfinite(hand_length):
                    hand_extension = hand_length / forearm_length
        motions[arm] = ArmMotion(
            sign * sum(a * b for a, b in zip(horizontal, difference)),
            sum(a * b for a, b in zip(up, difference)),
            difference[2],
            angle,
            visibility,
            hand_outward,
            hand_elevation,
            hand_swing,
            hand_extension,
        )
    return motions


def landmark_record(frame, timestamp, height, width, result, arms):
    def coordinates(landmark):
        values = [landmark.x, landmark.y, landmark.z, landmark.visibility]
        return [value if value is not None and math.isfinite(value) else None for value in values]

    indices = range(11, 23)
    return {
        "frame": frame,
        "timestamp_ms": timestamp,
        "frame_size": [width, height],
        "pose_count": len(result.pose_landmarks),
        "image_arm_landmarks": [
            {str(i): coordinates(pose[i]) for i in indices if i < len(pose)}
            for pose in result.pose_landmarks
        ],
        "world_arm_landmarks": [
            {str(i): coordinates(pose[i]) for i in indices if i < len(pose)}
            for pose in result.pose_world_landmarks
        ],
        "arms": {name: asdict(arm) for name, arm in arms.items()},
    }


def command_publisher(stack, *, node_name="me332_gesture_frontend", subscriber_node=None,
                      motion_feedback=None, connection_timeout=4.0, continuous=False):
    roots = []
    for name in ("ME332_WORKSPACE_ROOT", "ME332_WORKSPACE_ENV_LOADED"):
        configured = os.environ.get(name)
        if configured:
            roots.append(Path(configured).expanduser())
    roots.extend(Path(__file__).resolve().parents)
    try:
        from ament_index_python.packages import get_package_prefix
        roots.extend(Path(get_package_prefix("me332_interaction")).resolve().parents)
    except (ImportError, LookupError):
        pass
    scripts = next((root / "scripts" for root in roots
                    if (root / "scripts/ros_environment.py").is_file()), None)
    if scripts is None:
        from ros_environment import find_workspace_root, load_workspace_environment
        workspace = find_workspace_root()
    else:
        sys.path.insert(0, str(scripts))
        from ros_environment import find_workspace_root, load_workspace_environment
        workspace = find_workspace_root(scripts.parent)
    load_workspace_environment(workspace)

    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import QoSProfile
    from std_msgs.msg import String
    from me332_interaction.gesture_ros_feedback import HOLD_TOPIC, MAX_INPUT_AGE_S, REQUEST_TOPIC

    rclpy.init(args=[])
    stack.callback(rclpy.try_shutdown)
    node = Node(node_name)
    stack.callback(node.destroy_node)
    if motion_feedback is not None:
        motion_feedback.bind(node)
    topic = HOLD_TOPIC if continuous else REQUEST_TOPIC
    qos = QoSProfile(depth=1, lifespan=Duration(seconds=MAX_INPUT_AGE_S)) if continuous else 10
    publisher = node.create_publisher(String, topic, qos)

    def connected():
        if subscriber_node is None:
            return publisher.get_subscription_count() > 0
        return any(info.node_name == subscriber_node for info in node.get_subscriptions_info_by_topic(topic))

    expectation = f" ({subscriber_node})" if subscriber_node is not None else ""
    deadline = time.monotonic() + connection_timeout
    while not connected():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"No ROS subscriber for {topic}{expectation}")
        rclpy.spin_once(node, timeout_sec=0.10)

    def publish(command):
        if continuous:
            # Never block the next release behind a per-event acknowledgement.
            publisher.publish(String(data=command))
            return
        if subscriber_node is not None and not connected():
            raise RuntimeError(f"ROS subscriber unavailable for {topic}{expectation}")
        if motion_feedback is not None:
            motion_feedback.started(command)
        publisher.publish(String(data=command))
        if not publisher.wait_for_all_acked(Duration(seconds=2.0)):
            raise RuntimeError("Timed out waiting for ROS delivery acknowledgement")

    return publish


def run(options):
    import cv2
    import mediapipe as mp

    if not options.model.is_file():
        raise ValueError(f"MediaPipe Pose Landmarker model not found: {options.model}")
    camera = options.camera is not None
    source = options.camera if camera else str(options.video)
    paths = [path.resolve() for path in (options.model, options.video, options.results, options.landmarks) if path]
    if len(set(paths)) != len(paths):
        raise ValueError("The JSONL outputs must be separate from each other and the model and video input")
    with ExitStack() as stack:
        capture = cv2.VideoCapture(source)
        stack.callback(capture.release)
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open requested video source: {source}")
        results = stack.enter_context(options.results.open("w", encoding="utf-8")) if options.results else None
        trace = stack.enter_context(options.landmarks.open("w", encoding="utf-8")) if options.landmarks else None
        publish = command_publisher(stack) if options.publish else None
        detector_opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(options.model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=2,
            min_pose_detection_confidence=0.60,
            min_pose_presence_confidence=0.60,
            min_tracking_confidence=0.60,
        )
        detector = stack.enter_context(mp.tasks.vision.PoseLandmarker.create_from_options(detector_opts))
        recognizer = GestureRecognizer()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        started = time.monotonic()
        timestamp = -1
        frames, tracked, events = 0, 0, 0

        def emit(entry):
            line = json.dumps(entry, allow_nan=False)
            print(line, flush=True)
            if results:
                print(line, file=results, flush=True)

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if camera:
                milliseconds = (time.monotonic() - started) * 1000
            else:
                milliseconds = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(milliseconds) or milliseconds <= timestamp:
                    milliseconds = frames * 1000 / fps
            timestamp = max(timestamp + 1, round(milliseconds))
            frames += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            landmarks = detector.detect_for_video(image, timestamp)
            arms = extract_arms(landmarks, frame.shape[0], frame.shape[1])
            tracked += bool(arms)
            if trace:
                record = landmark_record(frames, timestamp, frame.shape[0], frame.shape[1], landmarks, arms)
                print(json.dumps(record, allow_nan=False), file=trace)
            event = recognizer.update(timestamp / 1000, arms)
            if event is not None:
                events += 1
                emit({"kind": "gesture", "source_frame": frames, **asdict(event)})
                if publish:
                    publish(event.command)
        emit({
            "kind": "summary", "frames": frames, "frames_with_tracked_arms": tracked,
            "detected_gestures": events,
        })
        if frames == 0:
            raise RuntimeError("The selected source yielded no video frames")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="local video to analyze")
    source.add_argument("--camera", type=int, help="explicit OpenCV camera index")
    parser.add_argument("--model", type=Path, required=True, help="Pose Landmarker Lite .task model")
    parser.add_argument("--results", type=Path, help="write event evidence and summary to JSONL")
    parser.add_argument("--landmarks", type=Path, help="write a per-frame pose and motion trace to JSONL")
    parser.add_argument("--publish", action="store_true", help="send recognized commands to ROS 2")
    options = parser.parse_args(argv)
    if options.camera is not None and options.camera < 0:
        parser.error("--camera requires a nonnegative device index")
    try:
        run(options)
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"Gesture front end: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
