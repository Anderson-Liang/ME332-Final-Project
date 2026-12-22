"""Offline SenseVoice Mandarin speech input for the ME332 transport mission."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from time import monotonic
import unicodedata
from uuid import uuid4
import wave

from me332_interaction import speech_sensevoice


def _load_ros_environment():
    """Load ROS dependencies only for speech requests that will be published."""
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

SAMPLE_RATE = 16_000
DEFAULT_SENSEVOICE_MODEL = Path("models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx")
DEFAULT_VAD_MODEL = Path("models/silero_vad.onnx")
TRADITIONAL = str.maketrans({
    "紅": "红", "藍": "蓝", "綠": "绿", "積": "积", "塊": "块", "樓": "楼",
    "階": "阶", "過": "过", "來": "来", "側": "侧", "頭": "头", "擱": "搁",
    "撿": "捡", "擺": "摆", "邊": "边", "對": "对", "從": "从", "輕": "轻",
    "讓": "让", "個": "个", "東": "东", "請": "请", "與": "与", "將": "将",
})
COLORS = {"红": "red", "绿": "green", "蓝": "blue"}
OBJECT = r"(?:方块|小球|色块|积木|物块|球|块|物体|东西)"
COLOR = re.compile(
    rf"([红绿蓝])(?=色|的|{OBJECT}|"
    r"(?:或(?:者)?|还是|和|跟|与)?[红绿蓝])"
)
REMINDER = re.compile(r"(?:千万)?(?:别|不要)忘(?:记|了)?")
NEGATION = re.compile(
    r"别|不要|不必|不用|不许|不能|不准|禁止|无需|不想|不应该|不是|"
    r"(?:不|没(?:有)?|未)(?:抓|拾|捡|夹|拿|取|走|爬|翻|跨|越|上|下|放|摆|搁|"
    r"过|经过|通过|穿过)"
)
DISTANCE_MOVE = re.compile(
    r"(?:前进|后退|(?:往|向|朝)?[前后左右](?:走|移动|行进|挪)?)"
    r"[零〇一二两三四五六七八九十百半点0-9]+(?:厘米|公分|毫米|米|步|cm|mm|m)",
    re.IGNORECASE,
)
PICK_VERBS = (
    r"抓取|抓起|抓住|捡起来?|拾取|拾起来?|拣起来?|拿起来?|拿上|夹起来?|夹住|"
    r"取出|取上|取走|取起"
)
BARE_PICK = r"抓|夹|捡|拿|取"
QUANTITY = r"(?:一(?:个|颗|块))?"
PICK = re.compile(
    rf"{PICK_VERBS}|(?:{BARE_PICK})(?={QUANTITY}[红绿蓝])|"
    # Allow the observed 架起 transcription of 夹起 before an explicit object.
    rf"架起(?={QUANTITY}[红绿蓝]色?的?(?:方块|小球|色块|积木|物块|球|块))"
)
STAIRS = r"台阶|楼梯|阶梯|梯级|石阶"
STAIR_SECTION = rf"(?:一段|这个|那段|那边的)?(?:{STAIRS})"
CROSS_VERBS = r"走过|经过|通过|穿过|翻过|跨过|跨越|越过|翻越|走完|爬过|上下"
CROSS = re.compile(
    rf"{CROSS_VERBS}|上完|上去|爬上|走上|下去|走下|下完|"
    rf"(?:上|下|爬|走到|走向|去){STAIR_SECTION}|"
    rf"(?:{STAIRS})(?:上|那里)?(?:走|爬)?过去"
)
FAR_SIDE = (
    r"(?:另(?:外)?一(?:边|侧|头|端)|另(?:边|侧)|对面|对侧|对岸|彼岸|彼侧|"
    r"那(?:一)?(?:边|侧|头|端))"
)
GROUND = r"(?:地上|地面(?:上)?|平地(?:上)?|地板(?:上)?)"
PLACE_VERB = r"(?:放(?:下来|下去|下|回|置)?|搁|摆|置)(?:到|在|于|至)?"
PLACE = re.compile(rf"{PLACE_VERB}(?:(?:{STAIRS})的?)?(?:{FAR_SIDE}的?){{0,2}}{GROUND}")
RELEASE_VERB = r"(?:放下(?:来|去)?|搁下|摆下)"
RELEASE_ENDING = r"(?:吧|就好)?(?:谢谢你?)?"
RELEASE = re.compile(rf"{RELEASE_VERB}{RELEASE_ENDING}$")
DESTINATION_BEFORE_RELEASE = re.compile(
    rf"{FAR_SIDE}的?{GROUND}(?:后再|之后|然后|后|再)?"
    r"(?:把(?:它|球|方块|积木|色块))?(?:轻轻)?$"
)

# If the ground is implicit or 过 is used alone, match all three stages
# together so unrelated actions cannot supply isolated keywords.
COMPACT_PICK = rf"(?:{PICK_VERBS}|{BARE_PICK}|架起)"
PICK_TARGET = rf"{QUANTITY}[红绿蓝]色?的?{OBJECT}"
COMPACT_CROSS = (
    rf"(?:(?:{CROSS_VERBS}|过|上完|爬上|走上|走下)(?:了|完)?{STAIR_SECTION}|"
    rf"从?{STAIR_SECTION}(?:上|那里)?(?:走|爬)?过去)"
)
POLITE = r"(?:(?:请|麻烦)(?:你)?)?(?:帮我)?"
NEXT_STAGE = rf"(?:(?:之|以)?后|然后)?(?:再|就|接着)?{POLITE}"
HELD_OBJECT = rf"(?:把(?:它|(?:[红绿蓝]色?的?)?{OBJECT}))?(?:轻轻)?"
ARRIVAL = rf"(?:(?:走到|来到|下到|到|去|在|前往|抵达)了?)?{FAR_SIDE}(?:的?{GROUND})?"
COMPACT_PICK_AND_CROSS = (
    rf"{POLITE}先?"
    rf"(?:(?:把|将){PICK_TARGET}{COMPACT_PICK}|{COMPACT_PICK}{PICK_TARGET})"
    rf"{NEXT_STAGE}{COMPACT_CROSS}"
)
COMPACT_COMMAND = re.compile(
    rf"{COMPACT_PICK_AND_CROSS}{NEXT_STAGE}"
    rf"(?:{ARRIVAL}{NEXT_STAGE}{HELD_OBJECT}(?:{RELEASE_VERB}|{PLACE.pattern})|"
    rf"{HELD_OBJECT}{PLACE_VERB}(?:(?:{STAIRS})的?)?{FAR_SIDE}的?{GROUND})"
    rf"{RELEASE_ENDING}"
)


def parse_transport(transcript):
    """Resolve a single colour and a pick/cross/deposit request, or raise ValueError."""
    text = unicodedata.normalize("NFKC", transcript).translate(TRADITIONAL)
    text = re.sub(r"[\W_]+", "", text)
    text = REMINDER.sub("", text)
    if NEGATION.search(text):
        raise ValueError("The instruction contains negated or conflicting actions")

    if DISTANCE_MOVE.search(text):
        raise ValueError("The transport mission does not support additional distance commands")
    colors = {COLORS[color] for color in COLOR.findall(text)}
    if len(colors) != 1:
        raise ValueError("Specify one unambiguous colour for the target object")
    request = {"kind": "transport", "color": colors.pop(), "transcript": transcript}
    if COMPACT_COMMAND.fullmatch(text):
        return request

    pickup = PICK.search(text)
    place = PLACE.search(text)
    if place is None:
        release = RELEASE.search(text)
        if release is not None and DESTINATION_BEFORE_RELEASE.search(text[:release.start()]):
            place = release
    if pickup is None or place is None or pickup.end() >= place.start():
        raise ValueError("Request pickup followed by placement on the ground")

    transit = text[pickup.end():place.start()]
    crossing = CROSS.search(transit)
    if crossing is None or not re.search(STAIRS, transit):
        raise ValueError("Request crossing the stairs after pickup")
    if not re.search(FAR_SIDE, text[pickup.end() + crossing.end():place.end()]):
        raise ValueError("Specify that the destination is on the other side")
    return request


def transcribe_wav(audio, model_path=DEFAULT_SENSEVOICE_MODEL, *, vad_model=DEFAULT_VAD_MODEL):
    """Decode an uncompressed, 16 kHz mono PCM16 WAV locally."""
    with wave.open(str(audio), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getframerate() != SAMPLE_RATE
            or source.getcomptype() != "NONE"
        ):
            raise ValueError("WAV must be uncompressed mono PCM16 at 16000 Hz")
        transcribe = speech_sensevoice.make_transcriber(Path(model_path), Path(vad_model), SAMPLE_RATE)
        return transcribe(iter(lambda: source.readframes(speech_sensevoice.VAD_WINDOW_FRAMES), b""))


def transcribe_microphone(model_path, seconds, *, vad_model=DEFAULT_VAD_MODEL):
    """Capture one bounded utterance from the current default microphone."""
    if not 0 < seconds <= 30:
        raise ValueError("Microphone duration must be above zero and at most 30 seconds")
    try:
        import sounddevice
    except ImportError as error:
        raise RuntimeError("The sounddevice package is required for microphone capture") from error
    transcribe = speech_sensevoice.make_transcriber(Path(model_path), Path(vad_model), SAMPLE_RATE)
    remaining = round(SAMPLE_RATE * seconds)
    blocks = []
    print(f"Listening for {seconds:g} seconds", file=sys.stderr, flush=True)
    try:
        with sounddevice.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
        ) as stream:
            while remaining > 0:
                frames = min(speech_sensevoice.VAD_WINDOW_FRAMES, remaining)
                data, overflowed = stream.read(frames)
                if overflowed:
                    raise RuntimeError("Microphone audio overran the capture buffer")
                blocks.append(bytes(data))
                remaining -= frames
    except sounddevice.PortAudioError as error:
        raise RuntimeError(f"Cannot capture mono PCM16 at 16000 Hz from microphone: {error}") from error
    # Finish capture before running inference so decoding cannot overrun PortAudio.
    return transcribe(blocks)


class MissionProgress:
    """Keep only the execution feedback belonging to one audio request."""

    STATES = frozenset({
        "waiting", "picking", "stowing", "waiting_to_cross", "starting_crossing",
        "crossing", "placing", "recovering", "rearming", "succeeded", "failed",
    })

    def __init__(self, request_id):
        self.request_id = request_id
        self.started = monotonic()
        self.events = []

    def observe(self, payload):
        try:
            detail = json.loads(payload)
        except (TypeError, ValueError):
            return
        if not isinstance(detail, dict) or detail.get("request_id") != self.request_id:
            return
        state = detail.get("state")
        if not isinstance(state, str) or state not in self.STATES:
            return
        self.events.append({
            "wall_s": monotonic() - self.started,
            "state": state,
            "detail": str(detail.get("detail", "")),
        })

    @property
    def state(self):
        return self.events[-1]["state"] if self.events else ""

    @property
    def completed(self):
        return self.state in {"succeeded", "failed"}

    def report(self):
        return {"request_id": self.request_id, "state": self.state, "events": list(self.events)}


def _publish_request(message, *, wait=False, timeout=1800.0, progress=None):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Mission timeout must be a finite positive number")
    recipe = json.loads(message)
    recipe.setdefault("request_id", uuid4().hex)
    message = json.dumps(recipe, ensure_ascii=False)
    progress = progress if progress is not None else MissionProgress(recipe["request_id"])
    if progress.request_id != recipe["request_id"]:
        raise ValueError("Execution monitor does not match the speech request")
    _load_ros_environment()
    try:
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
    except ImportError as error:
        raise RuntimeError("Source the ROS 2 workspace before publishing a speech request") from error

    rclpy.init(args=[])
    node = rclpy.create_node("me332_mandarin_input")
    try:
        topic = "/me332/speech_request"
        publisher = node.create_publisher(String, topic, 1)
        states = []
        node.create_subscription(
            String, "/me332/speech_mission_status", lambda msg: states.append(msg.data),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        node.create_subscription(
            String, "/me332/speech_mission_detail", lambda msg: progress.observe(msg.data),
            QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        deadline = monotonic() + 10.0
        while monotonic() < deadline:
            if states and states[-1] != "idle":
                raise RuntimeError(f"The speech mission is already {states[-1]}")
            if states and publisher.get_subscription_count() and any(
                endpoint.node_name == "me332_speech_transport"
                for endpoint in node.get_subscriptions_info_by_topic(topic)
            ):
                break
            rclpy.spin_once(node, timeout_sec=0.1)
        else:
            raise RuntimeError("The Gazebo speech mission did not become available")
        # Match the mission request ID so a latched result from an earlier
        # run or an unrelated request cannot acknowledge this audio input.
        for _ in range(2):
            publisher.publish(String(data=message))
            deadline = monotonic() + 4.0
            while monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
                if progress.state:
                    break
            if progress.state:
                break
        else:
            raise RuntimeError("The Gazebo speech mission did not accept this request ID")
        if wait:
            deadline = monotonic() + timeout
            while not progress.completed and monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            if not progress.completed:
                raise RuntimeError(f"Timed out waiting for robot execution while {progress.state}")
        if progress.state == "failed":
            raise RuntimeError(f"Robot mission failed. {progress.events[-1]['detail']}")
        return progress.report()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="16 kHz mono PCM16 WAV")
    source.add_argument("--mic", action="store_true", help="capture from the default microphone")
    # Accept the old explicit SenseVoice option for existing invocations.
    parser.add_argument("--backend", choices=("sensevoice",), help=argparse.SUPPRESS)
    parser.add_argument("--model", type=Path, default=DEFAULT_SENSEVOICE_MODEL,
                        help="SenseVoice INT8 ONNX file beside tokens.txt")
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD_MODEL, help="Silero VAD ONNX file")
    parser.add_argument("--mic-seconds", type=float, default=8.0, help="duration of the live capture")
    parser.add_argument("--dry-run", action="store_true", help="transcribe and parse without publishing")
    parser.add_argument("--wait", action="store_true", help="wait for this request's robot terminal result")
    parser.add_argument("--timeout", type=float, default=1800.0, help="robot completion timeout in wall seconds")
    parser.add_argument("--result", type=Path, help="write audio provenance, request and execution feedback as JSON")
    args = parser.parse_args(argv)
    progress = None
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "exit_code": 1,
              "dry_run": args.dry_run, "wait_for_completion": args.wait}
    try:
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Mission timeout must be a finite positive number")
        if args.dry_run and args.wait:
            raise ValueError("Choose dry-run or robot completion monitoring")
        result["input"] = (
            {"kind": "microphone", "seconds": args.mic_seconds}
            if args.mic else {"kind": "wav", "path": str(args.audio.resolve())}
        )
        if args.audio and args.result:
            result["input"]["sha256"] = hashlib.sha256(args.audio.read_bytes()).hexdigest()
        if args.mic:
            transcript = transcribe_microphone(args.model, args.mic_seconds, vad_model=args.vad_model)
        else:
            transcript = transcribe_wav(args.audio, args.model, vad_model=args.vad_model)
        print(f"Mandarin transcript {transcript!r}", file=sys.stderr)
        result["transcript"] = transcript
        recipe = parse_transport(transcript)
        if not args.dry_run:
            recipe["request_id"] = uuid4().hex
        result["request"] = recipe
        message = json.dumps(recipe, ensure_ascii=False)
        if not args.dry_run:
            if args.wait or args.result:
                progress = MissionProgress(recipe["request_id"])
                _publish_request(message, wait=args.wait, timeout=args.timeout, progress=progress)
            else:
                _publish_request(message)
        print(message)
        result["exit_code"] = 0
    except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as error:
        result["error"] = str(error)
        print(f"ME332 speech input rejected. {error}", file=sys.stderr)
    finally:
        result["mission"] = progress.report() if progress is not None else None
        if args.result:
            try:
                args.result.parent.mkdir(parents=True, exist_ok=True)
                args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            except OSError as error:
                result["exit_code"] = 1
                print(f"Cannot save speech result. {error}", file=sys.stderr)
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
