"""Offline Mandarin speech input for the ME332 transport mission."""

import argparse
import json
from pathlib import Path
import re
import sys
from time import monotonic
import unicodedata
import wave

SAMPLE_RATE = 16_000
CHUNK_FRAMES = 4_000
TRADITIONAL = str.maketrans({
    "紅": "红", "藍": "蓝", "綠": "绿", "積": "积", "塊": "块", "樓": "楼",
    "階": "阶", "過": "过", "來": "来", "側": "侧", "頭": "头", "擱": "搁",
    "撿": "捡", "擺": "摆", "邊": "边", "對": "对", "從": "从", "輕": "轻",
    "讓": "让", "個": "个", "東": "东", "請": "请", "與": "与", "將": "将",
})
COLORS = {"红": "red", "绿": "green", "蓝": "blue"}
COLOR = re.compile(
    r"([红绿蓝])(?=色|的|方块|小球|色块|积木|物块|球|块|物体|东西|"
    r"(?:或(?:者)?|还是|和|跟|与)?[红绿蓝])"
)
REMINDER = re.compile(r"(?:千万)?(?:别|不要)忘(?:记|了)?")
NEGATION = re.compile(
    r"别|不要|不必|不用|不许|不能|不准|禁止|无需|不想|不应该|不是|"
    r"(?:不|没|未)(?:抓|拾|捡|夹|拿|取|走|爬|翻|跨|越|上|下|放|摆|搁)"
)
PICK = re.compile(
    r"抓取|抓起|抓住|捡起来?|拾取|拾起来?|拣起来?|拿起来?|拿上|夹起来?|夹住|"
    r"取出|取上|取走|取起|(?:抓|夹|捡|拿|取)(?=(?:一(?:个|颗|块))?[红绿蓝])|"
    # Vosk substituted 架起 for 夹起 in the synthetic blue-cube utterance.
    r"架起(?=(?:一(?:个|颗|块))?[红绿蓝](?:色)?(?:的)?(?:方块|小球|色块|积木|物块|球|块))"
)
STAIRS = r"台阶|楼梯|阶梯|梯级|石阶"
CROSS = re.compile(
    rf"走过|经过|通过|穿过|翻过|跨过|跨越|越过|翻越|走完|爬过|上下|"
    rf"(?:上完|上去|爬上|走上|下去|走下|下完)|"
    rf"(?:上|下|爬|走到|走向|去)(?:一段|这个|那段|那边的)?(?:{STAIRS})|"
    rf"(?:{STAIRS})(?:上|那里)?(?:走|爬)?过去"
)
FAR_SIDE = (
    r"(?:另(?:外)?一(?:边|侧|头|端)|另(?:边|侧)|对面|对侧|对岸|彼岸|彼侧|"
    r"那(?:一)?(?:边|侧|头|端))"
)
GROUND = r"(?:地上|地面(?:上)?|平地(?:上)?|地板(?:上)?)"
PLACE = re.compile(
    rf"(?:放(?:下来|下去|下|回|置)?|搁|摆|置)(?:到|在|于|至)?"
    rf"(?:(?:{STAIRS})(?:的)?)?(?:{FAR_SIDE}(?:的)?){{0,2}}{GROUND}"
)
RELEASE = re.compile(r"(?:放下(?:来|去)?|搁下|摆下)(?:吧|就好)?$")
DESTINATION_BEFORE_RELEASE = re.compile(
    rf"{FAR_SIDE}(?:的)?{GROUND}(?:后再|之后|然后|后|再)?"
    r"(?:把(?:它|球|方块|积木|色块))?(?:轻轻)?$"
)


def parse_transport(transcript):
    """Resolve a single colour and a pick/cross/deposit request, or raise ValueError."""
    text = unicodedata.normalize("NFKC", transcript).translate(TRADITIONAL)
    text = re.sub(r"[\W_]+", "", text)
    text = REMINDER.sub("", text)
    if NEGATION.search(text):
        raise ValueError("The instruction contains negated or conflicting actions")

    colors = {COLORS[color] for color in COLOR.findall(text)}
    if len(colors) != 1:
        raise ValueError("Specify one unambiguous colour for the target object")
    pickup = PICK.search(text)
    place = PLACE.search(text)
    if place is None:
        release = RELEASE.search(text)
        if release is not None and DESTINATION_BEFORE_RELEASE.search(text[:release.start()]):
            place = release
    if pickup is None or place is None or pickup.end() >= place.start():
        raise ValueError("Request pickup followed by placement on the ground")

    transit = text[pickup.end():place.start()]
    if not re.search(STAIRS, transit) or not CROSS.search(transit):
        raise ValueError("Request crossing the stairs after pickup")
    if not re.search(FAR_SIDE, text[pickup.end():]):
        raise ValueError("Specify that the destination is on the other side")
    return {"kind": "transport", "color": colors.pop(), "transcript": transcript}


def _make_recognizer(model_path):
    if not model_path.is_dir():
        raise ValueError(f"Vosk model directory does not exist at {model_path}")
    try:
        from vosk import KaldiRecognizer, Model, SetLogLevel
    except ImportError as error:
        raise RuntimeError("The Vosk Python package is required for speech recognition") from error
    SetLogLevel(-1)
    try:
        return KaldiRecognizer(Model(str(model_path)), SAMPLE_RATE)
    except Exception as error:
        raise RuntimeError(f"Vosk could not load the offline Mandarin model at {model_path}") from error


def _decode(recognizer, blocks):
    segments = []
    for block in blocks:
        if recognizer.AcceptWaveform(block):
            segments.append(json.loads(recognizer.Result())["text"].strip())
    segments.append(json.loads(recognizer.FinalResult())["text"].strip())
    return " ".join(segment for segment in segments if segment)


def transcribe_wav(audio, model_path):
    """Decode an uncompressed, 16 kHz mono PCM16 WAV with a local Vosk model."""
    with wave.open(str(audio), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getframerate() != SAMPLE_RATE
            or source.getcomptype() != "NONE"
        ):
            raise ValueError("WAV must be uncompressed mono PCM16 at 16000 Hz")
        return _decode(
            _make_recognizer(Path(model_path)),
            iter(lambda: source.readframes(CHUNK_FRAMES), b""),
        )


def transcribe_microphone(model_path, seconds):
    """Capture one bounded utterance from the current default microphone."""
    if not 0 < seconds <= 30:
        raise ValueError("Microphone duration must be above zero and at most 30 seconds")
    try:
        import sounddevice
    except ImportError as error:
        raise RuntimeError("The sounddevice package is required for microphone capture") from error
    recognizer = _make_recognizer(Path(model_path))

    def capture(stream):
        remaining = round(SAMPLE_RATE * seconds)
        while remaining > 0:
            frames = min(CHUNK_FRAMES, remaining)
            data, overflowed = stream.read(frames)
            if overflowed:
                raise RuntimeError("Microphone audio overran the capture buffer")
            yield bytes(data)
            remaining -= frames

    print(f"Listening for {seconds:g} seconds", file=sys.stderr, flush=True)
    try:
        with sounddevice.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
        ) as stream:
            return _decode(recognizer, capture(stream))
    except sounddevice.PortAudioError as error:
        raise RuntimeError(f"Cannot capture mono PCM16 at 16000 Hz from microphone: {error}") from error


def _publish_request(message):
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
        # A DDS acknowledgement may come from an observer. Wait for the
        # mission's own state transition and retry once while it stays idle.
        for _ in range(2):
            publisher.publish(String(data=message))
            deadline = monotonic() + 4.0
            while monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
                if states[-1] != "idle":
                    return
        raise RuntimeError("The Gazebo speech mission did not accept the request")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="16 kHz mono PCM16 WAV")
    source.add_argument("--mic", action="store_true", help="capture from the default microphone")
    parser.add_argument("--model", required=True, type=Path, help="local Vosk Mandarin model directory")
    parser.add_argument("--mic-seconds", type=float, default=8.0, help="duration of the live capture")
    parser.add_argument("--dry-run", action="store_true", help="transcribe and parse without publishing")
    args = parser.parse_args(argv)
    try:
        if args.mic:
            transcript = transcribe_microphone(args.model, args.mic_seconds)
        else:
            transcript = transcribe_wav(args.audio, args.model)
        print(f"Mandarin transcript {transcript!r}", file=sys.stderr)
        message = json.dumps(parse_transport(transcript), ensure_ascii=False)
        if not args.dry_run:
            _publish_request(message)
        print(message)
        return 0
    except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as error:
        print(f"ME332 speech input rejected. {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
