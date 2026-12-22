#!/usr/bin/env python3
"""Record and run one audio-to-transport Gazebo acceptance trial."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import time
import uuid
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment


def stop_process_group(process):
    """Stop the private launch session, including children left after launch exits."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(.5)
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class Evidence:
    def __init__(self, directory, request_id):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.data = {'request_id': request_id, 'created_utc': datetime.now(timezone.utc).isoformat(),
                     'audio': None, 'transcript': None, 'request': None, 'events': [],
                     'outcome': None, 'detail': '', 'recovery': 'not_started'}
        self.save()

    def save(self):
        target = self.directory / 'result.json'
        temporary = self.directory / 'result.json.tmp'
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(target)

    def observe(self, event):
        if event.get('previous_request_id') == self.data['request_id'] and event.get('state') == 'idle':
            self.data['recovery'] = 'idle'
            self.save()
            return
        if event.get('request_id') != self.data['request_id']:
            return
        if self.data['outcome'] is not None:
            return
        comparable = {k: event.get(k, '') for k in ('request_id', 'state', 'detail')}
        if self.data['events'] and all(self.data['events'][-1].get(k) == v for k, v in comparable.items()):
            return
        comparable['time_utc'] = datetime.now(timezone.utc).isoformat()
        self.data['events'].append(comparable)
        if event.get('state') == 'recovering':
            self.data['recovery'] = 'recovering'
        if event.get('state') in ('succeeded', 'failed'):
            self.data['outcome'] = event['state']
            self.data['detail'] = event.get('detail', '')
        self.save()

    def finish(self, outcome, detail):
        if self.data['outcome'] is None:
            self.data.update(outcome=outcome, detail=detail)
            self.save()


def prepare_request(evidence, audio, transcribe, parse):
    source = Path(audio).resolve()
    destination = evidence.directory / 'audio.wav'
    if source != destination.resolve():
        shutil.copyfile(source, destination)
    evidence.data['audio'] = {'file': 'audio.wav', 'source': str(source),
                              'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    evidence.save()
    transcript = transcribe(destination)
    evidence.data['transcript'] = transcript
    evidence.save()
    request = parse(transcript)
    request['request_id'] = evidence.data['request_id']
    evidence.data['request'] = request
    evidence.save()
    return request


def capture_audio(path, seconds):
    if not 0 < seconds <= 30:
        raise ValueError('Microphone duration must be above zero and at most 30 seconds')
    import sounddevice
    print(f'Listening for {seconds:g} seconds', flush=True)
    remaining = round(16000 * seconds)
    with wave.open(str(path), 'wb') as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        with sounddevice.RawInputStream(samplerate=16000, channels=1, dtype='int16') as stream:
            while remaining:
                frames = min(512, remaining)
                block, overflow = stream.read(frames)
                if overflow:
                    raise RuntimeError('Microphone audio buffer overrun')
                output.writeframes(bytes(block))
                remaining -= frames


def run_ros(evidences, requests, timeout, launch_args, output, *, controller_readbacks=False):
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = rclpy.create_node('me332_speech_acceptance')
    snapshots = []
    if controller_readbacks:
        from controller_manager_msgs.srv import ListControllers
        controller_client = node.create_client(ListControllers, '/controller_manager/list_controllers')

        def record_mode(message):
            if message.data not in ('champ', 'rl'):
                return
            snapshot = {'mode': message.data, 'monotonic': time.monotonic()}
            snapshots.append(snapshot)
            future = controller_client.call_async(ListControllers.Request())

            def record_response(done):
                try:
                    response = done.result()
                    snapshot['states'] = {item.name: item.state for item in response.controller}
                except Exception as error:
                    snapshot['error'] = str(error)

            future.add_done_callback(record_response)

        node.create_subscription(String, '/me332/hybrid/controller_mode', record_mode,
                                 QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    pub = node.create_publisher(String, '/me332/speech_request', 10)
    states = []
    current = [0]
    terminal_waiting_idle = [False]
    idle_after_terminal = [False]

    def status(message):
        states.append(message.data)

    node.create_subscription(String, '/me332/speech_mission_status', status,
                             QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    def detail(message):
        try:
            event = json.loads(message.data)
            if isinstance(event, dict):
                for evidence in evidences:
                    evidence.observe(event)
                if (event.get('state') == 'idle'
                        and terminal_waiting_idle[0]
                        and event.get('previous_request_id') == evidences[current[0]].data['request_id']):
                    terminal_waiting_idle[0] = idle_after_terminal[0] = True
                if event.get('request_id') == evidences[current[0]].data['request_id']:
                    print('Mission', event.get('state'), event.get('detail', ''), flush=True)
                    if event.get('state') in ('succeeded', 'failed'):
                        terminal_waiting_idle[0] = True
        except (ValueError, TypeError):
            pass
    node.create_subscription(String, '/me332/speech_mission_detail', detail,
                             QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    cmd = ['ros2', 'launch', 'me332_project', 'speech_transport.launch.py', *launch_args]
    for evidence in evidences:
        evidence.data['launch_command'] = cmd
        evidence.data['ros_domain_id'] = os.environ['ROS_DOMAIN_ID']
        evidence.data['gz_partition'] = os.environ['GZ_PARTITION']
        evidence.save()
    process = None
    try:
        with (Path(output) / 'launch.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + timeout * len(evidences)
            sent = [False] * len(evidences)
            while time.monotonic() < deadline:
                if evidences[current[0]].data['outcome'] == 'failed':
                    break
                if (all(e.data['outcome'] == 'succeeded' for e in evidences)
                        and current[0] == len(evidences) - 1 and idle_after_terminal[0]):
                    break
                if process.poll() is not None:
                    for item in evidences:
                        if item.data['outcome'] is None:
                            item.finish('launch_failed',
                                        f'Launch exited with code {process.returncode} before task completion')
                    break
                rclpy.spin_once(node, timeout_sec=0.1)
                if (current[0] + 1 < len(evidences) and terminal_waiting_idle[0]
                        and idle_after_terminal[0] and evidences[current[0]].data['outcome'] == 'succeeded'):
                    evidences[current[0]].data['recovery'] = 'idle'
                    evidences[current[0]].save()
                    current[0] += 1
                    terminal_waiting_idle[0] = idle_after_terminal[0] = False
                evidence = evidences[current[0]]
                request = requests[current[0]]
                if not sent[current[0]] and states and states[-1] == 'idle' and any(
                    endpoint.node_name == 'me332_speech_transport'
                    for endpoint in node.get_subscriptions_info_by_topic('/me332/speech_request')
                ):
                    pub.publish(String(data=json.dumps(request, ensure_ascii=False)))
                    sent[current[0]] = True
                    evidence.data['request_published_utc'] = datetime.now(timezone.utc).isoformat()
                    evidence.save()
                    print('Published request', request, flush=True)
            for index, evidence in enumerate(evidences):
                if evidence.data['outcome'] is None:
                    prior_failed = any(item.data['outcome'] == 'failed' for item in evidences[:index])
                    evidence.finish('not_run' if prior_failed else 'timeout',
                                    'Skipped because the earlier task failed' if prior_failed else
                                    ('No terminal mission status before deadline' if sent[index] else
                                     'Mission did not become ready before deadline'))
            if (all(item.data['outcome'] == 'succeeded' for item in evidences)
                    and not idle_after_terminal[0]):
                final = evidences[-1]
                final.data.update(outcome='recovery_timeout', recovery='timeout',
                                  detail='Mission succeeded but the return-to-idle confirmation timed out')
                final.save()
    finally:
        if controller_readbacks:
            (Path(output) / 'controller-readbacks.json').write_text(
                json.dumps(snapshots, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        node.destroy_node()
        rclpy.try_shutdown()
        stop_process_group(process)


def build_launch_args(args):
    args_list = ([] if args.launch_defaults else [
        'stair_controller:=rl', 'crossing_speed:=0.20',
        f'rl_head:={ROOT / "src/me332_go2/config/rl_residual.json"}', 'rl_alpha:=0.65'])
    return [*args_list, f'gui:={str(args.gui).lower()}', *args.launch_arg]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--audio', type=Path)
    source.add_argument('--mic', action='store_true')
    parser.add_argument('--mic-seconds', type=float, default=8.0)
    parser.add_argument('--second-audio', type=Path,
                        help='run a second, different-color request in the same Gazebo instance')
    parser.add_argument('--output', type=Path, required=True, help='new directory for evidence')
    parser.add_argument('--timeout', type=float, default=600, help='ROS launch and mission wall-clock timeout')
    parser.add_argument('--domain', type=int, help='isolated ROS domain ID, default chooses a random ID')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--launch-arg', action='append', default=[], help='additional ROS launch argument')
    parser.add_argument('--launch-defaults', action='store_true',
                        help='use the formal launch entry defaults for stair parameters')
    parser.add_argument('--controller-readbacks', action='store_true',
                        help='record controller-manager states on each announced mode')
    args = parser.parse_args(argv)
    if args.timeout <= 0 or (args.domain is not None and not 0 <= args.domain <= 232):
        parser.error('timeout must be positive and domain must be between 0 and 232')
    if args.second_audio and args.mic:
        parser.error('--second-audio currently requires --audio for the first utterance')
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('output directory already exists')
    output = args.output.resolve()
    request_id = str(uuid.uuid4())
    try:
        load_workspace_environment(ROOT)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f'Cannot load the project ROS environment: {error}', file=sys.stderr)
        return 1
    os.environ.update(ROS_DOMAIN_ID=str(args.domain if args.domain is not None else 20 + secrets.randbelow(200)),
                      ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST', GZ_IP='127.0.0.1',
                      GZ_PARTITION='me332_speech_' + request_id.replace('-', ''),
                      ROS_LOG_DIR=str(output / 'ros'))
    try:
        from me332_interaction.speech import parse_transport, transcribe_wav
        if args.mic:
            capture_audio(output / 'audio.wav', args.mic_seconds)
        audio_inputs = [output / 'audio.wav' if args.mic else args.audio]
        if args.second_audio:
            audio_inputs.append(args.second_audio)
        ids = [request_id, *(str(uuid.uuid4()) for _ in audio_inputs[1:])]
        evidences = [Evidence(output if len(ids) == 1 else output / f'task-{index + 1:02d}', request_id)
                     for index, request_id in enumerate(ids)]
        requests = []
        for index, (evidence, audio) in enumerate(zip(evidences, audio_inputs)):
            evidence.data['audio_kind'] = 'microphone' if args.mic and index == 0 else 'wav_file'
            request = prepare_request(evidence, audio, lambda p: transcribe_wav(
                p, ROOT / 'models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx',
                vad_model=ROOT / 'models/silero_vad.onnx'), parse_transport)
            requests.append(request)
            print('Transcript', evidence.data['transcript'], flush=True)
        if len(requests) == 2 and requests[0]['color'] == requests[1]['color']:
            raise ValueError('Continuous-task acceptance requires two different target colors')
        launch_args = build_launch_args(args)
        run_ros(evidences, requests, args.timeout, launch_args, output,
                controller_readbacks=args.controller_readbacks)
        summary = (evidences[0].data if len(evidences) == 1 else
                   {'tasks': [e.data for e in evidences], 'same_simulation': True})
        (output / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                            encoding='utf-8')
    except KeyboardInterrupt:
        for evidence in locals().get('evidences', []):
            evidence.finish('interrupted', 'Interrupted by user')
    except Exception as error:
        for evidence in locals().get('evidences', []):
            evidence.finish('error', f'{type(error).__name__}: {error}')
        print(f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
    evidences = locals().get('evidences', [])
    if evidences:
        summary = (evidences[0].data if len(evidences) == 1 else
                   {'tasks': [e.data for e in evidences], 'same_simulation': True})
        (output / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                            encoding='utf-8')
    outcomes = [e.data['outcome'] for e in evidences]
    print('Results', outcomes, 'evidence', output, flush=True)
    complete = outcomes and all(outcome == 'succeeded' for outcome in outcomes)
    recovered = all(e.data['recovery'] == 'idle' for e in evidences)
    return 0 if complete and recovered else 1


if __name__ == '__main__':
    sys.exit(main())
