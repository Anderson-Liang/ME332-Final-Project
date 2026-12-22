"""Offline Qwen service and text-only acceptance cases for the standard maze."""
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import shutil
import subprocess

from evaluate_speech_sft import DEFAULT_MODEL as MODEL, loopback_port, wait_for_server
from me332_interaction.maze_semantics import DECODE_TIMEOUT, parse_command
from me332_project.standard_maze_demo import stop_simulation
from standard_evidence import ROOT, verify_plan


ALIAS = 'standard-maze-qwen'
SUBMISSION_TIMEOUT = DECODE_TIMEOUT + 10.
ADAPTER = ROOT / 'models/qwen3_5_4b_standard_maze_lora/20261214_epoch1/maze.lora.gguf'
CUDA_SERVER = ROOT / '.local/llama-tq-cuda-v2026.10.31-sm86/llama-server'
CPU_SERVER = ROOT / '.local/llama.cpp/llama-server'

# Expected outcomes are used only for verification. The simulator receives
# the original text and runs its own semantic parser before confirmation.
DELIVERIES = {
    'start_red_ball': '请帮我把起点的红色小球拿起来，跨过台阶，到楼梯西侧放在地上。',
    'target_red_ball': '先沿起点通道走到楼梯东侧，拿起红色小球，走过台阶到楼梯西侧，放下小球。',
    'target_green_cyl': '把楼梯东侧的绿色圆柱拿起来，跨过楼梯到西侧，放在地上。',
    'target_blue_cube': '请把楼梯东边的蓝色方块搬到台阶另一边，放到地上。',
    'start_green_ball': '请夹起起点的绿球，沿通道走到楼梯东侧，再跨过台阶，放在楼梯西侧。',
    'start_blue_ball': '拿起起点的蓝色小球，沿通道走到楼梯东侧，跨过楼梯去西侧，放到地面上。',
}
CASES = [(text, target) for target, text in DELIVERIES.items()] + [
    ('把起点的红球带过楼梯，放到另一侧。', 'start_red_ball'),
    ('小狗，能不能把出发点那颗红球叼起来，爬上再走下台阶，最后在对面放下？', 'start_red_ball'),
    ('楼梯东边的红球，帮我送到西边再放下来。', 'target_red_ball'),
    ('去楼梯东边抓取绿色圆柱，沿台阶走到西侧后，把它放下来。', 'target_green_cyl'),
    ('抓起蓝方块，走上台阶再走下去，到了另一边放在地上。', 'target_blue_cube'),
    ('小狗，帮我把绿球从起点带到楼梯西边放好，要从台阶上走。', 'start_green_ball'),
    ('从起点拿个蓝球，过了台阶放到对面。', 'start_blue_ball'),
    ('抓取红色小球，走过台阶到另一边的地面上，把球放在地上。', 'clarify'),
    ('把红球拿走。', 'clarify'),
    ('向前一米。', 'reject'),
    ('前进1米，再把起点红球送到楼梯西侧放下。', 'reject'),
    ('请把东侧的绿色圆柱和蓝色方块都搬到西侧。', 'reject'),
    ('不要拿起点的红球，去楼梯东侧。', 'navigate'),
    ('拿起起点的蓝色小球，过楼梯到西边，先别放下。', 'hold'),
]


def check_label(label, expected):
    if expected in DELIVERIES:
        verify_plan(dict(label=label, executable=True), expected)
        return
    corridor = dict(action='move', via='corridor', to='east')
    wanted = {
        'clarify': dict(intent='clarify', target=None, actions=[], issue='source'),
        'reject': dict(intent='reject', target=None, actions=[], issue='unsupported_task'),
        'navigate': dict(intent='navigate', target=None, actions=[corridor], issue=None),
        'hold': dict(intent='transport', target=dict(source='start', color='blue'), issue=None,
                     actions=[dict(action='pick'), corridor, dict(action='move', via='stairs', to='west')]),
    }
    if label != wanted[expected]:
        raise ValueError(f'Expected {expected}, got {label}')


def language_checks(port, output):
    errors = []
    with output.open('x') as stream:
        for text, expected in CASES:
            row = dict(text=text, expected=expected)
            try:
                row['label'] = parse_command(text, port)
                check_label(row['label'], expected)
            except (RuntimeError, ValueError) as error:
                row['error'] = str(error)
                errors.append(text)
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
            stream.flush()
    if errors:
        raise ValueError(f'Failed language checks: {errors}')
    return {'passed': len(CASES)}


def request_json(port, path, data=None, *, timeout=None):
    if timeout is None:
        timeout = SUBMISSION_TIMEOUT if path == '/semantic' else 10.
    connection = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
        connection.request('GET' if body is None else 'POST', path, body,
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        result = json.load(response)
        if response.status != 200:
            raise RuntimeError(f'{path} HTTP {response.status}: {result}')
        return result
    finally:
        connection.close()


def check_model(models, adapters):
    if not any(m.get('id') == ALIAS for m in models['data']):
        raise ValueError('The expected local maze model is unavailable')
    if (len(adapters) != 1 or adapters[0]['scale'] != 1.
            or (ROOT / adapters[0]['path']).resolve() != ADAPTER.resolve()):
        raise ValueError('The standard maze LoRA must be the only active adapter')


def model_command(backend, port):
    cuda = backend == 'cuda' or (backend == 'auto' and CUDA_SERVER.is_file()
                                 and shutil.which('nvidia-smi') and Path('/dev/nvidia0').exists())
    server = CUDA_SERVER if cuda else CPU_SERVER
    cmd = [str(server), '--offline', '-m', str(MODEL), '--lora', str(ADAPTER), '--host', '127.0.0.1',
           '--port', str(port), '--alias', ALIAS, '--no-webui', '--device', 'CUDA0' if cuda else 'none',
           '-ngl', '99' if cuda else '0', '--fit', 'off', '-t', '4', '--jinja', '--reasoning', 'off',
           '--parallel', '1', '-c', '2048']
    env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
    paths = [str(server.parent)]
    if cuda:
        paths.append(str(ROOT / '.local/cuda-12.8-runtime/lib'))
        env['CUDA_CACHE_DISABLE'] = '1'
    env['LD_LIBRARY_PATH'] = os.pathsep.join(paths + [env.get('LD_LIBRARY_PATH', '')])
    return cmd, env


def start_model(output, backend, port):
    """Start the local model, retrying CPU after an automatic CUDA load failure."""
    command, env = model_command(backend, port)
    attempts = [command]
    (output/'model-command.json').write_text(json.dumps(attempts, indent=2)+'\n')

    def spawn(cmd, child_env, log_mode):
        with (output/'model.log').open(log_mode) as stream:
            child = subprocess.Popen(cmd, cwd=ROOT, env=child_env, start_new_session=True,
                                     stdout=stream, stderr=subprocess.STDOUT)
        return child

    process = spawn(command, env, 'x')
    try:
        wait_for_server(process, port, '', ALIAS, 120.)
        return process
    except RuntimeError:
        automatic_cuda = (backend == 'auto' and '--device' in command
                          and command[command.index('--device')+1] != 'none')
        if not automatic_cuda:
            if process.poll() is None:
                stop_simulation(process)
            raise
        if process.poll() is None:
            stop_simulation(process)
        print('CUDA 模型启动失败，正在改用 CPU 后端重试；详情见 model.log。', flush=True)
        command, env = model_command('cpu', port)
        attempts.append(command)
        (output/'model-command.json').write_text(json.dumps(attempts, indent=2)+'\n')
        process = spawn(command, env, 'a')
        try:
            wait_for_server(process, port, '', ALIAS, 120.)
            return process
        except RuntimeError:
            if process.poll() is None:
                stop_simulation(process)
            raise


@contextmanager
def model_service(output, backend='auto', port=None):
    """Own only the loopback model process launched for this invocation."""
    process = None
    try:
        if port is None:
            port = loopback_port()
            process = start_model(output, backend, port)
        adapters = request_json(port, '/lora-adapters')
        check_model(request_json(port, '/v1/models'), adapters)
        (output/'adapters.json').write_text(json.dumps(adapters, indent=2)+'\n')
        yield port
    finally:
        if process is not None:
            stop_simulation(process)
