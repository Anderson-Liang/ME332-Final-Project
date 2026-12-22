"""Text-only language validation must use the standard maze model and adapter."""
import json
import pytest

import maze_language as language
from me332_interaction import maze_semantics


def test_cold_cpu_decode_budget_fits_inside_the_text_submission_deadline(monkeypatch):
    observed = []
    text = '向前一米。'

    def predict(messages, port, key, alias, timeout):
        observed.append(timeout)
        return maze_semantics.Prediction(dict(intent='reject', target=None, actions=[],
                                               issue='unsupported_task'))

    monkeypatch.setattr(maze_semantics, 'predict', predict)
    language.parse_command(text, 38191)
    # A cold start measured ~32 s of prompt evaluation and about 2 tokens/s.
    assert 120 <= observed[0] < language.SUBMISSION_TIMEOUT <= 210


@pytest.mark.parametrize('backend,device,layers', [('cpu', 'none', '0'), ('cuda', 'CUDA0', '99')])
def test_offline_service_loads_the_local_maze_adapter_only_on_loopback(backend, device, layers):
    command, _ = language.model_command(backend, 19181)
    assert '--offline' in command and '--no-webui' in command
    for key, value in (('--host', '127.0.0.1'), ('--port', '19181'), ('-ngl', layers),
                       ('--device', device), ('--alias', 'standard-maze-qwen'),
                       ('--lora', str(language.ADAPTER)), ('-m', str(language.MODEL))):
        assert command[command.index(key)+1] == value


def test_auto_model_service_retries_on_cpu_when_cuda_startup_fails(tmp_path, monkeypatch):
    from unittest.mock import Mock

    calls = []
    processes = [Mock(pid=101, returncode=1), Mock(pid=102, returncode=None)]
    monkeypatch.setattr(language, 'model_command', lambda backend, port: (
        calls.append(backend) or ([backend, '--device', 'CUDA0' if backend == 'auto' else 'none'], {})))
    monkeypatch.setattr(language, 'loopback_port', lambda: 19181)
    monkeypatch.setattr(language.subprocess, 'Popen', lambda *args, **kwargs: processes.pop(0))
    readiness = iter([RuntimeError('CUDA out of memory'), None])

    def wait(process, port, key, alias, timeout):
        result = next(readiness)
        if result:
            raise result

    monkeypatch.setattr(language, 'wait_for_server', wait)
    monkeypatch.setattr(language, 'stop_simulation', lambda process: None)
    monkeypatch.setattr(language, 'request_json', lambda port, path: (
        {'data': [{'id': language.ALIAS}]} if path == '/v1/models' else
        [{'path': str(language.ADAPTER.relative_to(language.ROOT)), 'scale': 1.}] ))
    with language.model_service(tmp_path, 'auto') as port:
        assert port == 19181
    assert calls == ['auto', 'cpu']
    attempts = json.loads((tmp_path/'model-command.json').read_text())
    assert attempts == [['auto', '--device', 'CUDA0'], ['cpu', '--device', 'none']]


def test_missing_wrong_or_disabled_adapter_cannot_pass_as_an_active_one():
    models = {'data': [{'id': 'standard-maze-qwen'}]}
    adapter = {'path': str(language.ADAPTER.relative_to(language.ROOT)), 'scale': 1.}
    language.check_model(models, [adapter])
    for wrong in ([], [dict(adapter, scale=0.)], [dict(adapter, path='other.gguf')],
                  [adapter, dict(adapter, path='other.gguf')]):
        with pytest.raises(ValueError):
            language.check_model(models, wrong)
    with pytest.raises(ValueError):
        language.check_model({'data': [{'id': 'other'}]}, [adapter])


def test_negative_and_ambiguous_phrases_must_never_be_executable():
    for case, issue in (('clarify', 'source'), ('reject', 'unsupported_task')):
        label = dict(intent=case, issue=issue, target=None, actions=[])
        language.check_label(label, case)
        for bad in (dict(label, actions=[dict(action='pick')]), dict(label, issue=None),
                    dict(label, target=dict(color='blue', source='start'))):
            with pytest.raises(ValueError):
                language.check_label(bad, case)


@pytest.mark.parametrize('text,source,accept', [
    ('抓取红色小球，走过台阶到另一边的地面上，把球放在地上。', 'east', False),
    ('请拿红球到起点。', 'start', False),
    ('把红球送去楼梯东侧', 'east', False),
    ('从楼梯东侧拿起红色的球，带过台阶', 'start', False),
    ('小狗，把起点那颗红球带去楼梯东侧', 'start', True),
    ('先走到台阶右侧，抓取红色小球，带到西侧放下', 'east', True),
    ('请拿楼梯旁的红球', 'east', True),
    ('拿红球，起始区的那颗', 'start', True),
    ('把红球（取物区那颗）带过楼梯', 'east', True),
])
def test_model_cannot_guess_the_source_of_a_red_ball(monkeypatch, text, source, accept):
    label = dict(intent='transport', target=dict(source=source, color='red'), issue=None,
                 actions=[dict(action='pick')])
    monkeypatch.setattr(maze_semantics, 'predict', lambda *_: maze_semantics.Prediction(label))
    expected = label if accept else dict(intent='clarify', target=None, issue='source', actions=[])
    assert language.parse_command(text, 38191) == expected


def test_user_saying_do_not_place_keeps_the_object_in_hand():
    label = dict(intent='transport', target=dict(color='blue', source='start'), issue=None,
                 actions=[dict(action='pick'), dict(action='move', via='corridor', to='east'),
                          dict(action='move', via='stairs', to='west')])
    language.check_label(label, 'hold')
    label['actions'].append(dict(action='place', at='west'))
    with pytest.raises(ValueError):
        language.check_label(label, 'hold')


@pytest.mark.parametrize('text', [
    '请把东侧的绿色圆柱和蓝色方块都搬到西侧。',
    '取起点的绿球、蓝球，过台阶放到对面。',
    '拿起点的绿球和楼梯东侧的红球，依次送到西侧。',
    '把两颗绿球放在地上。',
    '先后退两步，然后拿起点的绿球。',
    '拿起绿球再向前走 ０.５ 米。',
])
def test_model_cannot_silently_drop_a_second_target_or_a_distance(monkeypatch, text):
    seen = []

    def incomplete(messages, *_):
        seen.append(messages[-1]['content'])
        return maze_semantics.Prediction(dict(intent='transport', target=dict(source='start', color='green'),
                                              issue=None, actions=[dict(action='pick')]))

    monkeypatch.setattr(maze_semantics, 'predict', incomplete)
    language.check_label(language.parse_command(text, 38191), 'reject')
    assert seen == [text]


@pytest.mark.parametrize('text', [
    '不要红球，改拿起点的绿球。',
    '刚才说拿蓝色小球，改一下，请拿绿色小球。',
    '请拿起点的绿球，先别放下。',
])
def test_single_target_with_negation_or_correction_is_allowed(monkeypatch, text):
    label = dict(intent='transport', target=dict(source='start', color='green'), issue=None,
                 actions=[dict(action='pick')])
    monkeypatch.setattr(maze_semantics, 'predict', lambda *_: maze_semantics.Prediction(label))
    assert language.parse_command(text, 38191) == label
