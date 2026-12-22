from http import client
from io import BytesIO
import json
from unittest.mock import Mock

import pytest

from me332_interaction.semantic import SemanticParser


TRANSCRIPT = '请把蓝色的方块拿起来，走过台阶到对面，再把它放到地上。'
TRANSPORT = {
    'kind': 'transport', 'color': 'blue',
    'actions': ['pick', 'cross_stairs', 'place'], 'placement': 'far_side_ground',
}
KEEP_HELD = {
    'kind': 'transport', 'color': 'red', 'actions': ['pick', 'cross_stairs'], 'placement': None,
}
REJECT = {'kind': 'reject', 'color': None, 'actions': [], 'placement': None}


@pytest.fixture
def backend(monkeypatch):
    connection = Mock()
    connect = Mock(return_value=connection)
    monkeypatch.setattr(client, 'HTTPConnection', connect)
    return connect, connection


def respond(connection, content, status=200, finish_reason='stop'):
    body = json.dumps({
        'choices': [{
            'message': {'role': 'assistant', 'content': content},
            'finish_reason': finish_reason,
        }],
    }).encode()
    response = BytesIO(body)
    response.status = status
    connection.getresponse.return_value = response


def test_parse_posts_authenticated_local_request_with_constrained_output(backend):
    connect, connection = backend
    respond(connection, json.dumps({'intent': 'place', 'color': 'blue'}))

    assert SemanticParser(8091, 'test-key').parse(TRANSCRIPT) == TRANSPORT

    connect.assert_called_once_with('127.0.0.1', 8091, timeout=90)
    method, path = connection.request.call_args.args
    request = connection.request.call_args.kwargs
    assert (method, path) == ('POST', '/v1/chat/completions')
    assert request['headers'] == {
        'Authorization': 'Bearer test-key', 'Content-Type': 'application/json',
    }
    body = json.loads(request['body'])
    assert [message['role'] for message in body['messages']] == ['system', 'user']
    assert body['messages'][1]['content'] == TRANSCRIPT
    assert body['chat_template_kwargs'] == {'enable_thinking': False}
    assert (body['temperature'], body['max_tokens'], body['seed'], body['stream']) == (0, 35, 42, False)
    assert body['response_format'] == {
        'type': 'json_schema',
        'json_schema': {
            'name': 'intent_color',
            'strict': True,
            'schema': {
                'type': 'object',
                'properties': {
                    'intent': {'enum': ['hold', 'place', 'reject']},
                    'color': {'enum': ['red', 'green', 'blue', None]},
                },
                'required': ['intent', 'color'],
                'additionalProperties': False,
            },
        },
    }


@pytest.mark.parametrize(('text', 'intent', 'color', 'expected'), [
    ('取红块过台阶。', 'hold', 'red', KEEP_HELD),
    ('取红块过台阶到对面，不要放下。', 'hold', 'red', KEEP_HELD),
    ('  夾取藍塊，過台階放下。  ', 'place', 'blue', TRANSPORT),
    ('夹取蓝块过台阶到对面放下。', 'place', 'blue', TRANSPORT),
    ('红色不对，换绿色的，拿过去越过台阶。', 'hold', 'green', {**KEEP_HELD, 'color': 'green'}),
    ('夹取蓝块过台阶放到桌上。', 'reject', None, REJECT),
    ('取红块，别过台阶。', 'reject', None, REJECT),
    ('别取红块，过台阶不要放下。', 'reject', None, REJECT),
    ('对面放下。', 'reject', None, REJECT),
])
def test_parse_uses_model_output_for_the_unmodified_transcript(backend, text, intent, color, expected):
    connect, connection = backend
    respond(connection, json.dumps({'intent': intent, 'color': color}))

    assert SemanticParser(8091, 'test-key').parse(text) == expected
    connect.assert_called_once()
    assert json.loads(connection.request.call_args.kwargs['body'])['messages'][-1] == {
        'role': 'user', 'content': text,
    }


@pytest.mark.parametrize(('intent', 'color'), [('reject', 'blue'), ('hold', None), ('place', None)])
def test_parse_returns_canonical_rejection_without_a_valid_intent_and_color(backend, intent, color):
    _, connection = backend
    respond(connection, json.dumps({'intent': intent, 'color': color}))

    assert SemanticParser(8091, 'test-key').parse(TRANSCRIPT) == REJECT


@pytest.mark.parametrize('content', [
    'incomplete json',
    '[]',
    json.dumps({'intent': 'reject'}),
    json.dumps({'intent': 'place', 'color': 'yellow'}),
    json.dumps({'intent': 'drop', 'color': 'blue'}),
    json.dumps({'intent': 'hold', 'color': 'blue', 'actions': 'pick'}),
])
def test_parse_reports_invalid_structured_output(backend, content):
    _, connection = backend
    respond(connection, content)

    with pytest.raises(RuntimeError, match='invalid response'):
        SemanticParser(8091, 'test-key').parse(TRANSCRIPT)


def test_parse_reports_unavailable_model(backend):
    _, connection = backend
    connection.request.side_effect = TimeoutError

    with pytest.raises(RuntimeError, match='local model'):
        SemanticParser(8091, 'test-key').parse(TRANSCRIPT)


def test_parse_reports_http_failure_without_using_its_response_body(backend):
    _, connection = backend
    respond(connection, json.dumps({'intent': 'place', 'color': 'blue'}), status=401)

    with pytest.raises(RuntimeError, match='HTTP 401'):
        SemanticParser(8091, 'test-key').parse(TRANSCRIPT)


def test_parse_reports_truncated_response(backend):
    _, connection = backend
    respond(connection, json.dumps({'intent': 'place', 'color': 'blue'}), finish_reason='length')

    with pytest.raises(RuntimeError, match='invalid response'):
        SemanticParser(8091, 'test-key').parse(TRANSCRIPT)


@pytest.mark.parametrize('text', ['', ' \t ', None])
def test_parse_rejects_empty_or_nontext_input_locally(backend, text):
    connect, _ = backend
    with pytest.raises(ValueError):
        SemanticParser(8091, 'test-key').parse(text)

    connect.assert_not_called()
