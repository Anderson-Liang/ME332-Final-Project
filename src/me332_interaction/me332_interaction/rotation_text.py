"""Cross-check the standard-maze model's rotations against the confirmed transcript."""

import re
import unicodedata


_NORMALIZE = str.maketrans('零〇一二两三四五六七八九轉順時針負−', '001223456789转顺时针负-')
_DIRECTION = {'左': 'left', '右': 'right', '逆时针': 'left', '顺时针': 'right'}
# A maze landmark such as 转身区 or 转身点 is not a turn instruction.
_VERB = r'旋?转(?!身[区点]|运|移|交|送)(?:动|身)?'
_TURN = re.compile(
    r'(?P<negated>禁止|不要|不能|不许|不准|不用|不必|不需要|别|勿|不)?'
    r'(?:让机器人|再|原地|向|往|朝|按|继续)*'
    rf'(?:(?P<clock>逆时针|顺时针)(?:方向)?(?:原地)?(?:{_VERB})?'
    rf'|(?P<side>左|右)(?:原地)?(?:{_VERB}|(?=[\d百十半]))'
    rf'|{_VERB})'
)
_ANGLE = re.compile(r'个?(?P<number>[-负+]?[\d百十]+(?:[.点]\d+)?|半)(?P<unit>度|°|圈半?|周)')


def _degrees(match):
    number, unit = match['number'].replace('点', '.'), match['unit']
    if number == '半':
        value = 0.5
    else:
        # Chinese digits have already been translated, leaving only place values.
        integer, _, fraction = number.partition('.')
        if '百' in integer or '十' in integer:
            parts = re.fullmatch(r'(?:(\d)百)?0?(?:(\d?)十)?(\d)?', integer)
            if not parts:
                raise ValueError('Invalid angle')
            hundreds, tens, ones = parts.groups('0')
            integer = str(100 * int(hundreds) + 10 * int(tens or '1') + int(ones))
        value = float(f'{integer}.{fraction}')
    if unit in ('圈', '圈半', '周'):
        value = (value + (0.5 if unit == '圈半' else 0)) * 360
    return value


def _blocked(issue):
    intent = 'clarify' if issue in ('direction', 'angle') else 'reject'
    return dict(intent=intent, target=None, actions=[], issue=issue)


def validate_rotation_text(text: str, label: dict) -> dict:
    """Only veto a schema-validated label. Never add, change or reorder actions."""
    if label['intent'] not in ('navigate', 'transport'):
        return label
    text = ''.join(unicodedata.normalize('NFKC', text).split()).translate(_NORMALIZE)
    requested = []
    for turn in _TURN.finditer(text):
        if turn['negated']:
            continue
        # Matching immediately after each verb prevents an adjacent turn supplying
        # a missing angle, e.g. "先左转90度再右转".
        angle = _ANGLE.match(text, turn.end())
        if not angle:
            return _blocked('angle')
        try:
            degrees = _degrees(angle)
        except ValueError:
            return _blocked('unsupported_task')
        if not 1 <= degrees <= 360:
            return _blocked('unsupported_task')
        direction = turn['clock'] or turn['side']
        if not direction:
            return _blocked('direction')
        requested.append((_DIRECTION[direction], degrees))

    rotations = [(a['direction'], a['degrees']) for a in label['actions'] if a['action'] == 'rotate']
    return label if rotations == requested else _blocked('contradiction')
