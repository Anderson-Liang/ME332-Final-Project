"""Block unsupported in-place turning instructions before they reach execution."""

import re
import unicodedata


_NORMALIZE = str.maketrans('轉順時針', '转顺时针')
_VERB = r'旋?转(?!身[区点]|运|移|交|送)(?:动|身)?'
_TURN = re.compile(
    r'(?P<negated>禁止|不要|不能|不许|不准|不用|不必|不需要|别|勿|不)?'
    r'(?:让机器人|再|原地|向|往|朝|按|继续)*'
    rf'(?:(?P<clock>逆时针|顺时针)(?:方向)?(?:原地)?(?:{_VERB})?'
    rf'|(?P<side>左|右)(?:原地)?(?:{_VERB}|(?=[\d百十半]))'
    rf'|{_VERB})'
)


def reject_unsupported_turns(text: str, label: dict) -> dict:
    """Replace executable plans containing explicit turns with a rejection."""
    if label['intent'] not in ('navigate', 'transport'):
        return label

    normalized = ''.join(unicodedata.normalize('NFKC', text).split()).translate(_NORMALIZE)
    if any(not match['negated'] for match in _TURN.finditer(normalized)):
        return dict(intent='reject', target=None, actions=[], issue='unsupported_task')
    return label
