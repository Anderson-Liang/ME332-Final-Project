"""Hand selection buttons for the Osmo gesture preview."""

from .gesture_tap_preview import BACKGROUND, GREEN, WHITE, _draw_status, _status_font


_BUTTONS = (
    ("left", "左手控制  1", (654, 12), (792, 48)),
    ("right", "右手控制  2", (802, 12), (940, 48)),
)
_SHORTCUTS = {ord("1"): "left", ord("2"): "right"}
_INACTIVE_FILL = (60, 47, 35)
_INACTIVE_BORDER = (112, 98, 82)


class HandControls:
    def __init__(self, cv2):
        self.cv2 = cv2
        self.selected: str | None = None

    def key(self, key):
        side = _SHORTCUTS.get(key)
        if side is not None:
            self.selected = side

    def mouse(self, event, x, y, flags, param):
        if event != self.cv2.EVENT_LBUTTONDOWN:
            return
        for side, _, (left, top), (right, bottom) in _BUTTONS:
            if left <= x <= right and top <= y <= bottom:
                self.selected = side
                return

    def draw(self, canvas):
        font = _status_font()
        for side, label, upper, lower in _BUTTONS:
            selected = self.selected == side
            fill, outline, text = (GREEN, GREEN, BACKGROUND) if selected else (
                _INACTIVE_FILL, _INACTIVE_BORDER, WHITE,
            )
            self.cv2.rectangle(canvas, upper, lower, fill, -1)
            self.cv2.rectangle(canvas, upper, lower, outline, 1, self.cv2.LINE_AA)
            left, top = upper
            right, bottom = lower
            origin = (round((left + right - font.getlength(label)) / 2), (top + bottom) // 2 + 7)
            _draw_status(canvas, label, origin, text)
