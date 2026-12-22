from types import SimpleNamespace
import time

from geometry_msgs.msg import Twist
from std_msgs.msg import String

from me332_project.hybrid_cmd_mux import HybridCommandMux


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def test_transition_mode_zeros_both_adapters_until_a_controller_is_selected():
    champ, rl = RecordingPublisher(), RecordingPublisher()
    command = Twist()
    command.linear.x = 0.2
    mux = SimpleNamespace(
        mode='rl', command=command, received_at=time.monotonic(),
        champ=champ, rl=rl,
    )
    mux.publish_zero = lambda: (champ.publish(Twist()), rl.publish(Twist()))

    HybridCommandMux.on_mode(mux, String(data='transition'))
    assert mux.mode == 'transition'
    assert mux.received_at is None
    assert champ.messages[-1].linear.x == 0.0
    assert rl.messages[-1].linear.x == 0.0

    HybridCommandMux.publish(mux)
    assert champ.messages[-1].linear.x == 0.0
    assert rl.messages[-1].linear.x == 0.0

    HybridCommandMux.on_mode(mux, String(data='champ'))
    HybridCommandMux.publish(mux)
    assert champ.messages[-1].linear.x == 0.0
    assert rl.messages[-1].linear.x == 0.0


def test_unknown_controller_mode_does_not_change_routing():
    champ, rl = RecordingPublisher(), RecordingPublisher()
    mux = SimpleNamespace(mode='champ', command=Twist(), received_at=None,
                          champ=champ, rl=rl, publish_zero=lambda: None)

    HybridCommandMux.on_mode(mux, String(data='typo'))

    assert mux.mode == 'champ'
