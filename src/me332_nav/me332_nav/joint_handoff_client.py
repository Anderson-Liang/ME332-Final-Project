"""Token-scoped asynchronous handshake with the CHAMP trajectory proxy."""
import json
from time import monotonic
from uuid import uuid4

from std_msgs.msg import String


class JointHandoffClient:
    def __init__(self, node):
        self.publisher = node.create_publisher(String, '/me332/champ/handoff_request', 10)
        self.subscription = node.create_subscription(
            String, '/me332/champ/handoff_status', self.receive, 10)
        self.token = self.target = self.phase = None
        self.received = 0.
        self.cancelled = False

    def receive(self, message):
        try:
            status = json.loads(message.data)
            if status.get('token') == self.token:
                self.phase = status['phase']
                self.received = monotonic()
        except (ValueError, KeyError, TypeError):
            pass

    def send(self, action):
        if self.token is not None:
            self.publisher.publish(String(data=json.dumps(dict(token=self.token, action=action))))

    def begin(self, target):
        self.token, self.target = uuid4().hex, target
        self.phase, self.received, self.cancelled = None, 0., False
        self.send('hold')

    def fresh(self):
        if self.phase == 'error':
            raise RuntimeError('CHAMP joint handoff reported a clock or trajectory error')
        return not self.cancelled and monotonic()-self.received <= 2.5

    def prepared(self):
        self.send('hold')
        return self.fresh() and self.phase == 'prepared'

    def settled(self):
        if self.cancelled:
            return False
        if self.target == 'rl':
            return self.fresh() and self.phase == 'prepared'
        self.send('release')
        return self.fresh() and self.phase == 'settled'

    def cancel(self):
        self.cancelled = True
        self.send('abort')
