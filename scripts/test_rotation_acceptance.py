import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import rotation_acceptance as acceptance


class HarnessReadinessTests(unittest.TestCase):
    def setUp(self):
        self.harness = acceptance.RotationAcceptance.__new__(acceptance.RotationAcceptance)
        self.harness.state_url = 'http://127.0.0.1:18765/state'

    def check_state(self, state):
        with patch.object(acceptance.urlrequest, 'urlopen', return_value=io.BytesIO(json.dumps(state).encode())):
            return self.harness.reset_is_complete()

    def test_fresh_feedback_during_reset_cannot_start_rotation(self):
        self.assertFalse(self.check_state(dict(phase='resetting', busy=True, gait='idle', held='empty')))
        self.assertFalse(self.check_state(dict(phase='idle', busy=True, gait='idle', held='empty')))
        self.assertFalse(self.check_state(dict(phase='idle')))
        self.assertTrue(self.check_state(dict(phase='idle', busy=False)))

    def test_missing_or_invalid_state_is_not_ready(self):
        with patch.object(acceptance.urlrequest, 'urlopen', side_effect=OSError('not listening')):
            self.assertFalse(self.harness.reset_is_complete())
        with patch.object(acceptance.urlrequest, 'urlopen', return_value=io.BytesIO(b'not json')):
            self.assertFalse(self.harness.reset_is_complete())

    def test_nested_launch_sessions_are_included_in_cleanup(self):
        process_table = '10 1 10\n11 10 11\n12 11 11\n13 12 13\n14 1 14\n'
        with patch.object(acceptance.subprocess, 'check_output', return_value=process_table), patch.object(acceptance.os, 'getpgrp', return_value=99):
            self.assertEqual(acceptance.descendant_groups(10), {10, 11, 13})

    def test_current_sources_have_recorded_hashes(self):
        manifest = acceptance.source_manifest()
        self.assertEqual(len(manifest['commit']), 40)
        self.assertEqual(len(manifest['source_sha256']['scripts/rotation_acceptance.py']), 64)
        self.assertIn('src/me332_project/me332_project/semantic_robot.py', manifest['source_sha256'])
