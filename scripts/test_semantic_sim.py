"""Checks for model plans crossing the simulation boundary."""
import math
import unittest

import semantic_sim as sim
from evaluate_combined_speech_sft import (
    STANDARD, schema_matches,
)
import json
import standard_maze_speech as maze
from me332_interaction.maze_semantics import STANDARD_MOTION
from me332_interaction import standard_maze


class PlanTests(unittest.TestCase):
    def test_command_request_preserves_transcript_and_validates_motion_examples(self):
        self.assertTrue(hasattr(maze, 'command_messages'), 'command request builder is missing')
        text = '取起点红球并走到楼梯东侧'
        messages = maze.command_messages(text)
        self.assertEqual(messages[0], {'role': 'system', 'content': maze.COMMAND_PROMPT})
        self.assertEqual(messages[-1], {'role': 'user', 'content': text})
        for index in range(2, len(messages)-1, 2):
            label = json.loads(messages[index]['content'])
            self.assertTrue(schema_matches(label, STANDARD_MOTION))

    def test_rotation_action_is_supported_by_the_motion_schema_and_compiler(self):
        label = dict(intent='navigate', target=None, issue=None,
                     actions=[dict(action='rotate', direction='left', degrees=90)])
        self.assertTrue(schema_matches(label, STANDARD_MOTION))
        self.assertEqual(sim.compile_plan(label), [label['actions'][0]])

    def test_standard_dataset_schema_still_excludes_rotation(self):
        label = dict(intent='navigate', target=None, issue=None,
                     actions=[dict(action='rotate', direction='left', degrees=90)])
        self.assertFalse(schema_matches(label, STANDARD))

    def test_moves_expand_intermediate_corridor_and_reverse(self):
        self.assertEqual(sim.route_points('start', 'east', 'corridor'), [(0, -3.6), (-1.105, -3.6)])
        self.assertEqual(sim.route_points('east', 'start', 'corridor'), [(0, -3.6), (0, 0)])

    def test_unknown_edge_cannot_be_executed(self):
        with self.assertRaises(ValueError):
            sim.route_points('start', 'goal', 'stairs')

    def test_pick_without_place_retains_cargo(self):
        label = dict(intent='transport', target=dict(source='start', color='red'),
                     actions=[dict(action='pick'), dict(action='move', via='corridor', to='east')], issue=None)
        self.assertEqual([s['action'] for s in sim.compile_plan(label)], ['pick', 'move'])

    def test_invalid_action_sequence_cannot_be_compiled(self):
        label = dict(intent='transport', target=dict(source='east', color='blue'),
                     actions=[dict(action='pick')], issue=None)
        with self.assertRaises(ValueError):
            sim.compile_plan(label)

    def test_clarification_never_produces_execution(self):
        with self.assertRaises(ValueError):
            sim.compile_plan(dict(intent='clarify', target=None, actions=[], issue='source'))

    def test_state_is_checked_before_start(self):
        sim.check_start((0.02, -0.01, .35, 0), 'empty', 'idle', .1)
        for pose, held, gait, age in [((1, 0, .35, 0), 'empty', 'idle', .1),
                                      ((0, 0, .35, 0), 'ball', 'idle', .1),
                                      ((0, 0, .35, 0), 'empty', 'blocked:tilt', .1),
                                      ((0, 0, .35, 0), 'empty', 'idle', 4)]:
            with self.assertRaises(ValueError):
                sim.check_start(pose, held, gait, age)

    def test_east_target_docks_face_each_staggered_object(self):
        for color in ('red', 'green', 'blue'):
            with self.subTest(color=color):
                x, y, yaw = sim.pickup_dock('east', color)
                _, _, target = standard_maze.OBJECTS['east', color]
                dx, dy = target[0] - x, target[1] - y
                forward = math.cos(yaw) * dx + math.sin(yaw) * dy
                lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
                self.assertGreaterEqual(forward, .47 - 1e-9)
                self.assertLessEqual(forward, (.63 if color == 'green' else .57) + 1e-9)
                self.assertLessEqual(abs(lateral), .21 + 1e-9)
                directions = {'red': math.pi, 'green': -math.pi/2, 'blue': math.atan2(-.47, -.21)}
                self.assertAlmostEqual(yaw, directions[color])

    def test_carrying_requires_fresh_feedback_for_the_expected_object(self):
        sim.check_cargo('start_red_ball', 'start_red_ball', .1)
        sim.check_cargo(None, 'empty', 5)
        for actual, age in [('empty', .1), ('start_blue_ball', .1), ('start_red_ball', 3)]:
            with self.subTest(actual=actual, age=age), self.assertRaises(RuntimeError):
                sim.check_cargo('start_red_ball', actual, age)


if __name__ == '__main__':
    unittest.main()
