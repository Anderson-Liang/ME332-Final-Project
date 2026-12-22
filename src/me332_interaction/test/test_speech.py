from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import wave

from me332_interaction.speech import main, parse_transport, transcribe_wav


class TestTransportLanguage(unittest.TestCase):
    def test_natural_phrasing_and_stage_order(self):
        phrases = {
            "抓取红色小球，走过台阶到另一边的地面上，把球放在地上。": "red",
            "麻烦把藍色的積木拿起來，翻過樓梯，把它擱在另一側的地面上。": "blue",
            "请把绿色方块夹起来，再上下台阶到对面，然后把它放到地上。": "green",
            "把红球捡起来，从台阶过去，再放到另一头的平地上。": "red",
            "不要忘了把蓝块拾起来，上完楼梯下到对面，把它搁在地上。": "blue",
            "拿上绿 色 的球，越过石阶到另一侧，轻轻摆在地板上。": "green",
            "抓红色小球，走过台阶，到另外一边的地面上再把它放下吧。": "red",
        }
        for text, color in phrases.items():
            with self.subTest(text=text):
                self.assertEqual(
                    parse_transport(text),
                    {"kind": "transport", "color": color, "transcript": text},
                )

    def test_short_commands_can_leave_the_ground_implicit(self):
        phrases = {
            "取红块、过台阶、到对面放下": "red",
            "请帮我把红色方块拿起来，走过台阶到对面放下。": "red",
            "麻烦你帮我把绿色积木拿起来，走过楼梯到对面，再把它放下。": "green",
            "抓起蓝色方块，然后走过台阶到对面，请把它放下，谢谢。": "blue",
            "取藍塊，過了樓梯，去另一邊，再把它放下吧。": "blue",
            "请把绿色方块夹起来，跨过台阶，在对面轻轻放下来。": "green",
            "拿红球，走过台阶，到了另一侧就把球放下。": "red",
            "取红块，过台阶，到了对面以后再把红块放下。": "red",
            "取红块，过台阶，到了对面把它放到地上。": "red",
        }
        for text, color in phrases.items():
            with self.subTest(text=text):
                self.assertEqual(
                    parse_transport(text),
                    {"kind": "transport", "color": color, "transcript": text},
                )

    def test_short_commands_require_linked_pickup_crossing_and_release(self):
        denied = [
            "拿起盒子，过台阶，到对面再把红块放下",
            "取红块，放下，过台阶，到对面放下",
            "取红块，过台阶，没到对面就放下",
            "取红块，跨过门槛，绕开台阶，到对面放下",
            "取红块，躲过台阶，到对面放下",
            "取红块，过台阶，到对面看一下，再回来把它放到地上",
        ]
        for text in denied:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_transport(text)

    def test_incomplete_or_conflicting_inputs(self):
        denied = [
            "",
            "向前一米",
            "向前1米，抓起红块，跨过楼梯到对面放地上",
            "抓起红色方块，走过台阶到对面，再把它放在地上，然后前进一米",
            "取红块，过台阶，到对面放下，再向左走20厘米",
            "取红块，过台阶，到对面请不要放下，谢谢",
            "拿起一个球，越过台阶到对面，再放地上",
            "抓起红色或蓝色方块，越过台阶到对面，放在地上",
            "捡起红或绿方块，跨过楼梯到对面，搁在地上",
            "抓起红球，经过台阶到对面，不要放在地上",
            "抓起蓝球，别走台阶，去对面放地上",
            "抓起绿色方块，不走台阶，把它放到另一侧地板上",
            "抓起绿球，走过台阶，放到地上",
            "把红球拿起来，走到对面就放在地上",
            "把红球拿起，看看台阶，再放到对面地上",
            "把蓝块拿起来，走过台阶去对面，放在桌上",
            "先走过台阶到对面，拿起红色球，然后把球放地上",
            "捡起红球，放地上，再越过台阶去对面",
            "抓红色小球，走过台阶，到另外一边的桌上再把它放下吧。",
            "取红块，不过台阶，到对面放下",
            "取红块，还没有过台阶，到对面放下",
            "取红块，绕过台阶，到对面放下",
            "取红块，过台阶，放下",
            "取红块，过台阶，到对面桌上放下",
            "取红块，过台阶，到对面桌上把红块放下",
            "取红块，过台阶，到对面放在桌上",
            "过台阶，取红块，到对面放下",
            "取红块，到对面放下，再过台阶",
            "取红块，走过台阶，放到地上，然后到对面",
        ]
        for text in denied:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_transport(text)

    def test_observed_pickup_substitution_keeps_raw_transcript(self):
        raw = "麻烦 架起 蓝色 积木 跨过 楼梯 去 另一边 最后 把 积木 母亲 摆 在 平地 上"
        self.assertEqual(
            parse_transport(raw),
            {"kind": "transport", "color": "blue", "transcript": raw},
        )
        denied = [
            "架起蓝色梯子，跨过楼梯去另一边，摆在平地上",
            "架起一座桥，跨过台阶到对面，把红色球放在地上",
            "不要架起蓝色积木，跨过楼梯去另一边，摆在平地上",
        ]
        for text in denied:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_transport(text)


class TestWavInput(unittest.TestCase):
    def write_wave(self, path, sample_rate=16_000, channels=1):
        with wave.open(str(path), "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(b"\0\0" * channels * 5000)

    def test_wrong_format_rejected_before_model_load(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.wav"
            self.write_wave(path, sample_rate=48_000)
            with self.assertRaisesRegex(ValueError, "16000 Hz"):
                transcribe_wav(path, Path(temp) / "missing_model")
            self.write_wave(path, channels=2)
            with self.assertRaisesRegex(ValueError, "mono"):
                transcribe_wav(path, Path(temp) / "missing_model")

    def test_cli_only_publishes_a_valid_recipe_once(self):
        args = ["--audio", "test.wav", "--model", "test-model"]
        publish = Mock()
        output = StringIO()
        with patch("me332_interaction.speech._publish_request", publish):
            with patch(
                "me332_interaction.speech.transcribe_wav",
                side_effect=["不要捡红球", "拿起红球，跨过台阶到对面，把它放在地面上"],
            ), redirect_stdout(output), redirect_stderr(StringIO()):
                self.assertEqual(main(args), 1)
                publish.assert_not_called()
                self.assertEqual(main(args), 0)
        publish.assert_called_once()
        self.assertEqual(json.loads(publish.call_args.args[0]), json.loads(output.getvalue()))
