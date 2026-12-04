import unittest

from unittest.mock import Mock, patch
from voice_engine import CARD_ALIASES, CARD_NAMES, VoiceEngine


class TestVoiceEngineParser(unittest.TestCase):
    def setUp(self):
        # Parsing text does not require loading the Vosk model.
        self.engine = VoiceEngine()

    def test_play_card(self):
        result = self.engine.parse_command("play knight")

        self.assertEqual(result["action"], "play")
        self.assertEqual(result["card"], "knight")
        self.assertTrue(result["valid"])

    def test_card_with_placement(self):
        result = self.engine.parse_command("play fireball at bridge")

        self.assertEqual(result["action"], "play")
        self.assertEqual(result["card"], "fireball")
        self.assertEqual(result["placement"], "bridge")
        self.assertTrue(result["valid"])

    def test_card_alias(self):
        result = self.engine.parse_command("play night")

        self.assertEqual(result["card"], "knight")
        self.assertTrue(result["valid"])

    def test_hero_card_resolves_to_base_card(self):
        result = self.engine.parse_command("play hero knight")

        self.assertEqual(result["card"], "knight")
        self.assertTrue(result["valid"])

    def test_evolved_card_resolves_to_base_card(self):
        result = self.engine.parse_command("play evolved knight")

        self.assertEqual(result["card"], "knight")
        self.assertTrue(result["valid"])

    def test_evolution_card_resolves_to_base_card(self):
        result = self.engine.parse_command("play evolution knight")

        self.assertEqual(result["card"], "knight")
        self.assertTrue(result["valid"])

    def test_card_name_without_action_defaults_to_play(self):
        result = self.engine.parse_command("knight")

        self.assertEqual(result["action"], "play")
        self.assertEqual(result["card"], "knight")
        self.assertTrue(result["valid"])

    def test_defend_command(self):
        result = self.engine.parse_command("defend")

        self.assertEqual(result["action"], "defend")
        self.assertTrue(result["valid"])

    def test_attack_command(self):
        result = self.engine.parse_command("attack")

        self.assertEqual(result["action"], "attack")
        self.assertTrue(result["valid"])

    def test_stop_command(self):
        result = self.engine.parse_command("stop")

        self.assertEqual(result["action"], "stop")
        self.assertTrue(result["valid"])

    def test_unknown_card_is_not_guessed(self):
        result = self.engine.parse_command("play unknowncard")

        self.assertIsNone(result["card"])
        self.assertFalse(result["valid"])

    def test_empty_text(self):
        result = self.engine.parse_command("")

        self.assertFalse(result["valid"])
        self.assertIsNone(result["action"])
        self.assertIsNone(result["card"])

    def test_raw_text_is_preserved(self):
        text = "Play Knight at Bridge"
        result = self.engine.parse_command(text)

        self.assertEqual(result["raw_text"], text)

    def test_result_has_expected_keys(self):
        result = self.engine.parse_command("play knight")

        expected_keys = {
            "action",
            "card",
            "placement",
            "confidence",
            "raw_text",
            "valid",
        }

        self.assertEqual(set(result.keys()), expected_keys)

    def test_confidence_is_between_zero_and_one(self):
        result = self.engine.parse_command("play knight")

        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_card_roster_contains_representative_cards(self):
        expected_cards = {
            "archers",
            "fireball",
            "hog rider",
            "knight",
            "mini pekka",
            "goblin barrel",
            "archer queen",
            "little prince",
        }

        self.assertTrue(expected_cards.issubset(set(CARD_NAMES)))

    def test_card_alias_map_contains_base_cards(self):
        expected_cards = {
            "archers",
            "fireball",
            "hog rider",
            "knight",
            "mini pekka",
            "goblin barrel",
        }

        self.assertTrue(expected_cards.issubset(set(CARD_ALIASES)))

    def test_card_aliases_include_canonical_names(self):
        for canonical_card, aliases in CARD_ALIASES.items():
            with self.subTest(card=canonical_card):
                self.assertIn(canonical_card, aliases)


if __name__ == "__main__":
    unittest.main()

class TestVoiceEngineRecognition(unittest.TestCase):
    def test_recognize_audio_returns_text_from_vosk(self):
        engine = VoiceEngine()
        engine.model = Mock()  # Simulate a loaded Vosk model

        mock_recognizer = Mock()
        mock_recognizer.FinalResult.return_value = '{"text": "play knight"}'

        with patch(
            "voice_engine.KaldiRecognizer",
            return_value=mock_recognizer,
        ):
            result = engine.recognize_audio(b"fake audio bytes")

        self.assertEqual(result, "play knight")
        mock_recognizer.AcceptWaveform.assert_called_once_with(
            b"fake audio bytes"
        )
        mock_recognizer.FinalResult.assert_called_once()

    def test_recognize_audio_requires_loaded_model(self):
        engine = VoiceEngine()

        with self.assertRaises(RuntimeError):
            engine.recognize_audio(b"fake audio bytes")