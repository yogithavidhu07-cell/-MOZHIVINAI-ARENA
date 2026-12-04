import unittest

from voice_engine import VoiceEngine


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
        self.assertEqual(result["card"], "fireball")
        self.assertEqual(result["placement"], "bridge")

    def test_card_alias(self):
        result = self.engine.parse_command("play night")
        self.assertEqual(result["card"], "knight")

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


if __name__ == "__main__":
    unittest.main()