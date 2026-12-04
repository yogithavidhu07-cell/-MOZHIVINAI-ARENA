"""
Offline voice command recognition and parsing for MOZHIVINAI ARENA.

Recognized command format:
{
    "action": "play",
    "card": "knight",
    "placement": "bridge",
    "confidence": 0.92,
    "raw_text": "play knight at bridge",
    "valid": True
}
"""

import json
import os
import queue
import re
from pathlib import Path
from typing import Any

import sounddevice as sd
from rapidfuzz import fuzz, process
from vosk import KaldiRecognizer, Model


DEFAULT_MODEL_PATH = os.getenv(
    "VOSK_MODEL_PATH",
    str(Path("models") / "vosk-model-small-en-us-0.15"),
)

SAMPLE_RATE = 16000
MICROPHONE_DEVICE = 1
BLOCK_SIZE = 4000
DEFAULT_CONFIDENCE_THRESHOLD = 70

# Starter vocabulary. Add or modify cards and aliases as needed.
CARD_ALIASES = {
    "archers": ["archer", "archers"],
    "arrows": ["arrow", "arrows"],
    "baby dragon": ["baby dragon", "baby drago"],
    "balloon": ["balloon"],
    "barbarian barrel": ["barbarian barrel", "barrel"],
    "barbarians": ["barbarian", "barbarians"],
    "fireball": ["fireball", "fire ball"],
    "giant": ["giant"],
    "goblin barrel": ["goblin barrel"],
    "goblins": ["goblin", "goblins"],
    "knight": ["knight", "night"],
    "mini pekka": ["mini pekka", "mini pecka"],
    "musketeer": ["musketeer", "musket ear"],
    "pekka": ["pekka", "pecka"],
    "skeleton army": ["skeleton army", "skelly army"],
    "skeletons": ["skeleton", "skeletons"],
    "the log": ["the log", "log"],
    "witch": ["witch"],
}

PLACEMENT_ALIASES = {
    "left": ["left", "left side"],
    "right": ["right", "right side"],
    "center": ["center", "middle"],
    "bridge": ["bridge", "at bridge"],
    "left bridge": ["left bridge", "left side bridge"],
    "right bridge": ["right bridge", "right side bridge"],
    "behind king tower": ["behind king tower", "back"],
}

ACTION_ALIASES = {
    "play": ["play", "place", "deploy", "drop"],
    "defend": ["defend", "defense", "defence"],
    "attack": ["attack", "push"],
    "stop": ["stop", "cancel"],
}


def normalize_text(text: str) -> str:
    """Lowercase text and remove punctuation while preserving spaces."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _match_alias(
    phrase: str,
    alias_map: dict[str, list[str]],
    threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[str | None, float]:
    """Match a phrase to a canonical value using its known aliases."""
    normalized = normalize_text(phrase)
    if not normalized:
        return None, 0.0

    choices: dict[str, str] = {}
    for canonical, aliases in alias_map.items():
        for alias in aliases:
            choices[normalize_text(alias)] = canonical

    match = process.extractOne(
        normalized,
        choices.keys(),
        scorer=fuzz.WRatio,
    )

    if match is None:
        return None, 0.0

    matched_alias, score, _ = match
    if score < threshold:
        return None, score / 100.0

    return choices[matched_alias], score / 100.0


class VoiceEngine:
    """Offline Vosk speech recognition and command parser."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.model: Model | None = None

    def load_model(self) -> None:
        """Load the Vosk model from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Vosk model not found at: {self.model_path}\n"
                "Download and extract a Vosk model, then place it in the models folder "
                "or set the VOSK_MODEL_PATH environment variable."
            )

        self.model = Model(str(self.model_path))

    def parse_command(self, text: str) -> dict[str, Any]:
        """Parse recognized text into a structured command."""
        raw_text = text.strip()
        normalized = normalize_text(raw_text)

        result: dict[str, Any] = {
            "action": None,
            "card": None,
            "placement": None,
            "confidence": 0.0,
            "raw_text": raw_text,
            "valid": False,
        }

        if not normalized:
            return result

        # Find an action in the recognized phrase.
        action, action_score = _match_alias(
            normalized,
            ACTION_ALIASES,
            self.confidence_threshold,
        )

        # Try matching a card name against the full phrase first.
        card, card_score = _match_alias(
            normalized,
            CARD_ALIASES,
            self.confidence_threshold,
        )

        # If full-phrase matching fails, search for known card aliases
        # within the phrase.
        if card is None:
            for canonical, aliases in CARD_ALIASES.items():
                for alias in aliases:
                    alias_text = normalize_text(alias)
                    if re.search(
                        rf"\b{re.escape(alias_text)}\b",
                        normalized,
                    ):
                        card = canonical
                        card_score = 0.9
                        break
                if card is not None:
                    break

        # Look for a known placement phrase.
        placement, placement_score = _match_alias(
            normalized,
            PLACEMENT_ALIASES,
            self.confidence_threshold,
        )

        if placement is None:
            for canonical, aliases in PLACEMENT_ALIASES.items():
                for alias in aliases:
                    alias_text = normalize_text(alias)
                    if re.search(
                        rf"\b{re.escape(alias_text)}\b",
                        normalized,
                    ):
                        placement = canonical
                        placement_score = 0.9
                        break
                if placement is not None:
                    break

        # Avoid interpreting a card-only command as an action.
        if action is None and card is not None:
            action = "play"
            action_score = 0.75

        result.update(
            {
                "action": action,
                "card": card,
                "placement": placement,
                "confidence": round(
                    min(
                        score
                        for score in (
                            action_score if action else 1.0,
                            card_score if card else 1.0,
                            placement_score if placement else 1.0,
                        )
                    ),
                    2,
                ),
            }
        )

        # A command is valid only when an action is identified.
        # Play commands also require a recognized card.
        if action == "play":
            result["valid"] = card is not None
        elif action in {"defend", "attack", "stop"}:
            result["valid"] = True

        return result

    def recognize_audio(self, audio_data: bytes) -> str:
        """Recognize one audio buffer. The model must be loaded first."""
        if self.model is None:
            raise RuntimeError("Call load_model() before recognizing audio.")

        recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        recognizer.AcceptWaveform(audio_data)

        response = json.loads(recognizer.FinalResult())
        return response.get("text", "").strip()

    def listen_once(self, duration: float = 4.0) -> str:
        """Record from microphone device 1 and return recognized text."""
        if self.model is None:
            raise RuntimeError("Call load_model() before listening.")

        audio_queue: queue.Queue[bytes] = queue.Queue()

        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"Audio input warning: {status}")

            audio_queue.put(bytes(indata))

        recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)

        with sd.RawInputStream(
            device=MICROPHONE_DEVICE,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="int16",
            channels=1,
            callback=audio_callback,
        ):
            print(f"Listening for {duration:g} seconds... Speak now!")

            chunks = int(duration * SAMPLE_RATE / BLOCK_SIZE)

            for _ in range(chunks):
                data = audio_queue.get()
                recognizer.AcceptWaveform(data)

        response = json.loads(recognizer.FinalResult())
        return response.get("text", "").strip()


if __name__ == "__main__":
    engine = VoiceEngine()
    engine.load_model()

    print("Voice engine ready. Say a command.")
    recognized_text = engine.listen_once()

    print("Recognized:", recognized_text)
    print("Parsed command:")
    print(json.dumps(engine.parse_command(recognized_text), indent=2))