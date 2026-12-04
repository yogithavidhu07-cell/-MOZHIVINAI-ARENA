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


# Base card names. Hero and Evolution forms resolve to these same names.
CARD_NAMES = [
    "archer queen",
    "archers",
    "arrows",
    "baby dragon",
    "balloon",
    "bandit",
    "barbarian barrel",
    "barbarian hut",
    "barbarians",
    "bats",
    "battle healer",
    "battle ram",
    "berserker",
    "bomb tower",
    "bomber",
    "bowler",
    "boss bandit",
    "cannon",
    "cannon cart",
    "clone",
    "dark prince",
    "dart goblin",
    "dagger duchess",
    "earthquake",
    "electro dragon",
    "electro giant",
    "electro spirit",
    "electro wizard",
    "elite barbarians",
    "elixir collector",
    "elixir golem",
    "executioner",
    "fire spirit",
    "fireball",
    "fisherman",
    "flying machine",
    "freeze",
    "furnace",
    "giant",
    "giant skeleton",
    "giant snowball",
    "goblin barrel",
    "goblin cage",
    "goblin demolisher",
    "goblin drill",
    "goblin gang",
    "goblin giant",
    "goblin hut",
    "goblin machine",
    "goblins",
    "goblinstein",
    "golden knight",
    "golem",
    "graveyard",
    "guards",
    "heal spirit",
    "hog rider",
    "hunter",
    "ice golem",
    "ice spirit",
    "ice wizard",
    "inferno dragon",
    "inferno tower",
    "knight",
    "lava hound",
    "lightning",
    "little prince",
    "lumberjack",
    "magic archer",
    "mega minion",
    "mega knight",
    "mighty miner",
    "miner",
    "mini pekka",
    "minion giant",
    "minion horde",
    "minions",
    "mirror",
    "monk",
    "mother witch",
    "mortar",
    "musketeer",
    "night witch",
    "pekka",
    "phoenix",
    "poison",
    "prince",
    "princess",
    "rage",
    "ram rider",
    "rascals",
    "rocket",
    "ronin",
    "royal chef",
    "royal delivery",
    "royal ghost",
    "royal giant",
    "royal hogs",
    "royal recruits",
    "skeleton army",
    "skeleton barrel",
    "skeleton dragons",
    "skeleton king",
    "skeletons",
    "sparky",
    "spear goblins",
    "spirit empress",
    "suspicious bush",
    " tesla".strip(),
    "the log",
    "three musketeers",
    "tombstone",
    "tornado",
    "valkyrie",
    "vines",
    "void",
    "wall breakers",
    "witch",
    "wizard",
    "x bow",
    "zap",
    "zappies",
]

# Tower Troops are kept separate from deployable cards.
TOWER_TROOPS = [
    "cannoneer",
    "dagger duchess",
    "royal chef",
    "tower princess",
]


# Canonical card -> known speech aliases.
# All cards automatically include their canonical name as an alias.
CARD_ALIASES: dict[str, list[str]] = {
    card: [card] for card in CARD_NAMES
}

CARD_ALIASES.update({
    "arrows": ["arrows", "arrow"],
    "baby dragon": ["baby dragon", "baby drago"],
    "barbarian barrel": ["barbarian barrel", "barrel"],
    "barbarians": ["barbarian", "barbarians"],
    "electro spirit": ["electro spirit", "electric spirit"],
    "fireball": ["fireball", "fire ball"],
    "goblin barrel": ["goblin barrel"],
    "goblins": ["goblin", "goblins"],
    "knight": ["knight", "night"],
    "mini pekka": ["mini pekka", "mini pecka", "mini p e k k a"],
    "pekka": ["pekka", "pecka", "p e k k a"],
    "skeleton army": ["skeleton army", "skelly army"],
    "skeletons": ["skeleton", "skeletons"],
    "the log": ["the log", "log"],
    "x bow": ["x bow", "crossbow", "x-bow"],
})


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


def _build_alias_choices(alias_map: dict[str, list[str]]) -> dict[str, str]:
    """Build normalized alias -> canonical-value mapping."""
    choices: dict[str, str] = {}

    for canonical, aliases in alias_map.items():
        for alias in aliases:
            normalized_alias = normalize_text(alias)
            if normalized_alias:
                choices[normalized_alias] = canonical

    return choices


def _match_alias(
    phrase: str,
    alias_map: dict[str, list[str]],
    threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[str | None, float]:
    """Match a complete phrase against known aliases."""
    normalized = normalize_text(phrase)
    if not normalized:
        return None, 0.0

    choices = _build_alias_choices(alias_map)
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


def _find_alias_in_text(
    text: str,
    alias_map: dict[str, list[str]],
) -> tuple[str | None, float, str | None]:
    """
    Find the longest exact alias contained in the recognized text.

    Returns:
        canonical value, confidence, matched alias
    """
    normalized = normalize_text(text)
    choices = _build_alias_choices(alias_map)

    # Longer aliases first, so "skeleton army" is checked before "skeleton".
    for alias in sorted(choices, key=len, reverse=True):
        pattern = rf"\b{re.escape(alias)}\b"
        if re.search(pattern, normalized):
            return choices[alias], 0.95, alias

    return None, 0.0, None


def _remove_phrase(text: str, phrase: str | None) -> str:
    """Remove one matched phrase from text."""
    if not phrase:
        return text

    return normalize_text(
        re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    )


def _card_aliases_with_variants() -> dict[str, list[str]]:
    """Add Hero/Evolution wording as aliases of each base card."""
    aliases = {
        canonical: list(values)
        for canonical, values in CARD_ALIASES.items()
    }

    for canonical in CARD_NAMES:
        aliases.setdefault(canonical, [canonical])

        for prefix in ("hero", "evolved", "evolution"):
            aliases[canonical].append(f"{prefix} {canonical}")

    return aliases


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

        action, action_score, action_alias = _find_alias_in_text(
            normalized,
            ACTION_ALIASES,
        )

        card_aliases = _card_aliases_with_variants()
        card, card_score, card_alias = _find_alias_in_text(
            normalized,
            card_aliases,
        )

        placement, placement_score, placement_alias = _find_alias_in_text(
            normalized,
            PLACEMENT_ALIASES,
        )

        # Fuzzy matching is only used if an exact alias was not found.
        if action is None:
            action, action_score = _match_alias(
                normalized,
                ACTION_ALIASES,
                self.confidence_threshold,
            )

        if card is None:
            card, card_score = _match_alias(
                normalized,
                card_aliases,
                self.confidence_threshold,
            )

        if placement is None:
            placement, placement_score = _match_alias(
                normalized,
                PLACEMENT_ALIASES,
                self.confidence_threshold,
            )

        # If a card is named without an action, treat it as a play command.
        if action is None and card is not None:
            action = "play"
            action_score = 0.75

        # Do not mark a play command valid unless a card was recognized.
        if action == "play":
            result["valid"] = card is not None
        elif action in {"defend", "attack", "stop"}:
            result["valid"] = True

        confidence_values = [
            score
            for score, present in (
                (action_score, action is not None),
                (card_score, card is not None),
                (placement_score, placement is not None),
            )
            if present
        ]

        confidence = min(confidence_values) if confidence_values else 0.0

        result.update({
            "action": action,
            "card": card,
            "placement": placement,
            "confidence": round(confidence, 2),
        })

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
        """Record from the configured microphone and return recognized text."""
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