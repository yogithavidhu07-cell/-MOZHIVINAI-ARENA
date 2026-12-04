
import re

CARD_NAMES = [
    "knight", "archers", "giant", "goblin",
    "valkyrie", "fireball", "arrows", "musketeer",
    "mini pekka", "wizard", "witch", "pekka",
    "hog rider", "skeleton army", "zap", "baby dragon"
]

POSITIONS = [
    "left bridge",
    "right bridge",
    "middle",
    "left",
    "right"
]


def extract_text(voice_input):
    """Extract recognised text from voice module output."""

    if isinstance(voice_input, dict):
        if voice_input.get("valid") is False:
            return None

        text = (
            voice_input.get("text")
            or voice_input.get("transcript")
            or voice_input.get("command")
            or voice_input.get("raw_text")
            or ""
        )
        return text.strip() or None

    if isinstance(voice_input, str):
        return voice_input.strip() or None

    return None


def parse_single_command(text):
    text = text.lower().strip()

    card = next(
        (name for name in sorted(CARD_NAMES, key=len, reverse=True)
         if re.search(r"\b" + re.escape(name) + r"\b", text)),
        None
    )

    position = next(
        (pos for pos in sorted(POSITIONS, key=len, reverse=True)
         if re.search(r"\b" + re.escape(pos) + r"\b", text)),
        None
    )

    return {
        "card": card,
        "position": position,
        "valid_format": card is not None and position is not None,
        "original_text": text
    }


def parse_voice_command(voice_input):
    text = extract_text(voice_input)

    if not text:
        return {
            "commands": [],
            "error": "No valid speech recognised"
        }

    parts = re.split(r"\s+then\s+", text, flags=re.IGNORECASE)

    commands = [
        parse_single_command(part)
        for part in parts if part.strip()
    ]

    return {
        "commands": commands,
        "error": None if commands else "No commands found"
    }


if __name__ == "__main__":
    sample = "Play Valkyrie at middle then Fireball at right bridge"
    print(parse_voice_command(sample))
