
import re
from voice_engine import VoiceEngine


def extract_text(voice_input):
    """Extract recognized speech from the voice engine."""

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


def parse_voice_command(voice_input):
    """Convert recognized speech into decision-engine format."""

    text = extract_text(voice_input)

    if not text:
        return {
            "commands": [],
            "error": "No valid speech recognised"
        }

    voice_parser = VoiceEngine()

    # Split multiple commands.
    parts = re.split(r"\s+then\s+", text, flags=re.IGNORECASE)

    commands = []

    for index, part in enumerate(parts):

        part = part.strip()

        if not part:
            continue

        # Allow a repeated play action to be implied
        # in later parts of a multi-command instruction.
        if index > 0 and not re.match(
            r"^(play|place|deploy|drop|defend|attack|stop|cancel)\b",
            part,
            flags=re.IGNORECASE
        ):
            part = "play " + part

        parsed = voice_parser.parse_command(part)

        card = parsed.get("card")
        position = parsed.get("placement")

        # The decision engine uses "middle", not "center".
        if position == "center":
            position = "middle"

        valid_format = (
            parsed.get("valid", False)
            and parsed.get("action") == "play"
            and card is not None
            and position in {
                "left bridge",
                "right bridge",
                "middle",
                "left",
                "right"
            }
        )

        commands.append({
            "card": card,
            "position": position,
            "valid_format": valid_format,
            "original_text": part
        })

    return {
        "commands": commands,
        "error": None if commands else "No commands found"
    }


if __name__ == "__main__":

    samples = [
        "play knight at middle",
        "play knight at middle then fireball at right bridge",
        "play valkyrie at left bridge"
    ]

    for sample in samples:
        print("\nInput:", sample)
        print(parse_voice_command(sample))
