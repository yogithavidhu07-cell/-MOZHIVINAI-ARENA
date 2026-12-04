
import time


# Clash Royale card elixir costs
CARD_COSTS = {
    "knight": 3,
    "archers": 3,
    "giant": 5,
    "goblin": 2,
    "valkyrie": 4,
    "fireball": 4,
    "arrows": 3,
    "musketeer": 4,
    "mini pekka": 4,
    "wizard": 5,
    "witch": 5,
    "pekka": 7,
    "hog rider": 4,
    "skeleton army": 3,
    "zap": 2,
    "baby dragon": 4
}

VALID_POSITIONS = [
    "left bridge",
    "right bridge",
    "middle",
    "left",
    "right"
]

# Maximum age allowed for a vision state
MAX_STATE_AGE_SECONDS = 2.0


def validate_game_state(game_state):
    """Check whether the vision data is reliable and recent."""

    if not isinstance(game_state, dict):
        return False, "Invalid game state"

    hand = game_state.get("hand")
    elixir = game_state.get("elixir")
    timestamp = game_state.get("timestamp")

    if not isinstance(hand, (list, tuple)):
        return False, "Card hand data missing"

    if len(hand) != 4:
        return False, "Expected four detected cards"

    if not isinstance(elixir, (int, float)):
        return False, "Elixir data missing"

    if not 0 <= elixir <= 10:
        return False, "Invalid elixir value"

    if timestamp is None:
        return False, "Vision timestamp missing"

    age = time.time() - timestamp

    if age < 0 or age > MAX_STATE_AGE_SECONDS:
        return False, "Vision data is outdated"

    # Optional confidence checks
    if game_state.get("hand_confidence", 1.0) < 0.70:
        return False, "Card detection confidence too low"

    if game_state.get("elixir_confidence", 1.0) < 0.70:
        return False, "Elixir detection confidence too low"

    return True, "Game state valid"


def validate_command(command, game_state):
    """Validate one parsed command against the current game state."""

    card = command.get("card")
    position = command.get("position")

    if not command.get("valid_format", False):
        return {
            "approved": False,
            "reason": "Incomplete or unclear command"
        }

    if card not in CARD_COSTS:
        return {
            "approved": False,
            "reason": "Unknown card"
        }

    if position not in VALID_POSITIONS:
        return {
            "approved": False,
            "reason": "Invalid arena position"
        }

    state_valid, message = validate_game_state(game_state)

    if not state_valid:
        return {
            "approved": False,
            "reason": message
        }

    hand = [item.lower() for item in game_state["hand"]]

    if card not in hand:
        return {
            "approved": False,
            "reason": f"{card} is not available in the detected hand"
        }

    required_elixir = CARD_COSTS[card]
    available_elixir = game_state["elixir"]

    if available_elixir < required_elixir:
        return {
            "approved": False,
            "reason": "Insufficient elixir",
            "required_elixir": required_elixir,
            "available_elixir": available_elixir
        }

    return {
        "approved": True,
        "reason": "Command passed all validations",
        "card": card,
        "position": position,
        "required_elixir": required_elixir,
        "available_elixir": available_elixir,
        "mode": "SIMULATION"
    }


def process_commands(parsed_data, game_state):
    """Validate multiple commands and return their results."""

    results = []

    if parsed_data.get("error"):
        return {
            "results": [],
            "error": parsed_data["error"]
        }

    for command in parsed_data.get("commands", []):
        result = validate_command(command, game_state)
        results.append({
            "command": command,
            "validation": result
        })

    return {
        "results": results,
        "error": None
    }


if __name__ == "__main__":

    # TEST DATA ONLY — replace with actual vision module output
    test_game_state = {
        "hand": ["valkyrie", "fireball", "knight", "arrows"],
        "elixir": 7,
        "timestamp": time.time(),
        "hand_confidence": 0.95,
        "elixir_confidence": 0.95
    }

    test_commands = {
        "commands": [
            {
                "card": "valkyrie",
                "position": "middle",
                "valid_format": True
            },
            {
                "card": "fireball",
                "position": "right bridge",
                "valid_format": True
            }
        ],
        "error": None
    }

    output = process_commands(test_commands, test_game_state)

    for item in output["results"]:
        print(item)
