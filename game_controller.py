import time
import json

# ==========================================
# CARD ELIXIR COSTS
# ==========================================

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

MAX_STATE_AGE_SECONDS = 2.0
MIN_CONFIDENCE = 0.70


# ==========================================
# NORMALIZE VISION DATA
# ==========================================

def normalize_game_state(data):

    if not isinstance(data, dict):
        return None, "Invalid vision data"

    # Check game state
    if data.get("game_state") != "active":
        return None, "Game state is not active"

    raw_hand = data.get("hand")
    raw_elixir = data.get("elixir")
    timestamp = data.get("timestamp")

    if not isinstance(raw_hand, list) or len(raw_hand) != 4:
        return None, "Expected four detected cards"

    if not isinstance(raw_elixir, dict):
        return None, "Elixir data missing"

    # Extract card names and confidence
    hand = []

    for item in raw_hand:

        if not isinstance(item, dict):
            return None, "Invalid card detection format"

        card_name = item.get("card_name")
        confidence = item.get("confidence", 0)

        if not card_name:
            return None, "One or more cards are unknown"

        if confidence < MIN_CONFIDENCE:
            return None, "Card detection confidence too low"

        hand.append(card_name.lower().strip())

    # Extract elixir value and confidence
    elixir = raw_elixir.get("value")
    elixir_confidence = raw_elixir.get("confidence", 0)

    if not isinstance(elixir, (int, float)):
        return None, "Invalid elixir value"

    if not 0 <= elixir <= 10:
        return None, "Elixir must be between 0 and 10"

    if elixir_confidence < MIN_CONFIDENCE:
        return None, "Elixir confidence too low"

    # Check timestamp
    if not isinstance(timestamp, (int, float)):
        return None, "Vision timestamp missing"

    age = time.time() - timestamp

    if age < 0 or age > MAX_STATE_AGE_SECONDS:
        return None, "Vision data is outdated"

    normalized = {
        "hand": hand,
        "elixir": elixir,
        "timestamp": timestamp
    }

    return normalized, "Game state valid"


# ==========================================
# VALIDATE ONE COMMAND
# ==========================================

def validate_command(command, game_state):

    if not isinstance(command, dict):
        return {
            "approved": False,
            "reason": "Invalid command format"
        }

    card = str(command.get("card", "")).lower().strip()
    position = str(command.get("position", "")).lower().strip()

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

    normalized, message = normalize_game_state(game_state)

    if normalized is None:
        return {
            "approved": False,
            "reason": message
        }

    hand = normalized["hand"]
    available_elixir = normalized["elixir"]

    if card not in hand:
        return {
            "approved": False,
            "reason": f"{card} is not available in the detected hand"
        }

    required_elixir = CARD_COSTS[card]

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


# ==========================================
# PROCESS MULTIPLE COMMANDS
# ==========================================

def process_commands(parsed_data, game_state):

    results = []

    if parsed_data.get("error"):

        return {
            "results": [],
            "error": parsed_data["error"]
        }

    for command in parsed_data.get("commands", []):

        result = validate_command(
            command,
            game_state
        )

        results.append({
            "command": command,
            "validation": result
        })

    return {
        "results": results,
        "error": None
    }


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    # Simulated vision-module output
    test_game_state = {
        "game_state": "active",
        "frame_id": 1,
        "timestamp": time.time(),

        "hand": [
            {"card_name": "knight", "confidence": 1.0},
            {"card_name": "fireball", "confidence": 1.0},
            {"card_name": "hog rider", "confidence": 1.0},
            {"card_name": "arrows", "confidence": 1.0}
        ],

        "elixir": {
            "value": 7,
            "confidence": 0.9
        },

        "arena": {
            "left_bridge": True,
            "right_bridge": True,
            "middle": True
        }
    }

    test_commands = {
        "commands": [
            {
                "card": "knight",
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

    output = process_commands(
        test_commands,
        test_game_state
    )

    print("\nMOZHIVINAI ARENA")
    print("DECISION ENGINE RESULTS")
    print("-----------------------")

    for item in output["results"]:
        print(json.dumps(item, indent=4))
