
import time
import json
import copy

from intent_parser import parse_voice_command
from game_controller import process_commands


def create_sample_game_state(
    cards,
    elixir=7
):
    return {
        "game_state": "active",
        "timestamp": time.time(),
        "hand": [
            {
                "card_name": card,
                "confidence": 1.0
            }
            for card in cards
        ],
        "elixir": {
            "value": elixir,
            "confidence": 0.99
        },
        "arena": {
            "left_bridge": True,
            "right_bridge": True,
            "middle": True
        }
    }


def run_demo():

    print("\n========================================")
    print("          MOZHIVINAI ARENA")
    print("       SAMPLE DATA DEMONSTRATION")
    print("========================================")

    scenarios = [
        {
            "name": "Scenario 1 - Valid Knight command",
            "command": "play knight at middle",
            "cards": [
                "Knight", "Fireball",
                "Hog Rider", "Arrows"
            ],
            "elixir": 7
        },
        {
            "name": "Scenario 2 - Valid Fireball command",
            "command": "play fireball at right bridge",
            "cards": [
                "Knight", "Fireball",
                "Hog Rider", "Arrows"
            ],
            "elixir": 7
        },
        {
            "name": "Scenario 3 - Card unavailable",
            "command": "play giant at left bridge",
            "cards": [
                "Knight", "Fireball",
                "Hog Rider", "Arrows"
            ],
            "elixir": 7
        },
        {
            "name": "Scenario 4 - Insufficient elixir",
            "command": "play pekka at middle",
            "cards": [
                "Pekka", "Knight",
                "Fireball", "Arrows"
            ],
            "elixir": 3
        }
    ]

    approved_count = 0
    rejected_count = 0

    for scenario in scenarios:

        print("\n----------------------------------------")
        print(scenario["name"])
        print("----------------------------------------")

        # Sample voice input
        voice_input = scenario["command"]

        print("\nSAMPLE VOICE INPUT:")
        print(voice_input)

        # Intent parser
        parsed_data = parse_voice_command(
            voice_input
        )

        print("\nINTENT PARSER:")
        print(json.dumps(parsed_data, indent=4))

        if parsed_data.get("error"):
            print("Parsing failed:", parsed_data["error"])
            rejected_count += 1
            continue

        # Sample vision data
        game_state = create_sample_game_state(
            scenario["cards"],
            scenario["elixir"]
        )

        print("\nSAMPLE GAME STATE:")
        print(json.dumps(game_state, indent=4))

        # Decision engine
        result = process_commands(
            parsed_data,
            game_state
        )

        print("\nDECISION ENGINE:")
        print(json.dumps(result, indent=4))

        # Count decisions
        for item in result.get("results", []):

            validation = item.get("validation", {})

            if validation.get("approved"):
                approved_count += 1
                print("\nRESULT: APPROVED")
            else:
                rejected_count += 1
                print("\nRESULT: REJECTED")

            print("Reason:", validation.get("reason"))

    print("\n========================================")
    print("             DEMO SUMMARY")
    print("========================================")

    print("Total scenarios:", len(scenarios))
    print("Approved commands:", approved_count)
    print("Rejected commands:", rejected_count)

    print("\nMODE: SAMPLE DATA SIMULATION")
    print("No live game actions were executed.")
    print("========================================")


if __name__ == "__main__":
    run_demo()
