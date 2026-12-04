
import time

from intent_parser import parse_voice_command
from game_controller import process_commands


def run_mozhivinai(voice_input, game_state):
    """Main integration pipeline."""

    start_time = time.time()

    print("\n================================")
    print("       MOZHIVINAI ARENA")
    print("================================")

    # STEP 1: Parse voice input
    print("\n[1] Processing voice command...")

    parsed_data = parse_voice_command(voice_input)

    print("Parsed commands:", parsed_data)

    if parsed_data.get("error"):
        print("\nERROR:", parsed_data["error"])
        return

    # STEP 2: Validate commands
    print("\n[2] Validating commands...")

    validation_output = process_commands(
        parsed_data,
        game_state
    )

    # STEP 3: Display results
    print("\n[3] Validation Results")
    print("--------------------------------")

    for item in validation_output["results"]:

        command = item["command"]
        result = item["validation"]

        print(f"\nCard: {command['card']}")
        print(f"Position: {command['position']}")

        if result["approved"]:
            print("Status: APPROVED")
            print("Mode:", result["mode"])
            print("Reason:", result["reason"])
        else:
            print("Status: REJECTED")
            print("Reason:", result["reason"])

    # STEP 4: Processing time
    end_time = time.time()
    processing_time = (end_time - start_time) * 1000

    print("\n--------------------------------")
    print(f"Processing time: {processing_time:.2f} ms")
    print("MOZHIVINAI processing completed.")
    print("================================")


if __name__ == "__main__":

    # TEST DATA ONLY
    # Later this will come from Member 3's game_vision.py.

    test_game_state = {
        "hand": [
            "valkyrie",
            "fireball",
            "knight",
            "arrows"
        ],
        "elixir": 7,
        "timestamp": time.time(),
        "hand_confidence": 0.95,
        "elixir_confidence": 0.95
    }

    # TEST VOICE INPUT
    # Later this will come from Member 1's voice_engine.py.

    test_voice_input = (
        "Play Valkyrie at middle "
        "then Fireball at right bridge"
    )

    run_mozhivinai(
        test_voice_input,
        test_game_state
    )
