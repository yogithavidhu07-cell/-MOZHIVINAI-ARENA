
import time
import json

from intent_parser import parse_voice_command
from game_controller import process_commands

from game_vision import (
    create_synthetic_screenshot,
    load_screenshot,
    get_roi_configuration,
    create_synthetic_templates,
    analyze_screenshot,
    convert_numpy_types,
)


def run_mozhivinai():

    start_time = time.time()

    print("\n====================================")
    print("         MOZHIVINAI ARENA")
    print("====================================")

    try:
        # 1. Get test command
        print("\n[1/5] Voice command input")

        voice_input = input(
            "\nEnter test command: "
        ).strip()

        if not voice_input:
            print("No command entered.")
            return

        print("\nRECOGNIZED INPUT:")
        print(voice_input)

        # 2. Parse command
        print("\n[2/5] Parsing command...")

        parsed_data = parse_voice_command(voice_input)

        print("\nINTENT PARSER OUTPUT:")
        print(json.dumps(parsed_data, indent=4))

        if parsed_data.get("error"):
            print("\nCommand parsing failed:")
            print(parsed_data["error"])
            return

        # 3. Generate synthetic game state
        print("\n[3/5] Analysing synthetic game state...")

        image_path = create_synthetic_screenshot()
        image = load_screenshot(image_path)

        card_rois, _, _ = get_roi_configuration(image)

        templates = create_synthetic_templates(
            image,
            card_rois
        )

        game_state = analyze_screenshot(
            image,
            frame_id=1,
            templates=templates
        )

        game_state = convert_numpy_types(game_state)

        print("\nVISION OUTPUT:")
        print(json.dumps(game_state, indent=4))

        # 4. Run decision engine
        print("\n[4/5] Running decision engine...")

        validation_output = process_commands(
            parsed_data,
            game_state
        )

        validation_output = convert_numpy_types(
            validation_output
        )

        print("\nDECISION ENGINE OUTPUT:")
        print(json.dumps(validation_output, indent=4))

        # 5. Final summary
        print("\n[5/5] Pipeline summary")

        approved = sum(
            1
            for item in validation_output.get("results", [])
            if item.get("validation", {}).get("approved")
        )

        total = len(validation_output.get("results", []))

        total_time = (time.time() - start_time) * 1000

        print("\n====================================")
        print("          FINAL SUMMARY")
        print("====================================")

        print(f"Commands processed: {total}")
        print(f"Commands approved:  {approved}")
        print(f"Commands rejected:  {total - approved}")
        print(f"Total runtime:      {total_time:.2f} ms")

        print("\nMODE: SIMULATION ONLY")
        print("No real game actions were executed.")
        print("====================================")

    except Exception as error:

        print("\nPIPELINE ERROR:")
        print(f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    run_mozhivinai()
