
"""
MOZHIVINAI ARENA
Member 3 - Computer Vision Module

Features:
1. Screenshot loading
2. Synthetic screenshot generation
3. Four card-slot detection
4. Card identification using templates
5. Elixir estimation
6. Arena-region detection
7. Game-state estimation
8. Confidence scores
9. Processing latency measurement
10. JSON output for integration

IMPORTANT:
Synthetic screenshots are test fixtures.
Real-game accuracy requires real screenshots and calibration.
"""

import cv2
import numpy as np
import json
import time
import os
import argparse
from datetime import datetime


# =====================================================
# CONFIGURATION
# =====================================================

CARD_TEMPLATE_DIR = "card_templates"
SCREENSHOT_DIR = "sample_screenshots"

CARD_CONFIDENCE_THRESHOLD = 0.75

# Normalised ROIs based on our 720 x 1280 synthetic screen.
# These must be calibrated for actual game screenshots.

CARD_ROIS = [
    (137, 590, 226, 679),
    (230, 590, 318, 679),
    (322, 590, 410, 679),
    (414, 590, 503, 679)
]

ELIXIR_ROI = (145, 683, 465, 710)

ARENA_ROIS = {
    "left_bridge": (125, 278, 183, 322),
    "right_bridge": (350, 278, 409, 322),
    "middle": (110, 150, 420, 510)
}

# Used for identifying purple elixir colour in HSV.
PURPLE_LOWER = np.array([125, 50, 40])
PURPLE_UPPER = np.array([170, 255, 255])


# =====================================================
# FUNCTION 1: LOAD SCREENSHOT
# =====================================================


def load_screenshot(image_path):

    """
    Loads a screenshot safely.

    Handles missing and unreadable image files.
    """

    # Check whether the file exists
    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Screenshot file not found: {image_path}"
        )

    # Load the image
    image = cv2.imread(image_path)

    # Check whether OpenCV could read it
    if image is None:
        raise ValueError(
            f"Unable to read screenshot: {image_path}"
        )

    return image



# =====================================================
# FUNCTION 2: GET IMAGE DETAILS
# =====================================================

def get_image_details(image):

    """
    Returns screenshot dimensions.
    """

    height, width, channels = image.shape

    return {
        "width": width,
        "height": height,
        "channels": channels
    }


# =====================================================
# FUNCTION 3: CREATE SYNTHETIC SCREENSHOT
# =====================================================

def create_synthetic_screenshot():

    """
    Creates an artificial game screenshot.

    This is used for testing only.
    It is NOT a real Clash Royale screenshot.
    """

    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    image = np.zeros(
        (1280, 720, 3),
        dtype=np.uint8
    )

    # Green arena background
    image[:] = (60, 130, 60)

    # River
    cv2.rectangle(
        image,
        (0, 580),
        (720, 680),
        (180, 100, 40),
        -1
    )

    # Left bridge
    cv2.rectangle(
        image,
        (100, 580),
        (230, 680),
        (120, 120, 120),
        -1
    )

    # Right bridge
    cv2.rectangle(
        image,
        (490, 580),
        (620, 680),
        (120, 120, 120),
        -1
    )

    # Elixir bar background
    cv2.rectangle(
        image,
        (160, 930),
        (560, 970),
        (40, 40, 40),
        -1
    )

    # Purple fill: 70 percent
    cv2.rectangle(
        image,
        (160, 930),
        (440, 970),
        (180, 50, 180),
        -1
    )

    # Four card slots
    card_names = [
        "Knight",
        "Fireball",
        "Hog Rider",
        "Arrows"
    ]

    for index, name in enumerate(card_names):

        x = 30 + index * 170

        cv2.rectangle(
            image,
            (x, 1030),
            (x + 145, 1200),
            (180, 160, 120),
            -1
        )

        cv2.putText(
            image,
            name,
            (x + 8, 1120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2
        )

    cv2.putText(
        image,
        "SYNTHETIC TEST ONLY",
        (160, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    output_path = os.path.join(
        SCREENSHOT_DIR,
        "synthetic_battle.png"
    )

    success = cv2.imwrite(output_path, image)

    if not success:
        raise RuntimeError(
            "Could not save synthetic screenshot"
        )

    print("Synthetic screenshot created:", output_path)

    return output_path


# =====================================================
# FUNCTION 4: GET ROI
# =====================================================

def get_roi(image, roi):

    """
    Extracts a region of interest (ROI).

    ROI format:
        x1, y1, x2, y2
    """

    height, width = image.shape[:2]

    x1, y1, x2, y2 = roi

    # Support normalised coordinates.
    if all(0 <= value <= 1 for value in roi):

        x1 = int(x1 * width)
        x2 = int(x2 * width)
        y1 = int(y1 * height)
        y2 = int(y2 * height)

    x1 = max(0, min(int(x1), width))
    x2 = max(0, min(int(x2), width))
    y1 = max(0, min(int(y1), height))
    y2 = max(0, min(int(y2), height))

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2]


# =====================================================
# FUNCTION 5: LOAD CARD TEMPLATES
# =====================================================

def load_card_templates():

    """
    Loads card reference images from card_templates/.

    Example:
        card_templates/Knight.png
        card_templates/Fireball.png

    The filename becomes the card name.
    """

    templates = {}

    os.makedirs(CARD_TEMPLATE_DIR, exist_ok=True)

    for filename in os.listdir(CARD_TEMPLATE_DIR):

        if not filename.lower().endswith(
            (".png", ".jpg", ".jpeg")
        ):
            continue

        path = os.path.join(
            CARD_TEMPLATE_DIR,
            filename
        )

        template = cv2.imread(
            path,
            cv2.IMREAD_GRAYSCALE
        )

        if template is None:
            continue

        card_name = os.path.splitext(filename)[0]

        templates[card_name] = template

    return templates


# =====================================================
# FUNCTION 6: IDENTIFY CARD
# =====================================================

def identify_card(card_image, templates):

    """
    Identifies a card using template matching.

    Returns:
        Card name and confidence.

    If no reliable match exists:
        card_name = None
    """

    if card_image is None or not templates:

        return {
            "card_name": None,
            "confidence": 0.0
        }

    gray_card = cv2.cvtColor(
        card_image,
        cv2.COLOR_BGR2GRAY
    )

    best_card = None
    best_score = 0.0

    for card_name, template in templates.items():

        resized_template = cv2.resize(
            template,
            (gray_card.shape[1], gray_card.shape[0])
        )

        result = cv2.matchTemplate(
            gray_card,
            resized_template,
            cv2.TM_CCOEFF_NORMED
        )

        score = float(result[0][0])

        # Keep confidence within 0 to 1.
        score = max(0.0, min(score, 1.0))

        if score > best_score:

            best_score = score
            best_card = card_name

    if best_score < CARD_CONFIDENCE_THRESHOLD:

        return {
            "card_name": None,
            "confidence": round(best_score, 3)
        }

    return {
        "card_name": best_card,
        "confidence": round(best_score, 3)
    }


# =====================================================
# FUNCTION 7: DETECT FOUR CARDS
# =====================================================

def detect_hand(image, templates):

    """
    Extracts the four card regions and identifies
    each card independently.
    """

    hand = []

    for roi in CARD_ROIS:

        card_image = get_roi(image, roi)

        detection = identify_card(
            card_image,
            templates
        )

        hand.append(detection)

    return hand


# =====================================================
# FUNCTION 8: ESTIMATE ELIXIR
# =====================================================

def estimate_elixir(image):

    """
    Estimates elixir using purple colour detection.

    This is a visual estimate, not a game API value.

    Returns:
        value: integer from 0 to 10, or None
        confidence: heuristic confidence from 0 to 1
    """

    roi = get_roi(
        image,
        ELIXIR_ROI
    )

    if roi is None or roi.size == 0:

        return {
            "value": None,
            "confidence": 0.0
        }

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv,
        PURPLE_LOWER,
        PURPLE_UPPER
    )

    purple_ratio = np.count_nonzero(mask) / mask.size

    # No reliable purple signal.
    if purple_ratio < 0.03:

        return {
            "value": None,
            "confidence": 0.0
        }

    # Find the filled horizontal columns.
    column_ratios = np.mean(mask > 0, axis=0)

    filled_columns = np.count_nonzero(
        column_ratios > 0.35
    )

    fill_ratio = filled_columns / len(column_ratios)

    elixir_value = int(
        round(fill_ratio * 10)
    )

    elixir_value = max(
        0,
        min(elixir_value, 10)
    )

    # Heuristic confidence based on colour evidence.
    confidence = min(
        0.99,
        0.5 + purple_ratio
    )

    return {
        "value": elixir_value,
        "confidence": round(confidence, 3)
    }


# =====================================================
# FUNCTION 9: DETECT ARENA REGIONS
# =====================================================


def detect_arena(image):
    """
    Detects bridges using brown wooden pixel regions.
    Coordinates are based on the 529x712 test screenshot.
    """

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Brown/wood colour range
    lower_wood = np.array([5, 45, 35])
    upper_wood = np.array([25, 255, 230])

    wood_mask = cv2.inRange(
        hsv, lower_wood, upper_wood
    )

    # Approximate bridge regions
    left_bridge_roi = wood_mask[280:320, 130:180]
    right_bridge_roi = wood_mask[280:320, 355:405]

    # Calculate percentage of wooden pixels
    left_ratio = np.count_nonzero(left_bridge_roi) / left_bridge_roi.size
    right_ratio = np.count_nonzero(right_bridge_roi) / right_bridge_roi.size

    left_bridge = left_ratio > 0.08
    right_bridge = right_ratio > 0.08

    # Detect the central arena using colour variation
    middle_roi = image[150:510, 110:420]
    middle_hsv = cv2.cvtColor(
        middle_roi, cv2.COLOR_BGR2HSV
    )

    saturated_pixels = cv2.inRange(
        middle_hsv,
        np.array([0, 35, 40]),
        np.array([179, 255, 255])
    )

    middle = (
        np.count_nonzero(saturated_pixels)
        / saturated_pixels.size
    ) > 0.20

    return {
        "left_bridge": bool(left_bridge),
        "right_bridge": bool(right_bridge),
        "middle": bool(middle)
    }




# =====================================================
# FUNCTION 10: DETECT GAME STATE
# =====================================================


def detect_game_state(hand, elixir, arena):

    """
    Estimates the game state.

    Returns:
        active, inactive or uncertain

    This is a preliminary heuristic.
    """

    detected_cards = sum(
        1 for card in hand
        if card["card_name"] is not None
    )

    detected_regions = sum(
        1 for detected in arena.values()
        if detected
    )

    # Require strong visual evidence.
    if (
        detected_regions == 3
        and elixir["confidence"] >= 0.70
    ):
        return "active"

    # Some evidence exists, but it is insufficient.
    if detected_regions > 0 or detected_cards > 0:
        return "uncertain"

    # Do not assume inactive just because detection failed.
    return "uncertain"



# =====================================================
# FUNCTION 11: ANALYSE SCREENSHOT
# =====================================================

def analyze_screenshot(image, frame_id=1):

    """
    Main computer vision pipeline.

    Input:
        Screenshot image.

    Output:
        JSON-compatible game-state dictionary.
    """

    start_time = time.perf_counter()

    if image is None or not isinstance(image, np.ndarray):

        raise ValueError("Invalid screenshot image")

    if image.ndim != 3 or image.shape[2] != 3:

        raise ValueError("Screenshot must be a 3-channel colour image")

    # Load card templates.
    templates = load_card_templates()

    # Detect four cards.
    hand = detect_hand(
        image,
        templates
    )

    # Estimate elixir.
    elixir = estimate_elixir(image)

    # Detect arena regions.
    arena = detect_arena(image)

    # Estimate game state.
    game_state = detect_game_state(
        hand,
        elixir,
        arena
    )

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Build agreed integration output.
    result = {

        "game_state": game_state,

        "frame_id": int(frame_id),

        "timestamp": round(time.time(), 3),

        "hand": hand,

        "elixir": elixir,

        "arena": arena,

        "processing_time_ms": round(
            processing_time,
            2
        )
    }

    return result


# =====================================================
# FUNCTION 12: DEBUG VISUALISATION
# =====================================================

def show_debug_overlay(image, result):

    """
    Draws card slots, elixir region and arena regions
    on a copy of the screenshot.
    """

    debug_image = image.copy()

    # Draw card regions.
    for index, roi in enumerate(CARD_ROIS):

        x1, y1, x2, y2 = roi

        detection = result["hand"][index]

        cv2.rectangle(
            debug_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = detection["card_name"]

        if label is None:
            label = "Unknown"

        cv2.putText(
            debug_image,
            label,
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

    # Draw elixir region.
    x1, y1, x2, y2 = ELIXIR_ROI

    cv2.rectangle(
        debug_image,
        (x1, y1),
        (x2, y2),
        (255, 0, 255),
        2
    )

    # Draw arena regions.
    for name, roi in ARENA_ROIS.items():

        x1, y1, x2, y2 = roi

        cv2.rectangle(
            debug_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            2
        )

        cv2.putText(
            debug_image,
            name,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    return debug_image


# =====================================================
# FUNCTION 13: SAVE JSON OUTPUT
# =====================================================

def save_json(result, output_path="vision_output.json"):

    """
    Saves the detection result as a JSON file.
    """

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print("JSON saved:", output_path)


# =====================================================
# MAIN FUNCTION
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="MOZHIVINAI ARENA Vision Module"
    )

    parser.add_argument(
        "--image",
        type=str,
        help="Path to a screenshot"
    )

    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a synthetic test screenshot"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Display visual detection overlay"
    )

    args = parser.parse_args()

    print("\nMOZHIVINAI ARENA")
    print("Member 3 - Computer Vision Module")
    print("----------------------------------")

    if args.image and args.synthetic:

        parser.error(
            "Use either --image or --synthetic, not both."
        )

    if args.image:

        image_path = args.image

    else:

        # Default to synthetic test screenshot.
        image_path = create_synthetic_screenshot()

    # Load screenshot.
    try:
       image = load_screenshot(image_path)

    except (FileNotFoundError, ValueError) as error:
       print("\nERROR:", error)
       print("Please provide a valid screenshot.")
       return

    print("\nScreenshot loaded.")

    print(
        "Image dimensions:",
        get_image_details(image)
    )

    # Run vision pipeline.
    result = analyze_screenshot(
        image,
        frame_id=1
    )

    # Display JSON output.
    print("\nVISION OUTPUT:")
    print(
        json.dumps(
            result,
            indent=4
        )
    )

    # Save JSON.
    save_json(result)

    # Debug display.
    if args.debug:

        debug_image = show_debug_overlay(
            image,
            result
        )

        cv2.imshow(
            "MOZHIVINAI ARENA - Vision Debug",
            debug_image
        )

        print("\nPress any key to close the window.")

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":

    main()
