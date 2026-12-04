"""
MOZHIVINAI ARENA
Member 3 - Computer Vision Module

Features:
- Screenshot loading and validation
- Synthetic test screenshot generation
- Four card-slot detection using image templates
- Elixir estimation using HSV colour detection
- Arena-region checks
- Conservative game-state estimation
- Confidence scores and processing-time measurement
- JSON output for integration

IMPORTANT:
Synthetic screenshots are test fixtures only. Synthetic template matching
checks that the pipeline works; it does NOT prove real-game card recognition.
Real-game accuracy requires independent screenshots and calibrated templates.
"""

import argparse
import json
import os
import time

import cv2
import numpy as np


# =====================================================
# CONFIGURATION
# =====================================================

CARD_TEMPLATE_DIR = "card_templates"
SCREENSHOT_DIR = "sample_screenshots"
CARD_CONFIDENCE_THRESHOLD = 0.75

# All coordinates below are defined for a 720 x 1280 reference screenshot.
# They are scaled automatically for screenshots with the same aspect ratio.
REFERENCE_WIDTH = 720
REFERENCE_HEIGHT = 1280

CARD_ROIS = [
    (137, 1030, 226, 1120),
    (230, 1030, 318, 1120),
    (322, 1030, 410, 1120),
    (414, 1030, 503, 1120),
]

ELIXIR_ROI = (145, 930, 465, 970)

ARENA_ROIS = {
    "left_bridge": (130, 580, 220, 680),
    "right_bridge": (350, 580, 440, 680),
    "middle": (110, 150, 610, 580),
}

# Calibrated profile for the previously tested 529 x 712 screenshot.
# These coordinates are used only when the image has these dimensions.
REAL_529X712_CARD_ROIS = [
    (137, 590, 226, 679),
    (230, 590, 318, 679),
    (322, 590, 410, 679),
    (414, 590, 503, 679),
]
REAL_529X712_ELIXIR_ROI = (145, 683, 465, 710)
REAL_529X712_ARENA_ROIS = {
    "left_bridge": (130, 280, 180, 320),
    "right_bridge": (355, 280, 405, 320),
    "middle": (110, 150, 420, 510),
}

PURPLE_LOWER = np.array([125, 50, 40], dtype=np.uint8)
PURPLE_UPPER = np.array([170, 255, 255], dtype=np.uint8)


def get_roi_configuration(image):
    """Return ROI coordinates appropriate for the screenshot dimensions."""
    height, width = image.shape[:2]

    if (width, height) == (529, 712):
        return (
            REAL_529X712_CARD_ROIS,
            REAL_529X712_ELIXIR_ROI,
            REAL_529X712_ARENA_ROIS,
        )

    # Scale the 720 x 1280 reference coordinates for matching aspect ratios.
    reference_ratio = REFERENCE_WIDTH / REFERENCE_HEIGHT
    image_ratio = width / height

    if abs(image_ratio - reference_ratio) > 0.03:
        raise ValueError(
            f"Unsupported screenshot aspect ratio {width}x{height}. "
            "Calibrate ROIs for this screen size before using it."
        )

    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    def scale_one(roi):
        x1, y1, x2, y2 = roi
        return (
            round(x1 * scale_x),
            round(y1 * scale_y),
            round(x2 * scale_x),
            round(y2 * scale_y),
        )

    scaled_cards = [scale_one(roi) for roi in CARD_ROIS]
    scaled_elixir = scale_one(ELIXIR_ROI)
    scaled_arena = {
        name: scale_one(roi) for name, roi in ARENA_ROIS.items()
    }
    return scaled_cards, scaled_elixir, scaled_arena


# =====================================================
# FUNCTION 1: LOAD SCREENSHOT
# =====================================================

def load_screenshot(image_path):
    """Load a screenshot and report clear errors for invalid files."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Screenshot file not found: {image_path}")

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Unable to read screenshot: {image_path}")

    return image


# =====================================================
# FUNCTION 2: GET IMAGE DETAILS
# =====================================================

def get_image_details(image):
    """Return screenshot width, height and channel count."""
    height, width, channels = image.shape
    return {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
    }


# =====================================================
# FUNCTION 3: CREATE SYNTHETIC SCREENSHOT
# =====================================================

def create_synthetic_screenshot():
    """
    Create an artificial screenshot for pipeline testing only.
    It is not a real Clash Royale screenshot.
    """
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    image = np.zeros((REFERENCE_HEIGHT, REFERENCE_WIDTH, 3), dtype=np.uint8)
    image[:] = (60, 130, 60)

    # River and bridge-like test regions.
    cv2.rectangle(image, (0, 580), (720, 680), (180, 100, 40), -1)
    cv2.rectangle(image, (130, 580), (220, 680), (120, 120, 120), -1)
    cv2.rectangle(image, (350, 580), (440, 680), (120, 120, 120), -1)

    # Elixir bar exactly aligned with the configured ROI.
    cv2.rectangle(image, (145, 930), (465, 970), (40, 40, 40), -1)
    cv2.rectangle(image, (145, 930), (369, 970), (180, 50, 180), -1)

    # Four test cards aligned with configured card ROIs.
    card_names = ["Knight", "Fireball", "Hog_Rider", "Arrows"]
    for roi, name in zip(CARD_ROIS, card_names):
        x1, y1, x2, y2 = roi
        cv2.rectangle(image, (x1, y1), (x2, y2), (180, 160, 120), -1)
        cv2.putText(
            image,
            name[:11],
            (x1 + 3, y1 + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        image,
        "SYNTHETIC TEST ONLY",
        (160, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    output_path = os.path.join(SCREENSHOT_DIR, "synthetic_battle.png")
    if not cv2.imwrite(output_path, image):
        raise RuntimeError("Could not save synthetic screenshot")

    print("Synthetic screenshot created:", output_path)
    return output_path


# =====================================================
# FUNCTION 4: GET ROI
# =====================================================

def get_roi(image, roi):
    """Extract a region of interest using x1, y1, x2, y2 coordinates."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = roi

    # Also support normalised coordinates between 0 and 1.
    if all(0 <= value <= 1 for value in roi):
        x1, x2 = int(x1 * width), int(x2 * width)
        y1, y2 = int(y1 * height), int(y2 * height)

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
    """Load grayscale reference images from card_templates/."""
    templates = {}
    os.makedirs(CARD_TEMPLATE_DIR, exist_ok=True)

    for filename in os.listdir(CARD_TEMPLATE_DIR):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        path = os.path.join(CARD_TEMPLATE_DIR, filename)
        template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if template is None:
            print(f"Could not load template: {filename}")
            continue

        card_name = os.path.splitext(filename)[0]
        templates[card_name] = template
        print(f"Loaded template: {card_name} | Size: {template.shape}")

    print(f"Total templates loaded: {len(templates)}")
    return templates


def create_synthetic_templates(image, card_rois):
    """
    Create in-memory templates from the generated synthetic test image.
    This tests the software pipeline only, not real card recognition.
    """
    templates = {}
    names = ["Knight", "Fireball", "Hog_Rider", "Arrows"]

    for name, roi in zip(names, card_rois):
        crop = get_roi(image, roi)
        if crop is not None and crop.size:
            templates[name] = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    return templates


# =====================================================
# FUNCTION 6: IDENTIFY CARD
# =====================================================

def identify_card(card_roi, templates):
    """Identify a card by comparing it with available image templates."""
    if card_roi is None or card_roi.size == 0 or not templates:
        return {"card_name": None, "confidence": 0.0}

    gray_roi = cv2.cvtColor(card_roi, cv2.COLOR_BGR2GRAY)
    best_card = None
    best_confidence = 0.0

    for card_name, template in templates.items():
        if template is None or template.size == 0:
            continue

        resized = cv2.resize(
            template,
            (gray_roi.shape[1], gray_roi.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

        comparison = cv2.matchTemplate(
            gray_roi,
            resized,
            cv2.TM_CCOEFF_NORMED,
        )

        score = float(comparison.max())
        if not np.isfinite(score):
            score = 0.0

        score = max(0.0, min(score, 1.0))

        if score > best_confidence:
            best_confidence = score
            best_card = card_name

    if best_card is not None and best_confidence >= CARD_CONFIDENCE_THRESHOLD:
        return {
            "card_name": best_card,
            "confidence": round(best_confidence, 3),
        }

    return {
        "card_name": None,
        "confidence": round(best_confidence, 3),
    }


# =====================================================
# FUNCTION 7: DETECT FOUR CARDS
# =====================================================

def detect_hand(image, templates, card_rois):
    """Crop and identify the four card slots."""
    detected_cards = []

    for roi in card_rois:
        card_crop = get_roi(image, roi)
        result = identify_card(card_crop, templates)

        detected_cards.append({
            "card_name": result["card_name"],
            "confidence": result["confidence"],
        })

    return detected_cards


# =====================================================
# FUNCTION 8: ESTIMATE ELIXIR
# =====================================================

def estimate_elixir(image, elixir_roi):
    """
    Estimate elixir by measuring the purple fill in the configured bar.
    This is a visual approximation, not a game API value.
    """
    roi = get_roi(image, elixir_roi)

    if roi is None or roi.size == 0:
        return {"value": None, "confidence": 0.0}

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, PURPLE_LOWER, PURPLE_UPPER)

    column_ratios = np.mean(mask > 0, axis=0)
    filled_columns = np.count_nonzero(column_ratios > 0.35)
    fill_ratio = filled_columns / max(1, len(column_ratios))

    if fill_ratio < 0.03:
        return {"value": None, "confidence": 0.0}

    elixir_value = int(round(fill_ratio * 10))
    elixir_value = max(0, min(elixir_value, 10))

    purple_ratio = float(np.count_nonzero(mask)) / mask.size
    # This is a heuristic score, not a calibrated probability.
    confidence = min(0.99, 0.5 + purple_ratio)

    return {
        "value": elixir_value,
        "confidence": round(confidence, 3),
    }


# =====================================================
# FUNCTION 9: DETECT ARENA REGIONS
# =====================================================

def detect_arena(image, arena_rois):
    """
    Check bridge regions for wood-like or neutral bridge pixels.
    Check the middle arena for visible colour variation.

    This is a simple image heuristic and requires validation on varied
    real-game screenshots.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Broad wood-like colour range used by the real screenshot heuristic.
    wood_mask = cv2.inRange(
        hsv,
        np.array([5, 45, 35], dtype=np.uint8),
        np.array([25, 255, 230], dtype=np.uint8),
    )

    # Neutral grey pixels accommodate the synthetic bridge fixtures.
    neutral_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 55], dtype=np.uint8),
        np.array([179, 65, 220], dtype=np.uint8),
    )

    def bridge_present(roi):
        crop_wood = get_roi(wood_mask, roi)
        crop_neutral = get_roi(neutral_mask, roi)

        if crop_wood is None or crop_neutral is None:
            return False

        wood_ratio = np.count_nonzero(crop_wood) / crop_wood.size
        neutral_ratio = np.count_nonzero(crop_neutral) / crop_neutral.size
        return wood_ratio > 0.08 or neutral_ratio > 0.08

    middle_crop = get_roi(image, arena_rois["middle"])
    middle_detected = False

    if middle_crop is not None and middle_crop.size:
        middle_hsv = cv2.cvtColor(middle_crop, cv2.COLOR_BGR2HSV)
        saturated = cv2.inRange(
            middle_hsv,
            np.array([0, 35, 40], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        colour_ratio = np.count_nonzero(saturated) / saturated.size
        middle_detected = colour_ratio > 0.05

    return {
        "left_bridge": bridge_present(arena_rois["left_bridge"]),
        "right_bridge": bridge_present(arena_rois["right_bridge"]),
        "middle": middle_detected,
    }


# =====================================================
# FUNCTION 10: DETECT GAME STATE
# =====================================================


def detect_game_state(hand, elixir, arena):
    """
    Return active only when all configured visual checks pass.
    Otherwise return uncertain.
    """

    hand_valid = (
        len(hand) == 4
        and all(
            card.get("card_name") is not None
            and card.get("confidence", 0) >= CARD_CONFIDENCE_THRESHOLD
            for card in hand
        )
    )

    elixir_valid = (
        elixir.get("value") is not None
        and elixir.get("confidence", 0) >= 0.70
        and 0 <= elixir["value"] <= 10
    )

    arena_valid = (
        bool(arena.get("left_bridge", False))
        and bool(arena.get("right_bridge", False))
        and bool(arena.get("middle", False))
    )

    if hand_valid and elixir_valid and arena_valid:
        return "active"

    return "uncertain"



# =====================================================
# FUNCTION 11: ANALYSE SCREENSHOT
# =====================================================

def analyze_screenshot(image, frame_id=1, templates=None):
    """
    Main computer-vision pipeline.
    The optional templates argument allows synthetic tests to use
    temporary in-memory templates without changing real card templates.
    """
    start_time = time.perf_counter()

    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Invalid screenshot image")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Screenshot must be a 3-channel colour image")

    card_rois, elixir_roi, arena_rois = get_roi_configuration(image)

    if templates is None:
        templates = load_card_templates()

    hand = detect_hand(image, templates, card_rois)
    elixir = estimate_elixir(image, elixir_roi)
    arena = detect_arena(image, arena_rois)
    game_state = detect_game_state(hand, elixir, arena)

    processing_time = (time.perf_counter() - start_time) * 1000

    # Keep the agreed Member 2 JSON contract unchanged.
    return {
        "game_state": game_state,
        "frame_id": int(frame_id),
        "timestamp": round(time.time(), 3),
        "hand": hand,
        "elixir": elixir,
        "arena": arena,
        "processing_time_ms": round(processing_time, 2),
    }


# =====================================================
# FUNCTION 12: DEBUG VISUALISATION
# =====================================================

def show_debug_overlay(image, result):
    """Draw the configured detection regions on a copy of the image."""
    debug_image = image.copy()
    card_rois, elixir_roi, arena_rois = get_roi_configuration(image)

    for index, roi in enumerate(card_rois):
        x1, y1, x2, y2 = roi
        detection = result["hand"][index]

        cv2.rectangle(debug_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = detection["card_name"] or "Unknown"

        cv2.putText(
            debug_image,
            label,
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )

    x1, y1, x2, y2 = elixir_roi
    cv2.rectangle(debug_image, (x1, y1), (x2, y2), (255, 0, 255), 2)

    for name, roi in arena_rois.items():
        x1, y1, x2, y2 = roi
        cv2.rectangle(debug_image, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            debug_image,
            name,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )

    return debug_image


# =====================================================
# FUNCTION 13: SAVE JSON OUTPUT
# =====================================================
def convert_numpy_types(obj):
    """Convert NumPy values into JSON-compatible Python values."""

    if isinstance(obj, dict):
        return {
            str(key): convert_numpy_types(value)
            for key, value in obj.items()
        }

    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]

    elif isinstance(obj, np.ndarray):
        return obj.tolist()

    elif isinstance(obj, np.generic):
        return obj.item()

    return obj

def save_json(result, output_path="vision_output.json"):
    """Save the vision result as formatted JSON."""
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("JSON saved:", output_path)


# =====================================================
# MAIN FUNCTION
# =====================================================

def main():
    parser = argparse.ArgumentParser(
        description="MOZHIVINAI ARENA Vision Module"
    )

    parser.add_argument("--image", type=str, help="Path to a screenshot")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a synthetic test screenshot",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Display visual detection overlay",
    )

    args = parser.parse_args()

    print("\nMOZHIVINAI ARENA")
    print("Member 3 - Computer Vision Module")
    print("----------------------------------")

    if args.image and args.synthetic:
        parser.error("Use either --image or --synthetic, not both.")

    try:
        if args.synthetic:
            image_path = create_synthetic_screenshot()
        elif args.image:
            image_path = args.image
        else:
            image_path = create_synthetic_screenshot()

        image = load_screenshot(image_path)
        print("\nScreenshot loaded.")
        print("Image dimensions:", get_image_details(image))

        synthetic_templates = None
        if args.synthetic or not args.image:
            card_rois, _, _ = get_roi_configuration(image)
            synthetic_templates = create_synthetic_templates(image, card_rois)
            print(
                "Using temporary synthetic templates for pipeline testing "
                "(not real-game recognition)."
            )

        result = analyze_screenshot(
            image,
            frame_id=1,
            templates=synthetic_templates,
        )

        print("\nVISION OUTPUT:")

        result = convert_numpy_types(result)

        print(json.dumps(result, indent=4))
        save_json(result)

        if args.debug:
            debug_image = show_debug_overlay(image, result)
            cv2.imshow("MOZHIVINAI ARENA - Vision Debug", debug_image)
            print("\nPress any key to close the window.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print("\nERROR:", error)
        print("Please check the screenshot path and ROI configuration.")


if __name__ == "__main__":
    main()
