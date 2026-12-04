
import cv2
import numpy as np
import os

TEMPLATE_DIR = "card_templates"

os.makedirs(TEMPLATE_DIR, exist_ok=True)

# These names must match the synthetic screenshot.
card_names = [
    "Knight",
    "Fireball",
    "Hog Rider",
    "Arrows"
]

for card_name in card_names:

    # Same dimensions as the card ROI
    card = np.zeros((170, 145, 3), dtype=np.uint8)

    # Same background colour as synthetic screenshot
    card[:] = (180, 160, 120)

    # Same text style and position
    cv2.putText(
        card,
        card_name,
        (8, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2
    )

    file_path = os.path.join(
        TEMPLATE_DIR,
        card_name + ".png"
    )

    cv2.imwrite(file_path, card)

    print("Created:", file_path)

print("\nAll matching synthetic templates created!")
