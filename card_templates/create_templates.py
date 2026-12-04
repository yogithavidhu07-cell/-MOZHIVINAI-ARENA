
import cv2
import os

# Load the real Clash Royale screenshot
image_path = "sample_screenshots/real_battle.png"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Could not load real_battle.png")

# Create template folder if it doesn't exist
os.makedirs("card_templates", exist_ok=True)

# Approximate card positions from your screenshot
card_rois = {
    "Goblin_Barrel": (137, 590, 226, 679),
    "Goblin_Hut": (230, 590, 318, 679),
    "Baby_Dragon": (322, 590, 410, 679),
    "Barbarians": (414, 590, 503, 679)
}

for card_name, (x1, y1, x2, y2) in card_rois.items():
    card = image[y1:y2, x1:x2]

    if card.size == 0:
        print("Could not crop:", card_name)
        continue

    output_path = f"card_templates/{card_name}.png"
    cv2.imwrite(output_path, card)

    print("Template saved:", output_path)

print("\nAll four card templates created!")
