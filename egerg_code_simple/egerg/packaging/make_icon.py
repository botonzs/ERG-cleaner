"""Draws the ERG Cleaner icon (an ERG-like wave on a blue square): icon.png, icon.ico.

Run from the project root:  python egerg/packaging/make_icon.py   (needs Pillow and numpy)
"""
import os

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 1024
image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
draw = ImageDraw.Draw(image)
draw.rounded_rectangle([40, 40, SIZE - 40, SIZE - 40], radius=200, fill=(37, 99, 235, 255))
t = np.linspace(0, 1, 400)
# a-wave dip, b-wave peak, slow return: an ERG-like response
wave = (-0.35 * np.exp(-((t - 0.28) / 0.05) ** 2) + 0.9 * np.exp(-((t - 0.45) / 0.09) ** 2)
        - 0.15 * np.exp(-((t - 0.75) / 0.12) ** 2))
x = 150 + t * (SIZE - 300)
y = SIZE * 0.6 - wave * SIZE * 0.38
draw.line(list(zip(x, y)), fill=(255, 255, 255, 255), width=58, joint="curve")
image.save(os.path.join(HERE, "icon.png"))
image.save(os.path.join(HERE, "icon.ico"), sizes=[(16, 16), (32, 32), (48, 48), (64, 64),
                                                   (128, 128), (256, 256)])
print("wrote icon.png, icon.ico")
