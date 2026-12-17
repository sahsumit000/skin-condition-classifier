"""Usage: python predict.py path/to/image.jpg"""
import sys

from PIL import Image, ImageOps

from common import load_model, predict_image

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
model, classes = load_model("models/best.pt")
image = ImageOps.exif_transpose(Image.open(sys.argv[1]))
for name, prob in list(predict_image(model, classes, image).items())[:3]:
    print(f"{name:25s} {prob:.1%}")
print("Educational use only. This is not a diagnosis.")
