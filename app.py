"""Web demo: python app.py"""
import gradio as gr
from PIL import ImageOps

from common import load_model, predict_image

model, classes = load_model("models/best.pt")


def classify(image):
    if image is None:
        return None
    return predict_image(model, classes, ImageOps.exif_transpose(image))


gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Skin image"),
    outputs=gr.Label(num_top_classes=3, label="Model scores"),
    title="Skin Condition Classifier",
    description="Educational demo only, not a diagnosis. The model always picks one of its "
                "trained classes, even for unrelated images. See a doctor about any skin concern.",
).launch()
