"""Local inference on an authorized test image with a trusted research export."""

from pathlib import Path
import json, hashlib, argparse
from PIL import Image, ImageOps
import tensorflow as tf
import numpy as np
from scipy.special import softmax


def predict(directory, image):
    path = directory / "grader.keras"
    card = json.loads((directory / "grader_metadata.json").read_text())
    if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != card["sha256"]:
        raise ValueError("Weights and calibration must come from the same run.")
    model = tf.keras.models.load_model(path, compile=False)
    with Image.open(image) as im:
        pixels = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    x = tf.image.resize_with_pad(pixels, 224, 224)
    y = model(tf.stack([x, tf.reverse(x, [1])]), training=False).numpy()
    prob = softmax(
        np.mean(np.log(np.maximum(y, 1e-15)), 0) / card["calibration_temperature"]
    )
    return dict(zip(card["classes"], map(float, prob)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("image", type=Path)
    a = p.parse_args()
    print("Research scores only. No quality, fundus or diagnostic checks.")
    print(predict(a.directory, a.image))
