"""
Creates the picture that compares the adaptation methods (images/adaptation_results.png).

Columns: left image, the KITTI model, then the FlyingThings3D model with Full MAD
(all 6 modules), with MAD (1 random module) and without adaptation.
The models adapt to the images of the dataset one by one, without groundtruth, and
start over at the end of the dataset. Row i is the prediction for image i of the
dataset after i * every steps.

With --disp_dir it also saves the end point error (EPE) of each method over all the
steps to a .json file next to the picture.

python scripts/adaptation_results.py --left_dir left --right_dir right --disp_dir left_disp --output results.png

Set the KERAS_BACKEND environment variable to use another backend than jax.
"""
import argparse
import json
import os
import random
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--left_dir", required=True, help="Folder with the left rectified images")
parser.add_argument("--right_dir", required=True, help="Folder with the right rectified images")
parser.add_argument("--disp_dir", help="Folder with the left disparity maps, only used for the EPE")
parser.add_argument("--flyingthings_weights", default="flyingthings", help="Pretrained weights name or path of a weights file")
parser.add_argument("--kitti_weights", default="kitti", help="Pretrained weights name or path of a weights file")
parser.add_argument("--output", required=True, help="Path of the picture (.png)")
parser.add_argument("--every", type=int, default=250, help="Adaptation steps between the rows")
parser.add_argument("--rows", type=int, default=8)
parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate of the adaptation")
parser.add_argument("--mad_loss", default="final", help='"final", "multiscale" or "module"')
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--width", type=int, default=640)
args = parser.parse_args()

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if os.environ["KERAS_BACKEND"] == "jax":
    # jax must claim the GPU before tensorflow is imported
    import jax
    jax.devices()
import tensorflow as tf
if os.environ["KERAS_BACKEND"] != "tensorflow":
    # TensorFlow only loads the data, so leave the GPU to the backend
    tf.config.set_visible_devices([], "GPU")
import keras
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.losses_and_metrics import SSIMLoss
from src.madnet import MADNet
from src.model_layers import colorize_img
from src.preprocessing import StereoDatasetCreator
from src.pretrained import load_pretrained


def make_dataset():
    return StereoDatasetCreator(
        args.left_dir, args.right_dir, args.height, args.width, batch_size=1, disp_dir=args.disp_dir)()


def make_model(weights, num_modules):
    # The same modules get selected every time
    keras.utils.set_random_seed(0)
    random.seed(0)
    model = MADNet(num_adapt_modules=num_modules or 6, mad_mode="random", mad_loss=args.mad_loss)
    image = keras.ops.zeros((1, args.height, args.width, 3))
    _ = model({"left_input": image, "right_input": image})
    load_pretrained(model, weights)
    model.compile(optimizer=keras.optimizers.Adam(args.lr), loss=SSIMLoss())
    return model


def run(weights, num_modules, images):
    """
    Goes through the dataset, adapting num_modules modules per step (0 is no adaptation).
    Returns the disparities of the images and the EPE of every step.
    """
    model = make_model(weights, num_modules)
    disparities, errors = [], []
    steps = args.every * (len(images) - 1) + 1
    for step, data in enumerate(make_dataset().repeat().take(steps).as_numpy_iterator()):
        groundtruth = data.pop("disp_map", None)
        if num_modules:
            prediction = keras.ops.convert_to_numpy(model.adapt_step(data))
        elif groundtruth is not None:
            prediction = model.predict_on_batch(data)
        if groundtruth is not None:
            valid = groundtruth > 0
            errors.append(float(np.abs(prediction - groundtruth)[valid].mean()))
        if step % args.every == 0:
            disparities.append(model.predict_on_batch(images[step // args.every]))
    return disparities, errors


def summarize(errors):
    num_images = len(os.listdir(args.left_dir))
    quarter = max(1, len(errors) // 4)
    return {
        "epe_all_steps": round(float(np.mean(errors)), 3),
        # Every image is still new to the model here
        "epe_first_pass": round(float(np.mean(errors[:num_images])), 3),
        "epe_first_quarter": round(float(np.mean(errors[:quarter])), 3),
        "epe_last_quarter": round(float(np.mean(errors[-quarter:])), 3),
        "median": round(float(np.median(errors)), 3),
    }


def draw(images, columns):
    height, width, left, top = args.height, args.width, 100, 80
    font_path = os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf")
    font = ImageFont.truetype(font_path, 60)

    def to_image(array):
        return Image.fromarray(np.uint8(np.clip(keras.ops.convert_to_numpy(array), 0, 1) * 255 + 0.5))

    picture = Image.new("RGB", (left + width * (len(columns) + 1), top + height * len(images)), "white")
    for i, title in enumerate(["Left RGB", *columns]):
        center = (left + width * i + width // 2, top // 2)
        ImageDraw.Draw(picture).text(center, title, fill="black", font=font, anchor="mm")
    for row, image in enumerate(images):
        y = top + height * row
        label = Image.new("RGB", (height, left), "white")
        ImageDraw.Draw(label).text((height // 2, left // 2), f"Step {row * args.every}", fill="black", font=font, anchor="mm")
        picture.paste(label.rotate(90, expand=True), (0, y))
        picture.paste(to_image(image["left_input"][0]), (left, y))
        for i, disparities in enumerate(columns.values(), start=1):
            picture.paste(to_image(colorize_img(disparities[row], cmap="jet")[0]), (left + width * i, y))
    return picture


def main():
    images = [
        {key: data[key] for key in ("left_input", "right_input")}
        for data in make_dataset().take(args.rows).as_numpy_iterator()
    ]
    methods = {
        "Pretrained Kitti": (args.kitti_weights, 0),
        "Full MAD": (args.flyingthings_weights, 6),
        "MAD": (args.flyingthings_weights, 1),
        "No Adaptation": (args.flyingthings_weights, 0),
    }
    columns, scores = {}, {}
    for name, (weights, num_modules) in methods.items():
        columns[name], errors = run(weights, num_modules, images)
        if errors:
            scores[name] = summarize(errors)
            print("PREDICT adaptation", name, json.dumps(scores[name]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    draw(images, columns).save(args.output)
    if scores:
        with open(os.path.splitext(args.output)[0] + ".json", "w") as f:
            json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
