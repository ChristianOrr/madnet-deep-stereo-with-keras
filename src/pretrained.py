import keras
from keras.src.utils import file_utils

PRETRAINED_URL = "https://huggingface.co/ChristianOrr/madnet_keras/resolve/main/"
# The other files in that repo (synthetic.h5, kitti.h5, ...) are for the original
# TensorFlow 2 code. Their layers are different, so they can't be used here.
PRETRAINED_FILES = {
    # Best on FlyingThings3D, and the best start for finetuning
    "flyingthings": "flyingthings_keras3.weights.h5",
    # Earlier epoch of the same training, better on new images without finetuning
    "flyingthings_general": "flyingthings_general_keras3.weights.h5",
    "kitti": "kitti_keras3.weights.h5",
}
# Name from the original code
PRETRAINED_FILES["synthetic"] = PRETRAINED_FILES["flyingthings"]


def load_pretrained(model, weights):
    """
    Loads weights into a model that already has its variables.
    Args:
        weights: None (keep the current weights), a name in PRETRAINED_FILES
            (downloaded on first use) or the path of a weights file
    """
    if weights is None:
        return
    if weights in PRETRAINED_FILES:
        name = PRETRAINED_FILES[weights]
        weights = keras.utils.get_file("madnet_" + name, PRETRAINED_URL + name, cache_subdir="models")
    elif not file_utils.exists(weights):
        raise ValueError(
            f"weights_path should be null, one of {sorted(PRETRAINED_FILES)} "
            f"or the path of an existing weights file. Got: {weights!r}"
        )
    model.load_weights(weights)
