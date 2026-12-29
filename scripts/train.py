import argparse
import os
import sys
from types import SimpleNamespace

import yaml

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(root_path)

parser = argparse.ArgumentParser(description="Train MADNet from a YAML config (jax, tensorflow or torch backend).")
parser.add_argument(
    "--config",
    default=os.path.join(root_path, "configs/train_config.yaml"),
    help="Path to a training config YAML file.",
)
args_cli = parser.parse_args()

with open(args_cli.config, "r") as f:
    raw_cfg = yaml.safe_load(f)

# The backend must be locked in before the first `import keras` anywhere in
# the process, so this has to happen before importing src.train_preprocessing.
from src.config_preprocessing import normalize_config, peek_backend

os.environ.setdefault("KERAS_BACKEND", peek_backend(raw_cfg))
print(f"Using Keras backend: {os.environ['KERAS_BACKEND']}")

if os.environ["KERAS_BACKEND"] == "jax":
    # By default jax preallocates ~75-90% of GPU memory in one big upfront
    # chunk rather than growing as needed. On a GPU that's also driving a
    # desktop (e.g. WSL2), the memory actually free at that instant can be
    # well under what nvidia-smi reports, so that big upfront grab is prone
    # to a spurious CUDA_ERROR_OUT_OF_MEMORY even when plenty is free
    # overall. Disabling preallocation makes jax grow its allocation
    # incrementally instead, which is far more resilient to that.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    # tf.data is used for the input pipeline regardless of backend, but the
    # model runs on jax here, and TF and jax will each try to claim GPU
    # memory if both can see the device. tf.config.set_visible_devices([],
    # "GPU") is unreliable for this: something earlier in the import chain
    # (before this process's tensorflow import point) may already initialize
    # TF's GPU device, which is too late for that API to take effect. So:
    # claim the GPU for jax first, then hide it from TF via
    # CUDA_VISIBLE_DEVICES, which is enforced at CUDA-context-creation time
    # per library, not just once process-wide - jax keeps the device handle
    # it already has, and TF (initializing its own context after this point)
    # sees no GPU and falls back to CPU, which is all it needs for data loading.
    import jax
    jax.devices()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    # Import tensorflow ourselves, right here, as the first thing in the
    # process that touches it, and hide the GPU from it explicitly too -
    # don't rely solely on the env var above taking effect in time.
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")

from src.train_preprocessing import run_train

cfg = normalize_config(raw_cfg)
args = SimpleNamespace(**cfg)

history = run_train(args)
