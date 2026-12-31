"""Peak GPU memory and speed of one real training step for a batch size. Usage: bench.py <batch size>"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
os.environ.update(KERAS_BACKEND="jax", TF_CPP_MIN_LOG_LEVEL="3")
# One big block, otherwise fragmentation limits the batch size
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
import jax
jax.devices()
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import keras
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
from src.losses_and_metrics import Bad3, EndPointError, ReconstructionLoss
from src.madnet import MADNet

bs, rng = int(sys.argv[1]), np.random.default_rng(0)
x = {k: rng.random((bs, 480, 640, 3), "f4") for k in ("left_input", "right_input")}
x["disp_map"] = rng.random((bs, 480, 640, 1), "f4") * 50
model = MADNet(mad_loss="multiscale")
model.compile(optimizer=keras.optimizers.AdamW(1e-4), loss=ReconstructionLoss(), metrics=[EndPointError(), Bad3()])
ds = tf.data.Dataset.from_tensors(x).repeat()
model.fit(ds, steps_per_epoch=5, verbose=0)
steps, start = max(20, 2000 // bs), time.time()
model.fit(ds, steps_per_epoch=steps, verbose=0)
speed = steps * bs / (time.time() - start)
model.evaluate(ds, steps=3, verbose=0)
stats = jax.devices()[0].memory_stats()
print(f"BENCH batch {bs}: peak {stats['peak_bytes_in_use'] / 2**30:.1f} of {stats['bytes_limit'] / 2**30:.1f} GiB, {speed:.0f} pairs/s")
