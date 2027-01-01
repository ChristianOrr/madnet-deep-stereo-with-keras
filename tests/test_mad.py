"""
MAD training checks. The backend is fixed per process, so run once for each:
    KERAS_BACKEND=jax python tests/test_mad.py
    KERAS_BACKEND=tensorflow python tests/test_mad.py
    KERAS_BACKEND=torch python tests/test_mad.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import keras
import tensorflow as tf

from src.callbacks import evaluate_batch
from src.losses_and_metrics import Bad3, EndPointError, ReconstructionLoss, SSIMLoss
from src.madnet import MADNet
from src.model_layers import WarpImageBlock
from src.preprocessing import StereoDatasetCreator

_images = np.random.default_rng(0).random((2, 64, 136, 3), dtype="float32")
STEREO = {"left_input": _images[:, :, :128], "right_input": _images[:, :, 4:132]}
STEREO_GT = {**STEREO, "disp_map": np.full((2, 64, 128, 1), 4.0, "float32")}


def make_model(num_adapt_modules, mad_mode="sequential", supervised=False, mad_loss="final", optimizer=None):
    model = MADNet(num_adapt_modules=num_adapt_modules, mad_mode=mad_mode, mad_loss=mad_loss)
    y_pred = model(as_tensors(STEREO))
    image, flow = np.zeros((1, 8, 8, 4), "float32"), np.zeros((1, 8, 8, 1), "float32")
    model.warp_block([image, flow])
    model.M6.warp_image_block([image, flow])
    model.compile(
        optimizer=optimizer or keras.optimizers.AdamW(1e-3),
        loss=ReconstructionLoss() if supervised else SSIMLoss(),
        metrics=[EndPointError(), Bad3()],
    )
    model.compute_loss(x=as_tensors(STEREO_GT), y_pred=y_pred)
    model.compute_metrics(as_tensors(STEREO_GT), None, y_pred)
    model.reset_metrics()
    return model


def fit(model, data, steps):
    ds = tf.data.Dataset.from_tensors(data).repeat()
    return model.fit(ds, steps_per_epoch=steps, verbose=0).history


def as_tensors(data):
    return {key: keras.ops.convert_to_tensor(value) for key, value in data.items()}


def assert_same_update(actual, expected, before):
    # Relative to the size of the update, since Adam amplifies the rounding
    # noise of individual gradients that are close to zero.
    difference = sum(np.sum((a - e) ** 2) for a, e in zip(actual, expected)) ** 0.5
    update = sum(np.sum((e - b) ** 2) for e, b in zip(expected, before)) ** 0.5
    assert update > 0 and difference < 0.01 * update, (difference, update)


def values(variables):
    return [np.array(keras.ops.convert_to_numpy(v)) for v in variables]


def test_warp_shifts_pixels_by_the_disparity():
    right = STEREO["right_input"]
    disparity = np.full((2, 64, 128, 1), 3.5, "float32")
    warped = values([WarpImageBlock()([right, disparity])])[0]
    assert warped.shape == right.shape
    expected = (right[:, :, :-4] + right[:, :, 1:-3]) / 2
    np.testing.assert_allclose(warped[:, :, 4:], expected, atol=1e-5)


def test_modules_partition_the_trainable_variables():
    model = make_model(1)
    ids = [id(v) for module in model._module_variables() for v in module]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(v) for v in model.trainable_variables}


def check_step(supervised):
    data = STEREO_GT if supervised else STEREO
    vanilla = make_model(6, supervised=supervised)
    mad = make_model(2, supervised=supervised)
    mad.set_weights(vanilla.get_weights())
    before = values(mad.trainable_variables)
    fit(vanilla, data, 1)
    history = fit(mad, data, 1)
    expected, after = values(vanilla.trainable_variables), values(mad.trainable_variables)

    selected = {id(v) for module in mad._module_variables()[:2] for v in module}
    for i, v in enumerate(mad.trainable_variables):
        if id(v) in selected:
            assert_same_update([after[i]], [expected[i]], [before[i]])
            assert not np.array_equal(after[i], before[i]), v.path
        else:
            np.testing.assert_array_equal(after[i], before[i])
    slots = [v for v in mad.optimizer.variables if v.path.endswith(("momentum", "velocity"))]
    assert len(slots) == 2 * len(before)
    assert sum(bool(s.any()) for s in values(slots)) <= 2 * len(selected)
    assert set(history) == ({"loss", "EPE", "Bad3(%)"} if supervised else {"loss"})


def test_step_with_groundtruth():
    check_step(supervised=True)


def test_step_without_groundtruth():
    check_step(supervised=False)


def test_multiscale_loss():
    full, partial = make_model(6, mad_loss="multiscale"), make_model(2, mad_loss="multiscale")
    final = make_model(6)
    initial = full.get_weights()
    before = values(full.trainable_variables)
    for model in (full, partial, final):
        model.set_weights(initial)
        history = fit(model, STEREO, 1)
        # The reported loss is always the one of the final disparity
        np.testing.assert_allclose(history["loss"], values([full.compute_loss(
            x=as_tensors(STEREO), y_pred=full_prediction(full, initial))])[0], rtol=1e-3)
    full_values, partial_values, final_values = (values(m.trainable_variables) for m in (full, partial, final))
    selected = {id(v) for module in partial._module_variables()[:2] for v in module}
    for i, v in enumerate(partial.trainable_variables):
        if id(v) in selected:
            assert_same_update([partial_values[i]], [full_values[i]], [before[i]])
        else:
            np.testing.assert_array_equal(partial_values[i], before[i])
    # The extra losses must have an effect on the coarse modules
    coarse = [i for i, v in enumerate(final.trainable_variables) if id(v) in {id(u) for u in final._module_variables()[5]}]
    assert any(not np.allclose(full_values[i], final_values[i], atol=1e-5) for i in coarse)


def full_prediction(model, weights):
    current = model.get_weights()
    model.set_weights(weights)
    y_pred = keras.ops.convert_to_tensor(values([model(as_tensors(STEREO))])[0])
    model.set_weights(current)
    return y_pred


def test_compact_data():
    compact = {k: StereoDatasetCreator._to_uint16(v).numpy() for k, v in STEREO.items()}
    compact["disp_map"] = STEREO_GT["disp_map"].astype("float16")
    normal = {k: values([v])[0] for k, v in MADNet._to_float32(as_tensors(compact)).items()}
    for k, v in STEREO_GT.items():
        assert normal[k].dtype == "float32"
        np.testing.assert_allclose(normal[k], v, atol=2e-5)
    for data in (("left_input", "right_input", "disp_map"), ("left_input", "right_input")):
        # Adam amplifies rounding noise in the gradients, SGD doesn't
        first, second = (make_model(6, supervised="disp_map" in data, mad_loss="multiscale",
                                    optimizer=keras.optimizers.SGD(1e-3)) for _ in range(2))
        second.set_weights(first.get_weights())
        before = values(first.trainable_variables)
        a, b = (fit(m, {k: d[k] for k in data}, 1) for m, d in ((first, compact), (second, normal)))
        np.testing.assert_allclose(a["loss"], b["loss"], rtol=1e-5)
        assert_same_update(values(first.trainable_variables), values(second.trainable_variables), before)
    evaluated = [m.evaluate(tf.data.Dataset.from_tensors(d), verbose=0) for m, d in ((second, compact), (second, normal))]
    np.testing.assert_allclose(*evaluated, rtol=1e-5)


def test_data_loader():
    with tempfile.TemporaryDirectory() as folder:
        rng = np.random.default_rng(0)
        for name in ("left", "right", "disp"):
            os.makedirs(f"{folder}/{name}")
            for i in range(8):
                pixels = rng.integers(0, 255, (48, 96, 3), "uint8")
                if name == "disp":
                    # KITTI format, pixels * 256. Every image has its own disparity
                    pixels = np.full((48, 96, 1), 256 * 3 * (i + 1), "uint16")
                tf.io.write_file(f"{folder}/{name}/{i}.png", tf.io.encode_png(pixels))

        def load(**kwargs):
            dataset = StereoDatasetCreator(
                f"{folder}/left", f"{folder}/right", 32, 64, batch_size=2, disp_dir=f"{folder}/disp", **kwargs)()
            return [{k: v.numpy() for k, v in batch.items()} for batch in dataset.repeat(2)]

        decoded, created, cached = load(), load(cache_path=f"{folder}/c.bin"), load(cache_path=f"{folder}/c.bin")
        assert len(decoded) == 8 and decoded[0]["left_input"].shape == (2, 32, 64, 3)
        # Disparities scale with the width, 96 -> 64
        np.testing.assert_allclose([b["disp_map"][0].mean() for b in decoded[:4]], [2, 6, 10, 14], rtol=1e-5)
        for a, b, c in zip(decoded, created, cached):
            for key in a:
                np.testing.assert_allclose(a[key], b[key], atol=0.51 / 255)
                np.testing.assert_array_equal(b[key], c[key])

        order = [int(d) for b in load(shuffle=True, cache_path=f"{folder}/c.bin") for d in b["disp_map"][:, 0, 0, 0]]
        assert sorted(order[:8]) == sorted(order[8:]) and len(set(order[:8])) == 8
        # Every epoch has a new order
        assert order[:8] != order[8:]
        assert len(load(max_samples=4)) == 4
        for drop_remainder, sizes in ((True, [3, 3]), (False, [3, 3, 2])):
            batches = StereoDatasetCreator(
                f"{folder}/left", f"{folder}/right", 32, 64, batch_size=3, drop_remainder=drop_remainder)()
            assert [len(batch["left_input"]) for batch in batches] == sizes
        # The augmentation goes outside of [0, 1], that must survive the compact format
        image = tf.constant([[[-0.3, 0.0, 1.3]]])
        np.testing.assert_allclose(StereoDatasetCreator._to_uint16(image).numpy() * (2 / 65535) - 0.5, image, atol=2e-5)
        assert load(augment=True)[0]["left_input"].shape == (2, 32, 64, 3)
        try:
            StereoDatasetCreator(f"{folder}/left", f"{folder}/right", 16, 32, cache_path=f"{folder}/c.bin")()
        except ValueError:
            return
        raise AssertionError("A cache with other settings should be rejected")


def test_geometric_augmentation():
    # A smooth scene where the groundtruth of both views is known: x_right = x_left - d
    height, width, d = 64, 128, 6.0
    y, x = np.mgrid[0:height, 0:width].astype("float32")

    def scene(x):
        return np.stack([np.sin(x / 7 + y / 11), np.cos(x / 9 - y / 5), np.sin(x / 13 + y / 17)], -1).astype("float32")

    sample = {"left_input": scene(x), "right_input": scene(x + d)}
    sample.update({key: np.full((height, width, 1), d, "float32") for key in ("disp_map", "right_disp_map")})
    sample = {key: tf.constant(value) for key, value in sample.items()}
    with tempfile.TemporaryDirectory() as folder:
        creator = StereoDatasetCreator(folder, folder, height, width)

    def check(result, message):
        left, right, disp = (result[key].numpy() for key in ("left_input", "right_input", "disp_map"))
        position = x - disp[..., 0]
        low = np.clip(np.floor(position), 0, width - 2).astype(int)
        part = (position - low)[..., None]
        rows = y.astype(int)
        warped = right[rows, low] * (1 - part) + right[rows, low + 1] * part
        error = np.abs(warped - left)[position >= 0].mean()
        assert error < 0.01 and np.abs(right - left).mean() > 0.1, (message, error)

    original = {key: value for key, value in sample.items() if key != "right_disp_map"}
    check(original, "original")
    zoomed = creator._zoom(original, 1.2, 1.5, 0.3, 0.8)
    np.testing.assert_allclose(zoomed["disp_map"], 1.5 * d, rtol=1e-5)
    check(zoomed, "zoom")
    changed = 0
    for i in range(20):
        mirrored = creator._random_mirror(sample)
        assert set(mirrored) == set(original)
        result = creator._random_vertical_flip(creator._random_zoom(mirrored))
        check(result, i)
        changed += not np.array_equal(mirrored["left_input"], original["left_input"])
    assert 0 < changed < 20


def test_module_loss_trains_each_module_on_its_own_disparity():
    for data, supervised in ((STEREO, False), (STEREO_GT, True)):
        # A joint update must equal updating every module on its own, which only
        # holds if no module receives gradients from the loss of another one.
        joint = make_model(6, supervised=supervised, mad_loss="module")
        initial = joint.get_weights()
        before = values(joint.trainable_variables)
        fit(joint, data, 1)
        after = values(joint.trainable_variables)
        index = {id(v): i for i, v in enumerate(joint.trainable_variables)}
        for variables in joint._module_variables():
            assert any(not np.array_equal(after[index[id(v)]], before[index[id(v)]]) for v in variables)
        single = make_model(1, supervised=supervised, mad_loss="module")
        single.set_weights(initial)
        fit(single, data, 1)
        module = {index[id(v)] for v in joint._module_variables()[0]}
        for i, value in enumerate(values(single.trainable_variables)):
            if i in module:
                assert_same_update([value], [after[i]], [before[i]])
            else:
                np.testing.assert_array_equal(value, before[i])


def test_predict_with_adaptation():
    for mad_loss in ("final", "module"):
        adapted, trained = make_model(2, mad_loss=mad_loss), make_model(2, mad_loss=mad_loss)
        initial = adapted.get_weights()
        trained.set_weights(initial)
        batches = tf.data.Dataset.from_tensors(STEREO_GT).repeat(3)
        plain = adapted.predict(batches, verbose=0)
        output = adapted.predict(batches, verbose=0, adapt=True)
        assert output.shape == plain.shape == (6, 64, 128, 1)
        # The first batch is predicted before any update, later ones after
        np.testing.assert_allclose(output[:2], plain[:2], atol=1e-4)
        assert not np.allclose(output[4:], plain[4:], atol=1e-4)
        # Adapting is the same update as training without groundtruth
        fit(trained, STEREO, 3)
        assert_same_update(adapted.get_weights(), trained.get_weights(), initial)


def test_adaptation_on_single_images():
    # Batch size 1 uses different convolution kernels in torch
    model = make_model(6, mad_loss="module")
    initial = model.get_weights()
    model.adapt_step({key: value[:1] for key, value in STEREO.items()})
    assert any(not np.array_equal(a, b) for a, b in zip(model.get_weights(), initial))


def test_callback_metrics():
    for supervised in (False, True):
        model = make_model(6, supervised=supervised)
        data = as_tensors({key: value[:1] for key, value in STEREO_GT.items()})
        y_pred = model(data)
        before = values(model.metrics_variables)
        logs = evaluate_batch(model, data, y_pred)
        error = np.abs(values([y_pred])[0] - values([data["disp_map"]])[0])
        np.testing.assert_allclose(logs["EPE"], error.mean(), rtol=1e-4)
        np.testing.assert_allclose(logs["Bad3(%)"], 100 * (error > 3).mean(), rtol=1e-4)
        if supervised:
            np.testing.assert_allclose(logs["loss"], error.sum(), rtol=1e-4)
        else:
            assert 0 < logs["loss"] < 1
        np.testing.assert_array_equal(values(model.metrics_variables), before)


def test_module_selection():
    model = make_model(4)
    assert [model._select_modules() for _ in range(3)] == [(0, 1, 2, 3), (0, 1, 4, 5), (2, 3, 4, 5)]
    model = make_model(1, "random")
    assert len({model._select_modules() for _ in range(300)}) == 6


def test_config_and_save_roundtrip():
    model = make_model(3, mad_loss="module")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.keras")
        model.save(path)
        loaded = keras.saving.load_model(path, compile=False)
        config = loaded.get_config()
        other = make_model(6)
        other.load_weights(path)
    assert (config["search_range"], config["num_adapt_modules"], config["mad_mode"], config["mad_loss"]) == (
        2, 3, "sequential", "module"
    )
    expected, *others = values([m(as_tensors(STEREO)) for m in (model, other, loaded)])
    for actual in others:
        np.testing.assert_array_equal(actual, expected)


def test_invalid_arguments():
    for kwargs in ({"num_adapt_modules": 0}, {"num_adapt_modules": 7}, {"mad_mode": "other"}, {"mad_loss": "other"}):
        try:
            MADNet(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} should be rejected")


if __name__ == "__main__":
    print("backend:", keras.backend.backend())
    for name, test in list(globals().items()):
        # Optionally pass test names as arguments to only run those
        if name.startswith("test_") and name in (sys.argv[1:] or [name]):
            keras.utils.set_random_seed(0)
            test()
            print("passed", name)
