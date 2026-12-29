#!/usr/bin/env python3
import os
import sys
import traceback
import yaml
import importlib
import inspect
import numpy as np

try:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.append(repo_root)

    from types import SimpleNamespace
    try:
        from src.config_preprocessing import normalize_config
    except Exception:
        normalize_config = None

    config_path = os.path.join(repo_root, "configs/train_config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if normalize_config is not None:
        cfg = normalize_config(cfg)

    args = SimpleNamespace(**cfg)
    weights_path = getattr(args, "weights_path", None)
    if not weights_path:
        raise ValueError("weights_path not set in config")

    print("Configured weights_path:", weights_path)
    print("Exists:", os.path.exists(weights_path))
    if os.path.exists(weights_path):
        print("Size (bytes):", os.path.getsize(weights_path))

    import keras
    import tensorflow as tf

    model = None
    try:
        print("Attempting to load model without custom_objects...")
        model = keras.saving.load_model(weights_path, compile=False)
    except Exception as e:
        print("First load attempt failed:")
        traceback.print_exc()
        print("Trying to auto-collect custom objects from src modules...")
        custom_objects = {}
        # Try importing likely modules with custom layers
        for mod_name in ["src.madnet", "src.model_layers", "src.model_layers", "src.preprocessing"]:
            try:
                mod = importlib.import_module(mod_name)
                for name, obj in inspect.getmembers(mod):
                    if inspect.isclass(obj) or inspect.isfunction(obj):
                        custom_objects[name] = obj
            except Exception:
                # ignore missing modules
                pass
        if custom_objects:
            try:
                print(f"Retrying load with {len(custom_objects)} custom objects...")
                model = keras.saving.load_model(weights_path, custom_objects=custom_objects, compile=False)
            except Exception:
                print("Second load attempt also failed:")
                traceback.print_exc()
        else:
            print("No custom objects found to try.")

    if model is None:
        raise RuntimeError("Failed to load model. See errors above.")

    print("Model loaded successfully.")
    try:
        # model.summary() can be large; print a short summary
        print("Model summary:")
        model.summary()
    except Exception:
        print("Could not call model.summary()")

    weights = model.weights
    print(f"Total weight tensors: {len(weights)}")

    # If the model has no weights yet, try to build it using config values
    if len(weights) == 0:
        print("No weights found on the model object — attempting to build the model to create variables...")
        # Use config values if available, else fallback to common sizes
        h = getattr(args, "height", 480)
        w = getattr(args, "width", 640)
        c = 3
        batch = 1
        try:
            input_shape = {
                "left_input": (batch, h, w, c),
                "right_input": (batch, h, w, c),
                # disparity input is optional for prediction but include a placeholder
                "disp_map": (batch, h, w, 1),
            }
            print(f"Calling model.build with input_shape={input_shape}...")
            model.build(input_shape)
        except Exception as e:
            print("model.build failed, will try a dummy forward pass instead:")
            traceback.print_exc()
            try:
                # Create dummy tensors and call the model to ensure variables are created
                dummy_inputs = {
                    "left_input": tf.zeros((batch, h, w, c), dtype=tf.float32),
                    "right_input": tf.zeros((batch, h, w, c), dtype=tf.float32),
                }
                print("Running a dummy forward pass to force variable creation...")
                _ = model(dummy_inputs, training=False)
            except Exception:
                print("Dummy forward pass failed:")
                traceback.print_exc()

        # Re-fetch weights after build/call
        weights = model.weights
        print(f"Total weight tensors after build/call: {len(weights)}")

    total_params = 0
    for i, w in enumerate(weights, 1):
        try:
            arr = w.numpy()
        except Exception:
            # fallback for Keras variable-like objects
            try:
                arr = np.asarray(w)
            except Exception:
                arr = None
        name = getattr(w, 'name', f'weight_{i}')
        if arr is None:
            print(f"{i}: {name} - <could not convert to numpy>")
            continue
        shape = arr.shape
        size = arr.size
        total_params += size
        flat_preview = np.array2string(arr.ravel()[:10], threshold=10)
        print(f"{i}: {name} shape={shape} dtype={arr.dtype} size={size} preview={flat_preview}")

    print(f"Total params (sum of sizes): {total_params}")

except Exception:
    print("Unhandled exception in test_load_weights.py:")
    traceback.print_exc()
    sys.exit(2)
