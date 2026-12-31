
VALID_BACKENDS = {"jax", "tensorflow", "torch"}


def peek_backend(raw_cfg: dict, default: str = "jax") -> str:
    """
    Reads the `backend` key from a raw (not yet normalized) config dict.
    This must be called, and `os.environ["KERAS_BACKEND"]` set from its
    result, before `keras` (or anything that imports it) is imported
    anywhere in the process - the backend is locked in at first import.
    """
    backend = str((raw_cfg or {}).get("backend") or default).strip().lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Config key 'backend' must be one of {sorted(VALID_BACKENDS)}. Got: {backend!r}")
    return backend


# Normalize and validate config values coming from YAML (strings, numbers, booleans)
def _coerce_bool(val):
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(val)

def normalize_config(cfg: dict) -> dict:
    out = dict(cfg or {})
    int_keys = ["search_range", "height", "width", "batch_size", "num_epochs", "epoch_steps", "save_freq", "epoch_evals", "num_adapt_modules", "warmup_steps", "val_images"]
    float_keys = ["lr", "min_lr", "weight_decay"]
    bool_keys = ["shuffle", "log_tensorboard", "augment", "augment_geometry", "compact_transfer"]

    for k in int_keys:
        if k in out and out[k] is not None:
            try:
                out[k] = int(out[k])
            except Exception:
                raise ValueError(f"Config key '{k}' must be an integer. Got: {out[k]!r}")

    for k in float_keys:
        if k in out and out[k] is not None:
            try:
                out[k] = float(out[k])
            except Exception:
                raise ValueError(f"Config key '{k}' must be a float. Got: {out[k]!r}")

    for k in bool_keys:
        if k in out:
            out[k] = _coerce_bool(out[k])

    out["backend"] = peek_backend(out)

    # Normalize empty strings to None for path-like fields
    for k in ["train_left_dir", "train_right_dir", "train_disp_dir", "train_right_disp_dir", "val_left_dir", "val_right_dir", "val_disp_dir", "weights_path", "output_dir", "cache_dir"]:
        if k in out and isinstance(out[k], str) and out[k].strip() == "":
            out[k] = None

    # Provide sensible defaults if missing
    if out.get("num_adapt_modules") is None:
        out["num_adapt_modules"] = 6
    if out.get("mad_mode") is None:
        out["mad_mode"] = "random"
    if out.get("mad_loss") is None:
        out["mad_loss"] = "final"
    for key, default in {"min_lr": 0.0, "warmup_steps": 0, "weight_decay": 0.004}.items():
        if out.get(key) is None:
            out[key] = default
    out.setdefault("compact_transfer", False)
    out.setdefault("augment_geometry", False)
    # Optional keys
    for key in ("cache_dir", "val_images", "train_right_disp_dir"):
        out.setdefault(key, None)
    if "output_dir" not in out or out.get("output_dir") is None:
        out["output_dir"] = "./model_weights"

    return out