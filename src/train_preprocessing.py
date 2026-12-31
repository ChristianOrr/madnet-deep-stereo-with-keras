import csv
import math
import os
import sys
import tensorflow as tf
import keras
from src.madnet import MADNet
from src.preprocessing import StereoDatasetCreator
from src.losses_and_metrics import Bad3, EndPointError, ReconstructionLoss, SSIMLoss
from src.callbacks import TensorboardImagesCallback
from keras.src.utils import file_utils


def best_logged_value(csv_path, name):
    """Returns the lowest value of a metric in a CSVLogger file, None if there isn't any."""
    if not os.path.exists(csv_path):
        return None
    with open(csv_path) as f:
        values = [row.get(name) for row in csv.DictReader(f)]
    values = [float(value) for value in values if value not in (None, "", "NA")]
    values = [value for value in values if math.isfinite(value)]
    return min(values, default=None)


def run_train(args):
    if keras.backend.backend() != "tensorflow":
        # tf.data is used for the input pipeline regardless of backend, so
        # leave the GPU to the backend that runs the model. Must happen
        # before TF touches the GPU at all.
        tf.config.set_visible_devices([], "GPU")

    perform_val = False
    if args.val_left_dir is not None and args.val_right_dir is not None and args.val_disp_dir is not None:
        perform_val = True
    # Create output folder if it doesn't already exist
    os.makedirs(args.output_dir, exist_ok=True)
    log_dir = args.output_dir + "/logs"
    save_extension = ".keras"

    model = MADNet(
        name="mad_net",
        search_range=args.search_range,
        num_adapt_modules=args.num_adapt_modules,
        mad_mode=args.mad_mode,
        mad_loss=args.mad_loss
    )
    # Force variable creation via a dummy forward pass (preferred over model.build())
    left = keras.ops.zeros((args.batch_size, args.height, args.width, 3))
    right = keras.ops.zeros_like(left)
    _ = model({"left_input": left, "right_input": right}, training=False)
    # warp_block is only used for self-supervised loss (see MADNet._resolve_targets)
    # and M6's internal warp_image_block is only used when a previous disparity
    # exists (never true for the coarsest scale), so a plain forward pass never
    # builds either. Build them explicitly here so Trainer._symbolic_build never
    # needs to trace the whole model to finish building - that abstract/symbolic
    # trace is incompatible with the dynamic-shape arithmetic in BilinearSampler
    # on the jax backend. Shapes are arbitrary (these layers have no weights).
    dummy_img = keras.ops.zeros((1, 8, 8, 4))
    dummy_flow = keras.ops.zeros((1, 8, 8, 1))
    _ = model.warp_block([dummy_img, dummy_flow])
    _ = model.M6.warp_image_block([dummy_img, dummy_flow])
    pretrained_weights = {"synthetic", "kitti", "tf1_conversion_synthetic", "tf1_conversion_kitti"}
    
    if args.weights_path is None:
        pass
    elif not (args.weights_path in pretrained_weights or file_utils.exists(args.weights_path)):
        raise ValueError(
            "The `weights` argument should be either "
            "`None` (random initialization), "
            "`synthetic` or `kitti`, "
            "or the path to the weights file to be loaded."
        )
    elif args.weights_path in pretrained_weights:
        pretrained_models_url = "https://huggingface.co/ChristianOrr/madnet_keras/resolve/main/"
        model_name = "madnet_" + args.weights_path + ".h5"
        weight_path = pretrained_models_url + args.weights_path + ".h5"
        weights_path = keras.utils.get_file(model_name, weight_path, cache_subdir='models')
        model.load_weights(weights_path, by_name=True)        

    elif args.weights_path is not None:
        model.load_weights(args.weights_path)  

    # Linear warmup, then cosine decay to min_lr at the end of the last epoch
    learning_rate = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0 if args.warmup_steps else args.lr,
        warmup_target=args.lr if args.warmup_steps else None,
        warmup_steps=args.warmup_steps,
        decay_steps=max(1, args.num_epochs * args.epoch_steps - args.warmup_steps),
        alpha=args.min_lr / args.lr
    )
    optimizer = keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=args.weight_decay)
    # If no train groundtruth is available, then the reprojection error
    # from warping is used to calculate the loss
    if args.train_disp_dir is None:
        model.compile(
            optimizer=optimizer,
            loss=SSIMLoss(),
            metrics=[EndPointError(), Bad3()],
            run_eagerly=False
        )
    else:
        model.compile(
            optimizer=optimizer,
            loss=ReconstructionLoss(),
            metrics=[EndPointError(), Bad3()],
            run_eagerly=False
        )

    # The compiled loss/metrics also only build their state lazily on first
    # use, which would otherwise force the same whole-model symbolic trace
    # described above (Trainer._symbolic_build runs it whenever the model,
    # compiled metrics, or compiled loss are unbuilt). Build them eagerly here
    # too, then reset so this dummy pass doesn't pollute epoch 1's metrics.
    dummy_x = {"left_input": left, "right_input": right, "disp_map": keras.ops.zeros_like(left[..., :1])}
    dummy_pred = model(dummy_x, training=False)
    _ = model.compute_loss(x=dummy_x, y_pred=dummy_pred)
    _ = model.compute_metrics(x=dummy_x, y=None, y_pred=dummy_pred)
    model.reset_metrics()

    def make_dataset(split, **kwargs):
        cache_path = None if args.cache_dir is None else os.path.join(args.cache_dir, f"{split}.bin")
        return StereoDatasetCreator(
            left_dir=getattr(args, f"{split}_left_dir"),
            right_dir=getattr(args, f"{split}_right_dir"),
            disp_dir=getattr(args, f"{split}_disp_dir"),
            height=args.height,
            width=args.width,
            cache_path=cache_path,
            **kwargs
        )

    # Get datasets for training and callbacks
    train_kwargs = {
        "shuffle": args.shuffle,
        "augment": args.augment,
        "augment_geometry": args.augment_geometry,
        "right_disp_dir": args.train_right_disp_dir
    }
    train_ds = make_dataset("train", batch_size=args.batch_size, compact=args.compact_transfer, **train_kwargs)().repeat()
    train_callback_ds = make_dataset("train", batch_size=1, **train_kwargs)().repeat()
    val_ds, val_callback_ds = None, None
    if perform_val:
        # The same images every time, so that the epochs can be compared
        val_dataset = make_dataset("val", max_samples=args.val_images, compact=args.compact_transfer)
        num_val = min(args.val_images or val_dataset.num_left, val_dataset.num_left)
        val_dataset.batch_size = min(args.batch_size, num_val)
        val_ds = val_dataset()
        val_callback_ds = make_dataset("val", batch_size=1, shuffle=args.shuffle)().repeat()

    # Create callbacks
    # An interrupted run continues from its last epoch when it's started again
    # with the same output_dir. The backup is removed when the training completes.
    backup_dir = os.path.join(args.output_dir, "backup")
    resuming = os.path.exists(os.path.join(backup_dir, "training_metadata.json"))
    print(f"Resuming from {backup_dir}" if resuming else "Starting a new training run")
    csv_path = os.path.join(args.output_dir, "history.csv")
    all_callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=args.output_dir + "/epoch-{epoch:04d}" + save_extension,
            save_freq=args.save_freq,
            save_weights_only=False,
            verbose=0
        )
    ]
    if perform_val:
        all_callbacks.append(keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(args.output_dir, "best" + save_extension),
            monitor="val_EPE",
            mode="min",
            save_best_only=True,
            initial_value_threshold=best_logged_value(csv_path, "val_EPE") if resuming else None
        ))
    all_callbacks.append(keras.callbacks.CSVLogger(csv_path, append=resuming))
    if args.log_tensorboard:
        all_callbacks.append(keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_steps_per_second=True,
            update_freq=100
        ))
        all_callbacks.append(TensorboardImagesCallback(
            training_data=train_callback_ds,
            validation_data=val_callback_ds,
            val_epochs=args.epoch_evals
        ))
    # Last, so that an epoch only counts as completed after everything else is saved
    all_callbacks.append(keras.callbacks.BackupAndRestore(backup_dir, double_checkpoint=True))
    # Fit the model
    history = model.fit(
        x=train_ds,
        epochs=args.num_epochs,
        # A progress bar in a terminal, one line per epoch in a log file
        verbose=1 if sys.stdout.isatty() else 2,
        steps_per_epoch=args.epoch_steps,
        validation_data=val_ds,
        validation_freq=args.epoch_evals,
        callbacks=all_callbacks
    )
    return history
