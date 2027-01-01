import itertools
import random

import keras
import numpy as np
from src.losses_and_metrics import SSIMLoss
from src.model_layers import WarpImageBlock, ModuleM, RefinementBlock

@keras.saving.register_keras_serializable(package="MADNet")
class MADNet(keras.Model):
    f"""
    Instantiates the MADNet architecture

    Reference:
        - [MADNet: Real-time self-adaptive deep stereo](
          https://arxiv.org/abs/1810.05424) (CVPR 2019)

    Args:
        input_shape: Optional shape tuple, to be specified if you would
            like to use a model with an input image resolution that is not
            (480, 640, 3).
            It should have exactly 3 inputs channels (480, 640, 3).
            You can also omit this option if you would like
            to infer input_shape from an input_tensor.
            If you choose to include both input_tensor and input_shape then
            input_shape will be used if they match, if the shapes
            do not match then we will throw an error.
        weights: String, one of `None` (random initialization),
            or one of the pretrained weights,
            or the path to the weights file to be loaded.
        input_tensor: Optional Keras tensor (i.e. output of `layers.Input()`)
            to use as image input for the model.
        num_adapt_modules: Integer from 1-6, number of modules updated by each
            training step in .fit, and by .predict(adapt=True) (the forward pass always uses all of them).
            Full backprop is num_adapt_modules=6 (default),
            MAD is num_adapt_modules=1-5.
            Works with groundtruth, or without it (self-supervised).
        mad_mode: String, one of "random" or "sequential"
            This is only needed for MAD adaptation with num_adapt_modules in 1-5.
            "random", selects the modules to adapt randomly.
            "sequential", selects the modules to adapt sequentially.
        mad_loss: String, one of "final", "multiscale" or "module"
            "final", every module learns from the loss of the final disparity.
            "multiscale", every module learns from a weighted sum of the losses
            of all the disparities. Best for training from scratch.
            "module", every module learns from the loss of its own disparity
            and no gradients flow between modules (as in the MADNet paper).
        search_range: maximum search displacement for the cost volume

    Returns:
        A `keras.Model` instance.
    """
    NUM_MODULES = 6
    # Every coarser scale counts this much less in the "multiscale" loss
    MULTISCALE_DECAY = 0.7

    def __init__(
        self,
        search_range=2,
        num_adapt_modules=6,
        mad_mode="random",
        mad_loss="final",
        **kwargs
    ):
        super(MADNet, self).__init__(**kwargs)
        if num_adapt_modules not in range(1, self.NUM_MODULES + 1):
            raise ValueError(
                f"num_adapt_modules must be an integer from 1-{self.NUM_MODULES}. Got: {num_adapt_modules!r}"
            )
        if mad_mode not in ("random", "sequential"):
            raise ValueError(f"mad_mode must be 'random' or 'sequential'. Got: {mad_mode!r}")
        if mad_loss not in ("final", "multiscale", "module"):
            raise ValueError(f"mad_loss must be 'final', 'multiscale' or 'module'. Got: {mad_loss!r}")
        self.search_range = search_range
        self.num_adapt_modules = num_adapt_modules
        self.mad_mode = mad_mode
        self.mad_loss = mad_loss
        self._next_module = 0

    def get_config(self):
        config = super().get_config()
        config.update({
            "search_range": self.search_range,
            "num_adapt_modules": self.num_adapt_modules,
            "mad_mode": self.mad_mode,
            "mad_loss": self.mad_loss,
        })
        return config

    def build(self, input_shape):
        left_shape = input_shape["left_input"]
        right_shape = input_shape["right_input"]
        assert left_shape == right_shape, "Left and right image shapes must be the same."
        image_shape = left_shape
        batch_size, height, width, channels = image_shape

        # Train step layers
        self.warp_block = WarpImageBlock()

        # Normalization layers
        self.norm1 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm1")
        self.norm2 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm2")
        self.norm3 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm3")
        self.norm4 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm4")
        self.norm5 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm5")
        self.norm6 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm6")
        self.norm7 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm7")
        self.norm8 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm8")
        self.norm9 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm9")
        self.norm10 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm10")
        self.norm11 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm11")
        self.norm12 = keras.layers.LayerNormalization(epsilon=1e-6, name="feature_norm12")   

        # Initializing the layers
        self.layer_kwargs = {
            "kernel_size": (3, 3),
            "padding": "same",
            "activation": keras.layers.Activation(keras.activations.leaky_relu, dtype="float32", name="leaky_relu"),
            "use_bias": True,
            "kernel_initializer": "he_normal"
        }
        # Image feature pyramid (feature extractor)
        # F1
        self.conv1 = keras.layers.Conv2D(
            filters=16,
            strides=2,
            name="conv1",
            # input_shape=(batch_size, height, width, ),
            **self.layer_kwargs)
        self.conv2 = keras.layers.Conv2D(filters=16, strides=1, name="conv2", **self.layer_kwargs)
        # F2
        self.conv3 = keras.layers.Conv2D(filters=32, strides=2, name="conv3", **self.layer_kwargs)
        self.conv4 = keras.layers.Conv2D(filters=32, strides=1, name="conv4", **self.layer_kwargs)
        # F3
        self.conv5 = keras.layers.Conv2D(filters=64, strides=2, name="conv5", **self.layer_kwargs)
        self.conv6 = keras.layers.Conv2D(filters=64, strides=1, name="conv6", **self.layer_kwargs)
        # F4
        self.conv7 = keras.layers.Conv2D(filters=96, strides=2, name="conv7", **self.layer_kwargs)
        self.conv8 = keras.layers.Conv2D(filters=96, strides=1, name="conv8", **self.layer_kwargs)
        # F5
        self.conv9 = keras.layers.Conv2D(filters=128, strides=2, name="conv9", **self.layer_kwargs)
        self.conv10 = keras.layers.Conv2D(filters=128, strides=1, name="conv10", **self.layer_kwargs)
        # F6
        self.conv11 = keras.layers.Conv2D(filters=192, strides=2, name="conv11", **self.layer_kwargs)
        self.conv12 = keras.layers.Conv2D(filters=192, strides=1, name="conv12", **self.layer_kwargs)

        #############################SCALE 6#################################
        self.M6 = ModuleM(layer="6", search_range=self.search_range)
        ############################SCALE 5###################################
        self.M5 = ModuleM(layer="5", search_range=self.search_range)
        ############################SCALE 4###################################
        self.M4 = ModuleM(layer="4", search_range=self.search_range)
        ############################SCALE 3###################################
        self.M3 = ModuleM(layer="3", search_range=self.search_range)
        ############################SCALE 2###################################
        self.M2 = ModuleM(layer="2", search_range=self.search_range)
        ############################REFINEMENT################################
        self.refinement = RefinementBlock(out_height=height, out_width=width)

    def build_from_config(self, config):
        """
        Used by keras.saving.load_model. The layers only create their variables
        when they are called, so call the model before the weights are loaded.
        Without variables the saved weights would silently be skipped.
        """
        super().build_from_config(config)
        shape = config["input_shape"]["left_input"]
        image = keras.ops.zeros((1, *shape[1:]))
        self({"left_input": image, "right_input": image})

    @staticmethod
    def _to_float32(x):
        """Converts batches from StereoDatasetCreator(compact=True), others stay the same"""
        out = {}
        for key, value in x.items():
            # Keras converts uint16 to int32 on the torch backend
            is_uint16 = keras.backend.standardize_dtype(value.dtype) in ("uint16", "int32")
            value = keras.ops.cast(value, "float32")
            out[key] = value * (2.0 / 65535.0) - 0.5 if is_uint16 else value
        return out

    def _is_self_supervised(self, x):
        # SSIMLoss compares images, so with it groundtruth is only used for the metrics
        return "disp_map" not in x or isinstance(self.loss, SSIMLoss)

    def _resolve_targets(self, x, y_pred):
        """
        Training features:
            1. Training without groundtruth disparity. (self-supervised training)
            2. Loss is reduced for batch sizes larger than 1.
        """
        x = self._to_float32(x)
        if self._is_self_supervised(x):
            # Self-supervised: use image reprojection (left image vs warped right)
            return x["left_input"], self.warp_block([x["right_input"], y_pred])
        # Supervised training: y_true is the ground-truth disparity map
        return x["disp_map"], y_pred

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        y_true, y_pred_for_loss = self._resolve_targets(x, y_pred)
        loss = super().compute_loss(
            x=x, y=y_true, y_pred=y_pred_for_loss, sample_weight=sample_weight, training=training
        )
        if self._is_self_supervised(x):
            # SSIMLoss is already a mean over the batch
            return loss
        # Perform reduction on the loss for backprop
        batch_size = keras.ops.shape(x["left_input"])[0]
        return loss / keras.ops.cast(batch_size, dtype="float32")

    def compute_metrics(self, x, y, y_pred, sample_weight=None):
        if "disp_map" not in x:
            # EPE and Bad3 are disparity errors, so they are undefined without
            # groundtruth. Only report the (self-supervised) loss.
            return {m.name: m.result() for m in self.metrics if m.name == "loss"}
        return super().compute_metrics(x, self._to_float32(x)["disp_map"], y_pred, sample_weight)

    ###########################MODULAR ADAPTATION (MAD)########################
    def _module_variables(self):
        """
        Splits the trainable variables into the 6 MAD modules. Each module pairs
        a level of the feature pyramid with the estimator that consumes it.
        """
        modules = [
            [self.norm1, self.conv1, self.norm2, self.conv2, self.refinement],
            [self.norm3, self.conv3, self.norm4, self.conv4, self.M2],
            [self.norm5, self.conv5, self.norm6, self.conv6, self.M3],
            [self.norm7, self.conv7, self.norm8, self.conv8, self.M4],
            [self.norm9, self.conv9, self.norm10, self.conv10, self.M5],
            [self.norm11, self.conv11, self.norm12, self.conv12, self.M6],
        ]
        return [[v for layer in layers for v in layer.trainable_variables] for layers in modules]

    def _select_modules(self):
        """Picks which modules the next training step updates."""
        if self.mad_mode == "random":
            # Python's global RNG, so keras.utils.set_random_seed applies
            return tuple(sorted(random.sample(range(self.NUM_MODULES), self.num_adapt_modules)))
        selected = [(self._next_module + i) % self.NUM_MODULES for i in range(self.num_adapt_modules)]
        self._next_module = (selected[-1] + 1) % self.NUM_MODULES
        return tuple(sorted(selected))

    def _objectives(self, module_ids):
        """
        Returns (output index, variables) pairs, each output's loss is only
        backpropagated into the variables it is paired with.
        Outputs are indexed as returned by _forward.
        """
        modules = self._module_variables()
        if self.mad_loss == "module":
            return [(i, modules[i]) for i in module_ids]
        return [(0, [v for i in module_ids for v in modules[i]])]

    def _full_resolution(self, outputs, index):
        """Converts one of the _forward outputs to a full resolution disparity."""
        disparity = outputs[index]
        if index == 0:
            return disparity
        height, width = outputs[0].shape[1:3]
        # A module's disparity is in pixels of the scale that warps with it,
        # which is the next module's. The refinement adds its output directly
        # to D2, so D2 is already in full resolution pixels.
        scale = 1.0 if index == 1 else width / outputs[index - 1].shape[2]
        return scale * keras.ops.image.resize(disparity, (height, width), interpolation="bilinear")

    def _mad_losses(self, data, objectives):
        """Returns the loss of each objective, the final loss and final disparity."""
        outputs = self._forward(data, isolate_modules=self.mad_loss == "module")
        if self.mad_loss == "multiscale":
            losses = [
                self.compute_loss(x=data, y_pred=self._full_resolution(outputs, index))
                for index in range(len(outputs))
            ]
            total = sum(self.MULTISCALE_DECAY ** index * loss for index, loss in enumerate(losses))
            return [self.optimizer.scale_loss(total)], (losses[0], outputs[0])
        losses = [
            self.compute_loss(x=data, y_pred=self._full_resolution(outputs, index))
            for index, _ in objectives
        ]
        final_loss = losses[0] if objectives[0][0] == 0 else self.compute_loss(x=data, y_pred=outputs[0])
        return [self.optimizer.scale_loss(loss) for loss in losses], (final_loss, outputs[0])

    def compile(self, *args, **kwargs):
        super().compile(*args, **kwargs)
        # The steps are compiled for a specific optimizer and loss
        self._mad_steps = {}

    def _get_mad_step(self):
        """
        Selects the modules to update and returns the step that updates them.
        The modules are picked in Python and one step is compiled per distinct
        selection. The selection is therefore static inside the step, so the
        unused gradients are never computed.
        """
        module_ids = self._select_modules()
        if module_ids not in self._mad_steps:
            make_step = {
                "jax": self._make_jax_mad_step,
                "tensorflow": self._make_tensorflow_mad_step,
                "torch": self._make_torch_mad_step,
            }.get(keras.backend.backend())
            if make_step is None:
                raise NotImplementedError(
                    f"MAD isn't implemented for the {keras.backend.backend()} backend."
                )
            if not self.optimizer.built:
                self.optimizer.build(self.trainable_variables)
            self._mad_steps[module_ids] = make_step(self._objectives(module_ids))
        return self._mad_steps[module_ids]

    def make_train_function(self, force=False):
        if self.num_adapt_modules == self.NUM_MODULES and self.mad_loss == "final":
            # Plain backprop
            return super().make_train_function(force)
        if self.train_function is not None and not force:
            return
        if self.steps_per_execution != 1:
            raise ValueError("MAD training requires steps_per_execution=1.")

        if keras.backend.backend() == "jax":
            def train_function(state, iterator):
                data = next(iterator)
                logs, _, state = self._get_mad_step()(state, data)
                return logs, state
        elif keras.backend.backend() == "tensorflow":
            def train_function(iterator):
                logs, _ = self._get_mad_step()(next(iterator))
                return logs
        else:
            def train_function(data):
                logs, _ = self._get_mad_step()(data[0])
                return logs

        self.train_function = train_function

    def _make_jax_mad_step(self, objectives):
        import jax

        selected = [v for _, variables in objectives for v in variables]

        def step(state, data):
            state_variables = self._mad_state_variables()
            mapping = [
                pair for variables, values in zip(state_variables, state) for pair in zip(variables, values)
            ]
            current = {id(v): value for v, value in mapping}

            def loss_fn(selected_values):
                overrides = list(zip(selected, selected_values))
                with keras.StatelessScope(state_mapping=mapping + overrides):
                    return self._mad_losses(data, objectives)

            losses, vjp, (loss, y_pred) = jax.vjp(loss_fn, [current[id(v)] for v in selected], has_aux=True)
            grads = []
            for i, (_, variables) in enumerate(objectives):
                seed = [jax.numpy.full_like(l, float(i == k)) for k, l in enumerate(losses)]
                # Keep only the gradients of this objective's own variables
                start = len(grads)
                grads += vjp(seed)[0][start:start + len(variables)]

            with keras.StatelessScope(state_mapping=mapping) as scope:
                # Only the selected variables (and their optimizer slots) change
                self.optimizer.apply(grads, selected)
                self._loss_tracker.update_state(loss, sample_weight=y_pred.shape[0])
                logs = self.compute_metrics(data, None, y_pred)
            state = tuple([scope.get_current_value(v) for v in variables] for variables in state_variables)
            return logs, y_pred, state

        if self.run_eagerly or not self.jit_compile:
            return step
        return jax.jit(step, donate_argnums=0)

    def _mad_state_variables(self):
        # Same order as the state that the Keras jax trainer passes around
        return (
            self.trainable_variables,
            self.non_trainable_variables,
            self.optimizer.variables,
            self.metrics_variables,
        )

    def _make_tensorflow_mad_step(self, objectives):
        import tensorflow as tf

        selected = [v for _, variables in objectives for v in variables]

        def step(data):
            with tf.GradientTape(persistent=len(objectives) > 1, watch_accessed_variables=False) as tape:
                tape.watch([v.value for v in selected])
                losses, (loss, y_pred) = self._mad_losses(data, objectives)
            grads = []
            for loss_i, (_, variables) in zip(losses, objectives):
                grads += tape.gradient(loss_i, [v.value for v in variables])
            self.optimizer.apply(grads, selected)
            self._loss_tracker.update_state(loss, sample_weight=tf.shape(y_pred)[0])
            return self.compute_metrics(data, None, y_pred), y_pred

        if self.run_eagerly:
            return step
        return tf.function(step, jit_compile=self.jit_compile)

    def _make_torch_mad_step(self, objectives):
        import torch

        selected = [v for _, variables in objectives for v in variables]

        def step(data):
            with torch.enable_grad():
                losses, (loss, y_pred) = self._mad_losses(data, objectives)
                grads = []
                for i, (loss_i, (_, variables)) in enumerate(zip(losses, objectives)):
                    grads += torch.autograd.grad(
                        loss_i, [v.value for v in variables], retain_graph=i < len(losses) - 1
                    )
            with torch.no_grad():
                self.optimizer.apply(grads, selected)
                y_pred = y_pred.detach()
                self._loss_tracker.update_state(loss.detach(), sample_weight=y_pred.shape[0])
                return self.compute_metrics(data, None, y_pred), y_pred

        return step

    ###########################ONLINE ADAPTATION###############################
    def adapt_step(self, data):
        """
        Predicts one batch and adapts the model to it (self-supervised).
        This is the entry point for live streams, .predict(adapt=True) calls it
        for every batch. The model must be compiled with SSIMLoss.

        Args:
            data: dict with "left_input" and "right_input" image batches.
        Returns:
            Disparity predicted before the update.
        """
        if self.optimizer is None:
            raise ValueError("Compile the model with an optimizer and SSIMLoss before adapting.")
        data = {
            key: keras.ops.convert_to_tensor(data[key], dtype="float32")
            for key in ("left_input", "right_input")
        }
        if not self.built:
            self(data)
        step = self._get_mad_step()
        if keras.backend.backend() != "jax":
            return step(data)[1]
        state_variables = self._mad_state_variables()
        state = tuple([v.value for v in variables] for variables in state_variables)
        _, y_pred, state = step(state, data)
        for variables, new_values in zip(state_variables, state):
            for v, value in zip(variables, new_values):
                v.assign(value)
        return y_pred

    def predict(self, x, batch_size=None, verbose="auto", steps=None, callbacks=None, adapt=False):
        """
        Same as keras.Model.predict, with optional online adaptation.

        Args:
            adapt: If True, the model is adapted (self-supervised) to every batch
                while predicting, using num_adapt_modules, mad_mode and mad_loss.
                `x` must then yield dicts of image batches, for example the
                dataset from StereoDatasetCreator.
        """
        if not adapt:
            return super().predict(
                x, batch_size=batch_size, verbose=verbose, steps=steps, callbacks=callbacks
            )
        if batch_size is not None or callbacks is not None:
            raise ValueError("batch_size and callbacks aren't supported when adapt=True.")
        progress = keras.utils.Progbar(steps, verbose=1 if verbose == "auto" else verbose)
        disparities = []
        self.reset_metrics()
        for i, data in enumerate(itertools.islice(x, steps)):
            disparities.append(keras.ops.convert_to_numpy(self.adapt_step(data)))
            progress.update(i + 1)
        return np.concatenate(disparities)

    def call(self, inputs, training=None):
        return self._forward(inputs)[0]

    def _forward(self, inputs, isolate_modules=False):
        """
        Returns the disparities [final, D2, D3, D4, D5, D6], the position of a
        disparity matches the MAD module that predicts it.
        If isolate_modules, no gradients flow between modules through the disparities.
        """
        maybe_stop = keras.ops.stop_gradient if isolate_modules else lambda x: x

        # left and right image inputs are set to the same resolution
        inputs = self._to_float32(inputs)
        left_input = inputs["left_input"]
        right_input = inputs["right_input"]

        #######################PYRAMID FEATURES###############################
        # Left image feature pyramid (feature extractor)
        # F1
        left_input = self.norm1(left_input)
        left_pyramid = self.conv1(left_input)
        left_pyramid = self.norm2(left_pyramid)
        left_F1 = self.conv2(left_pyramid)
        # F2
        left_F1 = self.norm3(left_F1)
        left_pyramid = self.conv3(left_F1)
        left_pyramid = self.norm4(left_pyramid)
        left_F2 = self.conv4(left_pyramid)
        # F3
        left_F2 = self.norm5(left_F2)
        left_pyramid = self.conv5(left_F2)
        left_pyramid = self.norm6(left_pyramid)
        left_F3 = self.conv6(left_pyramid)
        # F4
        left_F3 = self.norm7(left_F3)
        left_pyramid = self.conv7(left_F3)
        left_pyramid = self.norm8(left_pyramid)
        left_F4 = self.conv8(left_pyramid)
        # F5
        left_F4 = self.norm9(left_F4)
        left_pyramid = self.conv9(left_F4)
        left_pyramid = self.norm10(left_pyramid)
        left_F5 = self.conv10(left_pyramid)
        # F6
        left_F5 = self.norm11(left_F5)
        left_pyramid = self.conv11(left_F5)
        left_pyramid = self.norm12(left_pyramid)
        left_F6 = self.conv12(left_pyramid)

        # Right image feature pyramid (feature extractor)
        # F1
        right_input = self.norm1(right_input)
        right_pyramid = self.conv1(right_input)
        right_pyramid = self.norm2(right_pyramid)
        right_F1 = self.conv2(right_pyramid)
        # F2
        right_F1 = self.norm3(right_F1)
        right_pyramid = self.conv3(right_F1)
        right_pyramid = self.norm4(right_pyramid)
        right_F2 = self.conv4(right_pyramid)
        # F3
        right_F2 = self.norm5(right_F2)
        right_pyramid = self.conv5(right_F2)
        right_pyramid = self.norm6(right_pyramid)
        right_F3 = self.conv6(right_pyramid)
        # F4
        right_F3 = self.norm7(right_F3)
        right_pyramid = self.conv7(right_F3)
        right_pyramid = self.norm8(right_pyramid)
        right_F4 = self.conv8(right_pyramid)
        # F5
        right_F4 = self.norm9(right_F4)
        right_pyramid = self.conv9(right_F4)
        right_pyramid = self.norm10(right_pyramid)
        right_F5 = self.conv10(right_pyramid)
        # F6
        right_F5 = self.norm11(right_F5)
        right_pyramid = self.conv11(right_F5)
        right_pyramid = self.norm12(right_pyramid)
        right_F6 = self.conv12(right_pyramid)

        #############################SCALE 6#################################
        D6 = self.M6({"left": left_F6, "right": right_F6})
        ############################SCALE 5###################################
        D5 = self.M5({"left": left_F5, "right": right_F5, "prev_disp": maybe_stop(D6)})
        ############################SCALE 4###################################
        D4 = self.M4({"left": left_F4, "right": right_F4, "prev_disp": maybe_stop(D5)})
        ############################SCALE 3###################################
        D3 = self.M3({"left": left_F3, "right": right_F3, "prev_disp": maybe_stop(D4)})
        ############################SCALE 2###################################
        D2 = self.M2({"left": left_F2, "right": right_F2, "prev_disp": maybe_stop(D3)})
        ############################REFINEMENT################################
        final_disparity = self.refinement([left_F2, maybe_stop(D2)])

        return [final_disparity, D2, D3, D4, D5, D6]
