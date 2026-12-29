import wandb
import keras
import tensorflow as tf
from src.model_layers import colorize_img

class WandBImagesCallback(keras.callbacks.Callback):
    """
    Logs image input data and disparity predictions
    to Weights and Biases dashboard. Can use the training data,
    validation data or both.

    Args:
        training_data: tf.data.Dataset object used for the .fit
            training.
        validation_data: tf.data.Dataset object used for .fit
            validation.
        val_epochs: Epoch frequency to log images to W and B dashboard.
    """
    def __init__(
            self,
            training_data=None,
            validation_data=None,
            val_epochs=1
    ):
        self.val_epochs = val_epochs
        self.training_data = None
        self.validation_data = None
        if training_data is not None:
            self.training_data = iter(training_data)
        if validation_data is not None:
            self.validation_data = iter(validation_data)

    def on_epoch_end(self, epoch, logs={}):
        if epoch % self.val_epochs == 0:
            if self.training_data is not None:
                data = next(self.training_data)
                input = data
                disp_map = input.get("disp_map", None)
                shape = keras.ops.shape(disp_map)
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for training_data dataset. "
                                     "Please make sure batch size is 1")
                y_pred = self.model(input)
                if disp_map is not None:
                    # Compute loss to allow any stateful loss metrics to update
                    _ = self.model.compute_loss(x=input, y_pred=y_pred)

                    # Collect metric results by updating metrics manually and reading results
                    train_logs = {}
                    for metric in self.model.metrics:
                        metric.update_state(disp_map, y_pred)
                        # Use convert_to_numpy to support any backend (tensorflow/jax/torch)
                        train_logs[metric.name] = keras.ops.convert_to_numpy(metric.result())
                    wandb.log({"Train": train_logs}, commit=True)
                train_images_dict = {
                    # Convert tensors to numpy arrays to work across backends
                    "Predicted Disparity": wandb.Image(keras.ops.convert_to_numpy(colorize_img(y_pred, cmap='jet')[0])),
                    "Left Image": wandb.Image(keras.ops.convert_to_numpy(input["left_input"])),
                    "Right Image": wandb.Image(keras.ops.convert_to_numpy(input["right_input"]))
                }
                if disp_map is not None:
                    train_images_dict.update(
                        {"GroundTruth Disparity": wandb.Image(keras.ops.convert_to_numpy(colorize_img(disp_map, cmap="jet")[0]))}
                    )
                wandb.log({"Train": train_images_dict}, commit=True)

            if self.validation_data is not None:
                data = next(self.validation_data)
                val_x = data
                val_y = val_x.get("disp_map", None)
                shape = keras.ops.shape(val_x["left_input"])
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for validation_data dataset. "
                                     "Please make sure batch size is 1")
                val_y_pred = self.model(val_x)
                if val_y is not None:
                    # Compute loss to allow any stateful loss metrics to update
                    _ = self.model.compute_loss(x=val_x, y_pred=val_y_pred)

                    val_logs = {}
                    for metric in self.model.metrics:
                        metric.update_state(val_y, val_y_pred)
                        val_logs[metric.name] = keras.ops.convert_to_numpy(metric.result())
                    wandb.log({"Val": val_logs}, commit=True)

                val_images_dict = {
                    "Predicted Disparity": wandb.Image(keras.ops.convert_to_numpy(colorize_img(val_y_pred, cmap='jet')[0])),
                    "Left Image": wandb.Image(keras.ops.convert_to_numpy(val_x["left_input"])),
                    "Right Image": wandb.Image(keras.ops.convert_to_numpy(val_x["right_input"]))
                }
                if val_y is not None:
                    val_images_dict.update(
                        {"GroundTruth Disparity": wandb.Image(keras.ops.convert_to_numpy(colorize_img(val_y, cmap="jet")[0]))}
                    )
                wandb.log({"Val": val_images_dict}, commit=True)


class TensorboardImagesCallback(keras.callbacks.Callback):
    """
    Logs image input data and disparity predictions
    to Tensorboard dashboard. Can use the training data,
    validation data or both.

    Args:
        training_data: tf.data.Dataset object used for the .fit
            training.
        validation_data: tf.data.Dataset object used for .fit
            validation.
        val_epochs: Epoch frequency to log images to Tensorboard.
    """
    def __init__(
            self,
            training_data=None,
            validation_data=None,
            val_epochs=1
    ):
        self.val_epochs = val_epochs
        self.training_data = None
        self.validation_data = None
        if training_data is not None:
            self.training_data = iter(training_data)
        if validation_data is not None:
            self.validation_data = iter(validation_data)

    def on_epoch_end(self, epoch, logs={}):
        if epoch % self.val_epochs == 0:
            if self.training_data is not None:
                data = next(self.training_data)
                input = data
                disp_map = input.get("disp_map", None)
                shape = keras.ops.shape(input["left_input"])
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for training_data dataset. "
                                     "Please make sure batch size is 1")
                y_pred = self.model(input)
                if disp_map is not None:
                    # Compute loss to allow any stateful loss metrics to update
                    _ = self.model.compute_loss(x=input, y_pred=y_pred)

                    train_logs = {}
                    for metric in self.model.metrics:
                        metric.update_state(disp_map, y_pred)
                        train_logs["train_" + metric.name] = metric.result()
                    for key, value in train_logs.items():
                        # If the logged value is a dict (some metrics return dicts), flatten it
                        if isinstance(value, dict):
                            for subk, subv in value.items():
                                tf.summary.scalar(name=f"{key}/{subk}", data=keras.ops.convert_to_numpy(subv), step=epoch)
                        else:
                            tf.summary.scalar(name=key, data=keras.ops.convert_to_numpy(value), step=epoch)

                tf.summary.image('train_01_predicted_disparity', keras.ops.convert_to_numpy(colorize_img(y_pred, cmap='jet')),
                                 step=epoch, max_outputs=1)
                if disp_map is not None:
                    tf.summary.image('train_02_groundtruth_disparity', keras.ops.convert_to_numpy(colorize_img(disp_map, cmap='jet')),
                                     step=epoch, max_outputs=1)
                tf.summary.image('train_03_left_image', keras.ops.convert_to_numpy(input["left_input"]), step=epoch, max_outputs=1)
                tf.summary.image('train_04_right_image', keras.ops.convert_to_numpy(input["right_input"]), step=epoch, max_outputs=1)

            if self.validation_data is not None:
                validation_data = next(self.validation_data)
                val_input = validation_data
                val_disp_map = val_input.get("disp_map", None)
                shape = keras.ops.shape(val_input["left_input"])
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for validation_data dataset. "
                                     "Please make sure batch size is 1")
                val_y_pred = self.model(val_input)
                if val_disp_map is not None:
                    # Compute loss to allow any stateful loss metrics to update
                    _ = self.model.compute_loss(x=val_input, y_pred=val_y_pred)

                    val_logs = {}
                    for metric in self.model.metrics:
                        metric.update_state(val_disp_map, val_y_pred)
                        val_logs["val_" + metric.name] = metric.result()
                    for key, value in val_logs.items():
                        # Flatten dict-valued metrics
                        if isinstance(value, dict):
                            for subk, subv in value.items():
                                tf.summary.scalar(name=f"{key}/{subk}", data=keras.ops.convert_to_numpy(subv), step=epoch)
                        else:
                            tf.summary.scalar(name=key, data=keras.ops.convert_to_numpy(value), step=epoch)

                tf.summary.image('val_01_predicted_disparity', keras.ops.convert_to_numpy(colorize_img(val_y_pred, cmap='jet')),
                                 step=epoch, max_outputs=1)
                if val_disp_map is not None:
                    tf.summary.image('val_02_groundtruth_disparity', keras.ops.convert_to_numpy(colorize_img(val_disp_map, cmap='jet')),
                                     step=epoch, max_outputs=1)
                tf.summary.image('val_03_left_image', keras.ops.convert_to_numpy(val_input["left_input"]), step=epoch, max_outputs=1)
                tf.summary.image('val_04_right_image', keras.ops.convert_to_numpy(val_input["right_input"]), step=epoch, max_outputs=1)


class TensorboardTestImagesCallback(keras.callbacks.Callback):
    """
    Logs image input data and disparity predictions
    to Tensorboard dashboard.

    Args:
        testing_data: tf.data.Dataset object used for the .fit
            testing.
        test_steps: Step frequency to log images to Tensorboard.
    """
    def __init__(
            self,
            testing_data=None,
            test_steps=1,
            pred_dir=None
    ):
        self.test_steps = test_steps
        self.testing_data = iter(testing_data)
        self.pred_dir = pred_dir

    def on_test_batch_end(self, batch, logs={}):
        if batch % self.test_steps == 0:
            data = next(self.testing_data)
            input = data
            disp_map = input.get("disp_map", None)
            shape = keras.ops.shape(input["left_input"])
            if shape[0] > 1:
                raise ValueError(f"Received batch_size {shape[0]} for testing_data dataset. "
                                 "Please make sure batch size is 1")
            y_pred = self.model(input)
            # Compute loss to allow any stateful loss metrics to update
            _ = self.model.compute_loss(x=input, y_pred=y_pred)

            metric_results = self.model.compute_metrics(x=input, y=None, y_pred=y_pred)
            test_logs = {"test_" + key: value for key, value in metric_results.items()}
            for key, value in test_logs.items():
                # Flatten dict-valued metrics
                if isinstance(value, dict):
                    for subk, subv in value.items():
                        tf.summary.scalar(name=f"{key}/{subk}", data=keras.ops.convert_to_numpy(subv), step=batch)
                else:
                    tf.summary.scalar(name=key, data=keras.ops.convert_to_numpy(value), step=batch)
            pred_colorized = colorize_img(y_pred, cmap='jet')
            tf.summary.image('test_01_predicted_disparity', keras.ops.convert_to_numpy(pred_colorized),
                             step=batch, max_outputs=20)
            tf.summary.image('test_02_groundtruth_disparity', keras.ops.convert_to_numpy(colorize_img(disp_map, cmap='jet')),
                             step=batch, max_outputs=20)
            tf.summary.image('test_03_left_image', keras.ops.convert_to_numpy(input["left_input"]), step=batch, max_outputs=20)
            tf.summary.image('test_04_right_image', keras.ops.convert_to_numpy(input["right_input"]), step=batch, max_outputs=20)
            if self.pred_dir is not None:
                image_path = self.pred_dir + f"/step{batch}.png"
                keras.utils.save_img(image_path, keras.ops.convert_to_numpy(pred_colorized[0]))
