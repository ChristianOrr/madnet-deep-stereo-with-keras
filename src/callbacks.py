import wandb
import keras
import tensorflow as tf
from src.losses_and_metrics import Bad3, EndPointError
from src.model_layers import colorize_img


def evaluate_batch(model, data, y_pred):
    """
    Returns the loss, plus EPE and Bad3 if groundtruth is available, for one batch.
    Uses its own metric objects, so the metrics of the running epoch aren't affected.
    """
    logs = {"loss": model.compute_loss(x=data, y_pred=y_pred, training=False)}
    if "disp_map" in data:
        for metric in (EndPointError(), Bad3()):
            metric.update_state(data["disp_map"], y_pred)
            logs[metric.name] = metric.result()
    return {name: float(keras.ops.convert_to_numpy(value)) for name, value in logs.items()}


def next_batch(iterator):
    """Gets a tf.data batch as arrays that every backend accepts."""
    return {key: keras.ops.convert_to_tensor(value.numpy()) for key, value in next(iterator).items()}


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
                data = next_batch(self.training_data)
                input = data
                disp_map = input.get("disp_map", None)
                shape = keras.ops.shape(input["left_input"])
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for training_data dataset. "
                                     "Please make sure batch size is 1")
                y_pred = self.model(input)
                wandb.log({"Train": evaluate_batch(self.model, input, y_pred)}, commit=True)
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
                data = next_batch(self.validation_data)
                val_x = data
                val_y = val_x.get("disp_map", None)
                shape = keras.ops.shape(val_x["left_input"])
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for validation_data dataset. "
                                     "Please make sure batch size is 1")
                val_y_pred = self.model(val_x)
                wandb.log({"Val": evaluate_batch(self.model, val_x, val_y_pred)}, commit=True)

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
                data = next_batch(self.training_data)
                input = data
                disp_map = input.get("disp_map", None)
                shape = keras.ops.shape(input["left_input"])
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for training_data dataset. "
                                     "Please make sure batch size is 1")
                y_pred = self.model(input)
                for name, value in evaluate_batch(self.model, input, y_pred).items():
                    tf.summary.scalar(name="train_" + name, data=value, step=epoch)

                tf.summary.image('train_01_predicted_disparity', keras.ops.convert_to_numpy(colorize_img(y_pred, cmap='jet')),
                                 step=epoch, max_outputs=1)
                if disp_map is not None:
                    tf.summary.image('train_02_groundtruth_disparity', keras.ops.convert_to_numpy(colorize_img(disp_map, cmap='jet')),
                                     step=epoch, max_outputs=1)
                tf.summary.image('train_03_left_image', keras.ops.convert_to_numpy(input["left_input"]), step=epoch, max_outputs=1)
                tf.summary.image('train_04_right_image', keras.ops.convert_to_numpy(input["right_input"]), step=epoch, max_outputs=1)

            if self.validation_data is not None:
                validation_data = next_batch(self.validation_data)
                val_input = validation_data
                val_disp_map = val_input.get("disp_map", None)
                shape = keras.ops.shape(val_input["left_input"])
                if shape[0] > 1:
                    raise ValueError(f"Received batch_size {shape[0]} for validation_data dataset. "
                                     "Please make sure batch size is 1")
                val_y_pred = self.model(val_input)
                for name, value in evaluate_batch(self.model, val_input, val_y_pred).items():
                    tf.summary.scalar(name="val_" + name, data=value, step=epoch)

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
            data = next_batch(self.testing_data)
            input = data
            disp_map = input.get("disp_map", None)
            shape = keras.ops.shape(input["left_input"])
            if shape[0] > 1:
                raise ValueError(f"Received batch_size {shape[0]} for testing_data dataset. "
                                 "Please make sure batch size is 1")
            y_pred = self.model(input)
            for name, value in evaluate_batch(self.model, input, y_pred).items():
                tf.summary.scalar(name="test_" + name, data=value, step=batch)
            pred_colorized = colorize_img(y_pred, cmap='jet')
            tf.summary.image('test_01_predicted_disparity', keras.ops.convert_to_numpy(pred_colorized),
                             step=batch, max_outputs=20)
            if disp_map is not None:
                tf.summary.image('test_02_groundtruth_disparity', keras.ops.convert_to_numpy(colorize_img(disp_map, cmap='jet')),
                                 step=batch, max_outputs=20)
            tf.summary.image('test_03_left_image', keras.ops.convert_to_numpy(input["left_input"]), step=batch, max_outputs=20)
            tf.summary.image('test_04_right_image', keras.ops.convert_to_numpy(input["right_input"]), step=batch, max_outputs=20)
            if self.pred_dir is not None:
                image_path = self.pred_dir + f"/step{batch}.png"
                keras.utils.save_img(image_path, keras.ops.convert_to_numpy(pred_colorized[0]))
