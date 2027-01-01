# Keras 3 Implementation of MADNet
## Important Update: Migrated to Keras 3
The migration from TensorFlow 2 to Keras 3 is complete. The same code now trains, predicts and adapts online with **JAX, TensorFlow or PyTorch**, and there are new pretrained models for it.

**Why this matters**
- **Use the framework you already have.** You can switch with one setting, and the same weights file works with all three.
- **Not tied to one framework.** The previous version only worked with TensorFlow 2, and its dependencies were getting outdated.
- **Online adaptation is no longer limited to eager mode.** MAD, which adapts only some of the modules, is now compiled with JAX and TensorFlow.

**How the multi-backend support works**

The model, losses, metrics and image warping are written once with `keras.ops`, so they're the same for every backend. Keras handles normal training, but its training step always updates the whole model, and MAD needs to update only some of the modules. That part has its own training step for each backend: `jax.vjp`, `tf.GradientTape` and `torch.autograd`. Each step only calculates the gradients of the selected modules. TensorFlow's `tf.data` loads the images for all three.

**Does it give the same results?**

The pretrained models have practically the same error (EPE in pixels) with each backend:

| Model | Images | JAX | TensorFlow | PyTorch |
|---|---|---|---|---|
| `flyingthings` | 100 from FlyingThings3D | 1.2324 | 1.2321 | 1.2321 |
| `flyingthings_general` | 100 from FlyingThings3D | 1.3856 | 1.3857 | 1.3857 |
| `kitti` | 40 from KITTI | 0.6839 | 0.6836 | 0.6836 |

They also learn the same way. This is the error while training on KITTI images, starting from the same weights:

| Training step | JAX | TensorFlow | PyTorch |
|---|---|---|---|
| 1 | 2.2251 | 2.2251 | 2.2251 |
| 5 | 3.2771 | 3.2763 | 3.2762 |
| 10 | 1.5221 | 1.5221 | 1.5220 |
| Prediction after training | 2.3953 | 2.3953 | 2.3953 |

Every step uses different images, so the error goes up and down. The point is that it does so equally. The same [tests](tests/test_mad.py) also pass with all three backends.

**Using the previous version?** The TensorFlow 2 code is still available under the tag [v1-tensorflow2](https://github.com/ChristianOrr/madnet-deep-stereo-with-keras/tree/v1-tensorflow2). Its weights are still on [huggingface](https://huggingface.co/ChristianOrr/madnet_keras), but they only work with that version of the code.

## Introduction
MADNet is a deep stereo depth estimation model. Its key defining features are:
 1. It has a light-weight architecture which means it has low latency.
 2. It supports self-supervised training, so it can be conveniently adapted in the field with no training data. 
 3. It's a stereo depth model, which means it's capable of high accuracy.

This code is an implementation of MADNet in Keras 3. Training and inferencing work with the JAX, TensorFlow and PyTorch backends.

### Capabilities
- Training with groundtruth and without groundtruth (self-supervised) with the .fit method. 
- Inferencing without adaptation, with full MAD (all 6 modules) and with MAD (1-5 modules) with the .predict method, or one frame at a time with .adapt_step for live streams.
- The modules for MAD are selected randomly or sequentially.
- MAD++ isn't currently implemented. 

### Supplementary Material
- Pretrained model weights and training info: [madnet_keras](https://huggingface.co/ChristianOrr/madnet_keras)
- Subclassed MADNet implementation: [subclassed-madnet-keras](https://github.com/ChristianOrr/subclassed-madnet-keras)
- Tensorflow 1 MADNet implementation: [Real-time-self-adaptive-deep-stereo](https://github.com/CVLAB-Unibo/Real-time-self-adaptive-deep-stereo).
- Research paper for MADNet and MAD: [Real-time self-adaptive deep stereo](https://arxiv.org/abs/1810.05424). 
- MAD++ adaptation paper: [Continual Adaptation for Deep Stereo](https://arxiv.org/pdf/2007.05233.pdf).
- Stereo Camera Calibration: [stereo-camera-calibration](https://github.com/ChristianOrr/stereo-camera-calibration).

![image](images/MADNet.png)

**Abstract**:

Deep convolutional neural networks trained end-to-end are the undisputed state-of-the-art methods to regress dense disparity maps directly from stereo pairs. However, such methods suffer from notable accuracy drops when exposed to scenarios significantly different from those seen in the training phase (e.g.real vs synthetic images, indoor vs outdoor, etc). As it is unlikely to be able to gather enough samples to achieve effective training/ tuning in any target domain, we propose to perform unsupervised and continuous online adaptation of a deep stereo network in order to preserve its accuracy independently of the sensed environment. However, such a strategy can be extremely demanding regarding computational resources and thus not enabling real-time performance. Therefore, we address this side effect by introducing a new lightweight, yet effective, deep stereo architecture Modularly ADaptive Network (MADNet) and by developing Modular ADaptation (MAD), an algorithm to train independently only sub-portions of our model. By deploying MADNet together with MAD we propose the first ever realtime self-adaptive deep stereo system.


## Requirements
Python 3.12 or newer. Install the packages with [uv](https://docs.astral.sh/uv/) from the root of the repository:

```bash
uv sync
```

This installs all three backends. TensorFlow is always needed, since it loads the images. To use another PyTorch build, change its source in `pyproject.toml`.

The backend is set with `backend` in the training configs, or with the `KERAS_BACKEND` environment variable everywhere else.

## Pretrained Weights
The weights are in the huggingface repo: [madnet_keras](https://huggingface.co/ChristianOrr/madnet_keras). They're downloaded automatically when you use one of these names for `weights_path` in a config:

| Name | Use it for | FlyingThings3D EPE | KITTI EPE |
|---|---|---|---|
| `flyingthings` | Finetuning on your own data | **1.34** | 4.41 |
| `flyingthings_general` | New images, without finetuning | 1.48 | 1.71 |
| `kitti` | Driving scenes | 2.70 | **0.68** |

The EPE is the average error in pixels at 640x480, on 4,248 validation pairs of FlyingThings3D and 40 held back pairs of KITTI 2012 and 2015. The KITTI pairs weren't used for training, but they were used to select the best epoch of the `kitti` model. These aren't official KITTI benchmark scores.

## Data Preparation
For the training and inferencing scripts to function the data needs to be prepared in the following way. For supervised training the left rectified, right rectified and groundtruth is needed. Optionally for validation, the rectified left, rectified right and groundtruth can also be used during supervised training. Note that Bad3 and EPE metrics can only be provided if groundtruth is available. Each file needs to be placed in its own folder with the same filename, since the left, right and groundtruth is matched based on the order they are placed in the folder. For unsupervised training / inferencing the same method is used but only left and right rectified images are needed. If you would like to load the images using a different method (like from a CSV file) you will need to update the StereoDatasetCreator class with your own code in the preprocessing.py script.  

Note: The stereo images need to be rectified for both supervised and unsupervised training and inferencing. If you don't have rectified stereo images or don't know what that is, don't worry, I have created a notebook to show you how to calibrate and rectify your stereo images  [here](https://colab.research.google.com/github/ChristianOrr/stereo-camera-calibration/blob/main/stereo_calibration.ipynb).

## Training
Two training options are available, supervised training (with groundtruth disparity) and self-supervised training (no groundtruth disparity). It's recommended to start from the pretrained weights, or to do supervised training first, before doing self-supervised training on your own dataset.

Everything is set in a config file, including the dataset folders, the backend and the weights to start from:

```bash
python scripts/train.py --config configs/train_config.yaml
```

Leave out the groundtruth folder in the config to train self-supervised. The best epoch, the history and the TensorBoard logs are saved in the output folder. If a training gets interrupted, run the same command again to continue it.

### How the pretrained models were trained
Both trainings ran on a single RTX 4070 Ti SUPER. The exact parameters are in the configs.

- **FlyingThings3D** ([train_config.yaml](configs/train_config.yaml)): trained from scratch on 8 million stereo pairs in about 28 hours. Half of the pairs were mirrored, with left and right swapped, which doubles the number of different training pairs. `flyingthings` is the best epoch and `flyingthings_general` is an earlier one, which handles new scenes better.
- **KITTI** ([train_config_kitti.yaml](configs/train_config_kitti.yaml)): finetuned from `flyingthings` on 354 pairs of KITTI 2012 and 2015, also with mirrored pairs. The best epoch was reached after about 12 minutes.

KITTI needs some preparation first: [split_kitti.py](scripts/split_kitti.py) creates the same training and validation split, and [make_right_disparity.py](scripts/make_right_disparity.py) creates the groundtruth for the mirrored pairs. Both explain how to run them at the top of the file.

## Inferencing / Online Adaptation
The [inference notebook](notebooks/inference.ipynb) predicts the disparity maps for a folder of stereo images. Choose your image folders, the model and the type of adaptation in [infer_config.yaml](configs/infer_config.yaml), then run the notebook from top to bottom. It can show the disparity maps and save the adapted model.

There are three ways to run it:
1. **Inferencing only**: the model doesn't change. This is the fastest option, and a good choice when the model already suits your images.
2. **Full MAD**: the whole model adapts to every batch of images it sees, without groundtruth. It adapts the quickest, but each step takes the most work.
3. **MAD**: only some of the modules adapt at each step, chosen randomly or in order. Each step is lighter, but it takes longer to adapt.

For a live camera, call `model.adapt_step` for each new frame. It returns the disparity and adapts the model in the same step.

## Adaptation Results
### Disparity Maps
The image below shows the predictions of the different methods at each step. The depth map colors are such that red is closest, green is medium distance and blue far.

From left to right:
1. Left rectified RGB images.
2. The `kitti` model, without adaptation.
3. The `flyingthings` model with full MAD (adapting all 6 modules).
4. The `flyingthings` model with MAD (adapting 1 random module).
5. The `flyingthings` model without adaptation.

None of these images were used for training, but they were used to select the best epoch of the `kitti` model. The models adapt without groundtruth and loop over the same 40 KITTI pairs, so the later rows show scenes they have adapted to before. `scripts/adaptation_results.py` creates this image.

![image](images/adaptation_results.png)

The average error in pixels of each method on these images:

| Method | First time through the 40 pairs | Last quarter of the steps |
|---|---|---|
| `kitti` model | 0.68 | 0.68 |
| `flyingthings` with full MAD | 2.77 | 0.90 |
| `flyingthings` with MAD | 4.37 | 1.05 |
| `flyingthings` without adaptation | 4.41 | 4.43 |

## Limitations
- The images must be rectified, and the left and right image can't be swapped.
- `flyingthings` can predict far too large disparities on plain surfaces like roads. Finetuning or adaptation fixes this, otherwise use `flyingthings_general`.
- The `kitti` model is specialised in driving scenes and is less accurate on other images.

## Tests
The backend can't change while Python is running, so run the tests once for each backend:

```bash
KERAS_BACKEND=jax python tests/test_mad.py
KERAS_BACKEND=tensorflow python tests/test_mad.py
KERAS_BACKEND=torch python tests/test_mad.py
```

With JAX on a GPU, a few tests can fail on small rounding differences. Set `JAX_PLATFORMS=cpu` to avoid this.

## BibTeX entry and citation info

```bibtex
@InProceedings{Tonioni_2019_CVPR,
    author = {Tonioni, Alessio and Tosi, Fabio and Poggi, Matteo and Mattoccia, Stefano and Di Stefano, Luigi},
    title = {Real-time self-adaptive deep stereo},
    booktitle = {The IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
    month = {June},
    year = {2019}    
}
```

```bibtex
@article{Poggi2021continual,
    author={Poggi, Matteo and Tonioni, Alessio and Tosi, Fabio
            and Mattoccia, Stefano and Di Stefano, Luigi},
    title={Continual Adaptation for Deep Stereo},
    journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
    year={2021}
}
```

```bibtex
@InProceedings{MIFDB16,
  author    = "N. Mayer and E. Ilg and P. Hausser and P. Fischer and D. Cremers and A. Dosovitskiy and T. Brox",
  title     = "A Large Dataset to Train Convolutional Networks for Disparity, Optical Flow, and Scene Flow Estimation",
  booktitle = "IEEE International Conference on Computer Vision and Pattern Recognition (CVPR)",
  year      = "2016",
  note      = "arXiv:1512.02134",
  url       = "http://lmb.informatik.uni-freiburg.de/Publications/2016/MIFDB16"
}
```

```bibtex
@INPROCEEDINGS{Geiger2012CVPR,
  author = {Andreas Geiger and Philip Lenz and Raquel Urtasun},
  title = {Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite},
  booktitle = {Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2012}
}
```

```bibtex
@INPROCEEDINGS{Menze2015CVPR,
  author = {Moritz Menze and Andreas Geiger},
  title = {Object Scene Flow for Autonomous Vehicles},
  booktitle = {Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2015}
}
```

