import json
import os

import numpy as np
import tensorflow as tf


class StereoDatasetCreator():
    """
    Takes paths to left and right stereo image directories
    and creates a tf.data.Dataset that returns a batch of left
    and right images. (Optional) Returns the disparities as a target
    using the disparities directories.
    Init Args:
        left_dir: path to left images folder
        right_dir: path to right images folder
        batch_size: desired batch size 
        height: desired height of the image (will be reshaped to this height if necessary)
        width: desired width of the image (will be reshaped to this width if necessary)
        shuffle: True/False
        (Optional) disp_dir: path to disparity maps folder
        (Optional) augment_geometry: random vertical flips and random zooms
        (Optional) right_disp_dir: path to the disparity maps of the right images. With
            these, half of the samples are mirrored with left and right swapped, which
            gives a new view with groundtruth. Doubles the amount of training data.
        (Optional) cache_path: file with the decoded and resized images. It's
            created if it doesn't exist. Reading it is much faster than decoding
            the images, but it needs height * width * 8 bytes per stereo pair.
        (Optional) max_samples: only use this many samples, evenly spread over the dataset
        (Optional) drop_remainder: leave out the last batch if it's smaller than batch_size
        (Optional) compact: return uint16 images and float16 disparities, which are half
            the size to send to the GPU. MADNet converts them back to float32.
    Returns:
        object that can be called to return a tf.data.Dataset
        dataset will return values of the form: 
            {'left_input': (batch, height, width, 3), 'right_input': (batch, height, width, 3)},
            (Optional) (batch, height, width, 1) else None

    This can prepare MADNet data for training/evaluation and prediction
    """
    def __init__(self, left_dir, right_dir, height, width, batch_size=1, shuffle=False, disp_dir=None, augment=False,
                 cache_path=None, max_samples=None, compact=False, augment_geometry=False, right_disp_dir=None,
                 drop_remainder=True):
        self.left_dir = left_dir
        self.right_dir = right_dir
        self.disp_dir = disp_dir
        self.batch_size = batch_size
        self.height = height
        self.width = width
        self.shuffle = shuffle
        self.augment = augment
        self.cache_path = cache_path
        self.max_samples = max_samples
        self.compact = compact
        self.augment_geometry = augment_geometry
        self.right_disp_dir = right_disp_dir
        self.drop_remainder = drop_remainder
        self._cache_file = None

        # These stay tf.constant string tensors (not keras.ops.array, which has no
        # string dtype support on the jax/torch backends) since they're only ever
        # indexed by a traced tf.data index inside the tf.data graph below.
        self.left_names = tf.constant(self._list_files(left_dir))
        self.right_names = tf.constant(self._list_files(right_dir))
        if self.disp_dir is not None:
            self.disp_names = tf.constant(self._list_files(disp_dir))
        if self.right_disp_dir is not None:
            if self.disp_dir is None:
                raise ValueError("right_disp_dir also needs disp_dir")
            self.right_disp_names = tf.constant(self._list_files(right_disp_dir))

        # Check that there is a left image for every right image
        self.num_left = len(self.left_names)
        self.num_right = len(self.right_names)
        if self.num_left != self.num_right:
            raise ValueError(f"Number of right and left images do not match. "
                             f"Left number: {self.num_left}. Right number: {self.num_right}")
        if self.disp_dir is not None:
            self.num_disp = len(self.disp_names)
            if self.num_disp != self.num_left:
                raise ValueError(f"Number of disparity and left/right images do not match. "
                                 f"Disparity number: {self.num_disp}. "
                                 f"Left number: {self.num_left}. "
                                 f"Right number: {self.num_right}.")
        if self.right_disp_dir is not None and len(self.right_disp_names) != self.num_left:
            raise ValueError(f"Number of right disparity and left/right images do not match. "
                             f"Right disparity number: {len(self.right_disp_names)}. "
                             f"Left number: {self.num_left}.")

    @staticmethod
    def _list_files(folder):
        # scandir already knows which entries are files, checking them one by
        # one takes minutes for big datasets on network or mounted drives
        with os.scandir(folder) as entries:
            return sorted(entry.name for entry in entries if entry.is_file())

    def _get_image(self, path):
        """
        Get a single image helper function
        Converts image to float32, normalises values to 0-1
        and resizes to the desired shape
        Args:
            path to image (will be in Tensor format, since its called in a graph)
        Return:
            Tensor in the shape (height, width, 3)
        """
        # Using tf.io.read_file since it can take a tensor as input
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, dtype="float32", expand_animations=False)
        image = tf.image.resize(image, [self.height, self.width], method="bilinear")
        return image

    def _augment_image(self, image):
        image = tf.image.random_hue(image, 0.08)
        image = tf.image.random_saturation(image, 0.6, 1.6)
        return tf.image.random_contrast(image, 0.7, 1.3)

    def _read_pfm_tf(self, file_path):
        """
        Loads a PFM file as a Keras/TensorFlow tensor.
        
        Args:
            file_path: A scalar string tensor containing the path to the file.
            
        Returns:
            A tensor with shape (height, width, channels).
        """
        # 1. Read the entire file content into a single tensor
        raw_content = tf.io.read_file(file_path)

        # 2. Split the header from the binary data. The header is 3 lines.
        # We split into 4 parts: header, dims, scale, and the rest (binary data)
        parts = tf.strings.split(raw_content, sep='\n', maxsplit=3)
        header_line = parts[0]
        dims_line = parts[1]
        scale_line = parts[2]
        binary_data = parts[3]

        # 3. Parse the header information using TensorFlow string ops
        # 'PF' = color (3 channels), 'Pf' = grayscale (1 channel)
        is_color = tf.equal(header_line, 'PF')

        # Parse width and height
        dims = tf.strings.to_number(tf.strings.split(dims_line, ' '), out_type=tf.int32)
        width, height = dims[0], dims[1]
        
        # Parse scale factor to determine endianness
        scale = tf.strings.to_number(scale_line, out_type=tf.float32)
        is_little_endian = scale < 0.0

        # 4. Decode the raw binary data. We must use tf.cond because the
        # 'little_endian' parameter for decode_raw cannot be a tensor.
        def decode_little_endian():
            return tf.io.decode_raw(binary_data, tf.float32, little_endian=True)

        def decode_big_endian():
            return tf.io.decode_raw(binary_data, tf.float32, little_endian=False)

        data_vector = tf.cond(is_little_endian, decode_little_endian, decode_big_endian)

        # 5. Reshape the data vector into the correct image shape
        # We use tf.cond again to handle the conditional channel number
        def get_color_shape():
            return tf.stack([height, width, 3])

        def get_mono_shape():
            return tf.stack([height, width, 1])

        shape = tf.cond(is_color, get_color_shape, get_mono_shape)
        image = tf.reshape(data_vector, shape)

        image = tf.reverse(image, axis=[0])

        return image

    def _resize_disp(self, disp_map):
        """
        Resizes a disparity map to the model resolution. Disparities are
        horizontal pixel offsets, so the values must scale with the width too,
        otherwise they don't match the resized images.
        Nearest neighbor is used since groundtruth can be sparse.
        """
        scale = self.width / tf.shape(disp_map)[1]
        disp_map = tf.image.resize(disp_map, [self.height, self.width], method="nearest")
        return disp_map * tf.cast(scale, tf.float32)

    def _get_pfm(self, path):
        """
        Reads a single pfm disparity file and returns a disparity map.
        This version is fully graph-compatible and uses Keras/TensorFlow ops only.
        
        Args:
            path: A scalar string tensor path to the disparity file.
            
        Returns:
            A tensor disparity map with shape (height, width, 1).
        """
        disp_map = self._read_pfm_tf(path)

        disp_map = tf.where(tf.math.is_inf(disp_map), tf.zeros_like(disp_map), disp_map)

        # Replace the Python `if` with a graph-compatible `tf.cond`
        # Replace: if disp_map.mean() < 0: disp_map *= -1
        disp_map = tf.cond(
            tf.reduce_mean(disp_map) < 0.0,
            lambda: disp_map * -1.0,  # op to run if true
            lambda: disp_map          # op to run if false
        )

        return self._resize_disp(disp_map)

    def _get_disp(self, disp_dir, disp_name):
        """
        Reads a disparity file (.pfm or .png) and returns a processed tensor map.
        This version is fully graph-compatible and uses Keras/TensorFlow ops only.
        
        Args:
            disp_dir: path to the folder of the disparity file.
            disp_name: A scalar string tensor, name of the disparity file.
            
        Returns:
            A tensor disparity map in the format [height, width, 1].
        """
        # Create the full file path using graph-compatible string operations
        disp_path = tf.strings.join([disp_dir, "/", disp_name])

        # Check the file extension using tensor-based operations
        # Use regex_full_match because `endswith` is a python string method
        # and not available on symbolic tensors.
        lower_name = tf.strings.lower(disp_name)
        is_pfm = tf.strings.regex_full_match(lower_name, r'.*\.pfm')
        is_png = tf.strings.regex_full_match(lower_name, r'.*\.png')

        # Assert that the file type is supported. This is the graph-compatible
        # way to raise an error if the condition is not met.
        tf.Assert(
            tf.logical_or(is_pfm, is_png),
            ["Unsupported disparity file detected. Only .pfm and .png are supported. Got:", disp_name]
        )

        def read_and_process_png():
            """Helper function to process PNG files."""
            disp_bytes = tf.io.read_file(disp_path)
            # Using uint16 for higher precision, channels=1 for grayscale
            disp_map = tf.io.decode_png(disp_bytes, dtype="uint16", channels=1)
            disp_map = tf.cast(disp_map, dtype=tf.float32)
            disp_map = disp_map / 256.0
            return self._resize_disp(disp_map)

        # Use tf.cond to choose the correct processing path.
        # It takes a boolean tensor and two functions to execute.
        disp_map = tf.cond(
            is_pfm,
            # Function to run if `is_pfm` is True.
            # It calls the `_get_pfm` function we previously converted.
            true_fn=lambda: self._get_pfm(disp_path),
            # Function to run if `is_pfm` is False.
            false_fn=read_and_process_png
        )

        return disp_map

    def _load_sample(self, index):
        """
        Loads and resizes a single sample using index to find the files
        Args: 
            index: Tensor integer
        Returns:
            stereo input dictionary, target
        """
        left_name = self.left_names[index]
        right_name = self.right_names[index]
        left_image = self._get_image(f"{self.left_dir}/" + left_name)
        right_image = self._get_image(f"{self.right_dir}/" + right_name)

        disp_map = None  
        if self.disp_dir is not None:
            disp_name = self.disp_names[index]
            disp_map = self._get_disp(str(self.disp_dir), disp_name)
            # restore static shape information so Dataset.element_spec is known
            disp_map = tf.ensure_shape(disp_map, (self.height, self.width, 1))

            sample = {'left_input': left_image, 'right_input': right_image, "disp_map": disp_map}
            if self.right_disp_dir is not None:
                right_disp_map = self._get_disp(str(self.right_disp_dir), self.right_disp_names[index])
                sample["right_disp_map"] = tf.ensure_shape(right_disp_map, (self.height, self.width, 1))
            return sample
        else:
            return {'left_input': left_image, 'right_input': right_image}

    def _process_single_batch(self, index):
        """
        Returns a single sample, from the cache if there is one, with augmentation applied
        """
        sample = self._load_sample(index) if self.cache_path is None else self._load_cached_sample(index)
        if self.right_disp_dir is not None:
            sample = self._random_mirror(sample)
        if self.augment_geometry:
            sample = self._random_vertical_flip(self._random_zoom(sample))
        if self.augment:
            for key in ("left_input", "right_input"):
                sample[key] = self._augment_image(sample[key])
        if self.compact:
            sample = {
                key: tf.cast(value, tf.float16) if key == "disp_map" else self._to_uint16(value)
                for key, value in sample.items()
            }
        return sample

    ###########################GEOMETRIC AUGMENTATION##########################
    def _random_mirror(self, sample):
        """
        Mirrors half of the samples. That turns the right camera into the left one,
        so the images are swapped and the groundtruth is the one of the right image.
        """
        mirrored = {
            "left_input": sample["right_input"][:, ::-1],
            "right_input": sample["left_input"][:, ::-1],
            "disp_map": sample["right_disp_map"][:, ::-1],
        }
        mirror = tf.random.uniform(()) < 0.5
        return {key: tf.where(mirror, value, sample[key]) for key, value in mirrored.items()}

    def _random_vertical_flip(self, sample):
        flip = tf.random.uniform(()) < 0.5
        return {key: tf.where(flip, value[::-1], value) for key, value in sample.items()}

    def _random_zoom(self, sample):
        """Zooms in on a random part of half of the samples, up to 1.5 times plus some stretching."""
        zoom = tf.exp(tf.random.uniform((), 0.0, np.log(1.5)))
        stretch = tf.exp(tf.random.uniform((), -0.1, 0.1))
        zoom_y, zoom_x = tf.maximum(zoom / stretch, 1.0), tf.maximum(zoom * stretch, 1.0)
        return tf.cond(
            tf.random.uniform(()) < 0.5,
            lambda: self._zoom(sample, zoom_y, zoom_x, tf.random.uniform(()), tf.random.uniform(())),
            lambda: sample
        )

    def _zoom(self, sample, zoom_y, zoom_x, position_y, position_x):
        # The same box for both images, so the disparities only change with the horizontal zoom
        top, left = position_y * (1.0 - 1.0 / zoom_y), position_x * (1.0 - 1.0 / zoom_x)
        box = [[top, left, top + 1.0 / zoom_y, left + 1.0 / zoom_x]]
        zoomed = {}
        for key, value in sample.items():
            is_disp = key == "disp_map"
            value = tf.image.crop_and_resize(
                value[None], box, [0], (self.height, self.width), method="nearest" if is_disp else "bilinear")[0]
            zoomed[key] = tf.ensure_shape(value * zoom_x if is_disp else value, sample[key].shape)
        return zoomed

    @staticmethod
    def _to_uint16(image):
        # Covers [-0.5, 1.5], since augmented images can be a bit outside of [0, 1].
        # Clipping or uint8 would create pixels with exactly equal channels, and
        # those get huge gradients in the first normalization layers of MADNet.
        return tf.cast(tf.round((image + 0.5) * (65535.0 / 2.0)), tf.uint16)

    @staticmethod
    def _to_uint8(image):
        return tf.cast(tf.round(tf.clip_by_value(image, 0.0, 1.0) * 255.0), tf.uint8)

    ################################CACHE######################################
    def _cache_info(self):
        info = {
            "left_dir": str(self.left_dir),
            "right_dir": str(self.right_dir),
            "disp_dir": None if self.disp_dir is None else str(self.disp_dir),
            "height": self.height,
            "width": self.width,
            "samples": self.num_left,
        }
        if self.right_disp_dir is not None:
            info["right_disp_dir"] = str(self.right_disp_dir)
        return info

    def _disp_keys(self):
        if self.disp_dir is None:
            return []
        return ["disp_map"] if self.right_disp_dir is None else ["disp_map", "right_disp_map"]

    def _prepare_cache(self):
        """Opens the cache, creates it first if it doesn't exist yet"""
        info_path = f"{self.cache_path}.json"
        if not os.path.exists(info_path):
            self._build_cache()
            with open(info_path, "w") as f:
                json.dump(self._cache_info(), f, indent=2)
        with open(info_path) as f:
            info = json.load(f)
        if info != self._cache_info():
            raise ValueError(
                f"The cache {self.cache_path} was made from different data or settings, "
                f"delete it or use another cache_dir.\nCache: {info}\nExpected: {self._cache_info()}"
            )
        self._cache_file = os.open(self.cache_path, os.O_RDONLY)

    def _build_cache(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        print(f"Creating the cache {self.cache_path} for {self.num_left} samples")

        def encode(index):
            sample = self._load_sample(index)
            parts = [
                self._to_uint8(sample[key])
                for key in ("left_input", "right_input")
            ]
            parts += [tf.cast(sample[key], tf.float16) for key in self._disp_keys()]
            return tuple(parts)

        ds = tf.data.Dataset.range(self.num_left).map(encode, num_parallel_calls=os.cpu_count())
        # Only gets its final name once it's complete
        partial_path = f"{self.cache_path}.partial"
        with open(partial_path, "wb") as f:
            for i, parts in enumerate(ds.prefetch(16).as_numpy_iterator(), start=1):
                for part in parts:
                    f.write(part.tobytes())
                if i % 1000 == 0:
                    print(f"Cached {i}/{self.num_left}", flush=True)
        os.replace(partial_path, self.cache_path)

    def _load_cached_sample(self, index):
        image_size = self.height * self.width * 3
        # The disparities are float16, so 2 bytes per pixel
        disp_size = self.height * self.width * 2
        record_size = 2 * image_size + len(self._disp_keys()) * disp_size

        def read(i):
            return np.frombuffer(os.pread(self._cache_file, record_size, int(i) * record_size), np.uint8)

        record = tf.ensure_shape(tf.numpy_function(read, [index], tf.uint8, stateful=False), (record_size,))

        def image(start):
            pixels = tf.reshape(record[start:start + image_size], (self.height, self.width, 3))
            return tf.cast(pixels, tf.float32) / 255.0

        sample = {"left_input": image(0), "right_input": image(image_size)}
        for i, key in enumerate(self._disp_keys()):
            start = 2 * image_size + i * disp_size
            disp_map = tf.bitcast(tf.reshape(record[start:start + disp_size], (-1, 2)), tf.float16)
            sample[key] = tf.cast(tf.reshape(disp_map, (self.height, self.width, 1)), tf.float32)
        return sample

    def __call__(self):
        """
        Creates and returns a tensorflow data.Dataset
        The dataset is shuffled, batched and prefetched
        """
        if self.cache_path is not None and self._cache_file is None:
            self._prepare_cache()
        indexes = np.arange(self.num_left)
        if self.max_samples is not None and self.max_samples < self.num_left:
            indexes = np.linspace(0, self.num_left - 1, self.max_samples).astype(int)
        indexes_ds = tf.data.Dataset.from_tensor_slices(indexes)
        if self.shuffle:
            # A new order every epoch
            indexes_ds = indexes_ds.shuffle(buffer_size=len(indexes), reshuffle_each_iteration=True)

        ds = indexes_ds.map(self._process_single_batch, num_parallel_calls=os.cpu_count())
        ds = ds.batch(batch_size=self.batch_size, drop_remainder=self.drop_remainder)
        ds = ds.prefetch(buffer_size=4)
        return ds
