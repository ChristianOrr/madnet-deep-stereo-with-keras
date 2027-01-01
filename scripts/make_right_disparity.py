"""
Creates disparity maps for the right images from the ones of the left images,
for datasets that only have groundtruth for the left images, like KITTI. They
are needed to train with mirrored pairs (train_right_disp_dir).

python scripts/make_right_disparity.py --disp_dir left_disp --output_dir right_disp
"""
import argparse
import os

import numpy as np


def left_to_right_disparity(disparity, window=(9, 21), min_difference=1.0, relative_difference=0.05):
    """
    A left pixel at x with disparity d is at x - d in the right image.
    Args:
        disparity: left disparity map with shape (height, width), 0 is invalid
        window: (height, width) of the area to search for closer surfaces
        min_difference, relative_difference: points that are further away than the
            closest surface in the window by more than this get removed. The right
            camera might not see them, which sparse groundtruth can't tell.
    Returns:
        right disparity map with the same shape, 0 is invalid
    """
    from scipy.ndimage import maximum_filter

    height, width = disparity.shape
    y, x = np.nonzero(disparity > 0)
    d = disparity[y, x]
    x_right = np.round(x - d).astype(int)
    inside = x_right >= 0
    y, x_right, d = y[inside], x_right[inside], d[inside]
    right = np.zeros_like(disparity)
    # The closest surface hides the others
    np.maximum.at(right, (y, x_right), d)
    closest = maximum_filter(right, size=window)
    right[closest - right > np.maximum(min_difference, relative_difference * right)] = 0
    return right


def main():
    import tensorflow as tf
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--disp_dir", required=True, help="Folder with the left disparity maps, 16 bit pngs (disparity * 256)")
    parser.add_argument("--output_dir", required=True, help="Folder for the right disparity maps")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    kept = []
    for name in sorted(os.listdir(args.disp_dir)):
        left = tf.io.decode_png(tf.io.read_file(os.path.join(args.disp_dir, name)), 1, tf.uint16).numpy()[..., 0] / 256.0
        right = left_to_right_disparity(left)
        kept.append((right > 0).sum() / max((left > 0).sum(), 1))
        png = tf.io.encode_png(np.round(right * 256).astype("uint16")[..., None])
        tf.io.write_file(os.path.join(args.output_dir, name), png)
    print(f"Created {len(kept)} maps with {100 * np.mean(kept):.0f}% of the groundtruth points")


if __name__ == "__main__":
    main()
