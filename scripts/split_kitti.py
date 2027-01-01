"""
Splits the KITTI 2012 and 2015 training images into the training and validation
set of configs/train_config_kitti.yaml (354 and 40 stereo pairs). The input needs
the folders left, right and left_disp, with files named like 000000_2012.png.

python scripts/split_kitti.py --input_dir kitti/training --output_dir kitti_madnet
"""
import argparse
import os
import shutil

FOLDERS = ("left", "right", "left_disp")


def split_names(names):
    """Every 10th image of each year, starting from the 4th, is for validation."""
    names = sorted(names)
    val = {name for year in ("2012", "2015") for name in [n for n in names if n.endswith(f"{year}.png")][3::10]}
    return {"train": [name for name in names if name not in val], "val": sorted(val)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    names = {folder: sorted(os.listdir(os.path.join(args.input_dir, folder))) for folder in FOLDERS}
    if not names["left"] == names["right"] == names["left_disp"]:
        raise ValueError(f"The folders {FOLDERS} should have files with the same names")
    for split, split_files in split_names(names["left"]).items():
        for folder in FOLDERS:
            os.makedirs(os.path.join(args.output_dir, split, folder), exist_ok=True)
            for name in split_files:
                shutil.copyfile(os.path.join(args.input_dir, folder, name),
                                os.path.join(args.output_dir, split, folder, name))
        print(f"{split}: {len(split_files)} stereo pairs")


if __name__ == "__main__":
    main()
