import argparse
from pathlib import Path

from PIL import Image


try:
    RESAMPLE_BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    RESAMPLE_BICUBIC = Image.BICUBIC


def modcrop(image, scale):
    width, height = image.size
    width -= width % scale
    height -= height % scale
    return image.crop((0, 0, width, height))


def prepare_dataset(root, dataset, scales):
    source_dir = root / "OriginalTestData" / dataset
    if not source_dir.exists():
        raise FileNotFoundError("Missing source folder: {}".format(source_dir))

    image_paths = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        image_paths.extend(sorted(source_dir.glob(pattern)))

    if not image_paths:
        raise FileNotFoundError("No images found in {}".format(source_dir))

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        stem = image_path.stem
        print("Processing {}:".format(image_path.name), end=" ")

        for scale in scales:
            hr = modcrop(image, scale)
            lr_size = (hr.size[0] // scale, hr.size[1] // scale)
            lr = hr.resize(lr_size, RESAMPLE_BICUBIC)

            hr_dir = root / "HR" / dataset / "x{}".format(scale)
            lr_dir = root / "LR" / "LRBI" / dataset / "x{}".format(scale)
            hr_dir.mkdir(parents=True, exist_ok=True)
            lr_dir.mkdir(parents=True, exist_ok=True)

            hr.save(hr_dir / "{}_HR_x{}.png".format(stem, scale))
            lr.save(lr_dir / "{}_LRBI_x{}.png".format(stem, scale))
            print("x{}".format(scale), end=" ")

        print()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare BI HR/LR test images from OriginalTestData."
    )
    parser.add_argument("--dataset", default="Set5", help="Dataset folder name.")
    parser.add_argument(
        "--scales",
        default="2,3,4,8",
        help="Comma separated scale list, e.g. 4 or 2,3,4,8.",
    )
    parser.add_argument(
        "--root",
        default=Path(__file__).resolve().parent,
        type=Path,
        help="RCAN_TestCode folder.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    scales = [int(item.strip()) for item in args.scales.split(",") if item.strip()]
    prepare_dataset(args.root.resolve(), args.dataset, scales)


if __name__ == "__main__":
    main()
