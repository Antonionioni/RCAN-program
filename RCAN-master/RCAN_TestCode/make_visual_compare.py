import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


try:
    RESAMPLE_BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    RESAMPLE_BICUBIC = Image.BICUBIC


def rgb_to_y(image):
    array = np.asarray(image.convert("RGB")).astype(np.float64)
    return 16.0 + (65.738 * array[:, :, 0] + 129.057 * array[:, :, 1] + 25.064 * array[:, :, 2]) / 256.0


def crop_border(array, border):
    if border <= 0:
        return array
    if array.shape[0] <= 2 * border or array.shape[1] <= 2 * border:
        return array
    return array[border:-border, border:-border]


def psnr_y(sr, hr, scale):
    sr_y = crop_border(rgb_to_y(sr), scale)
    hr_y = crop_border(rgb_to_y(hr), scale)
    mse = np.mean((sr_y - hr_y) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def gaussian_kernel(size=11, sigma=1.5):
    ax = np.arange(size, dtype=np.float64) - size // 2
    kernel = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / np.sum(kernel)
    return np.outer(kernel, kernel)


def convolve2d_valid(image, kernel):
    try:
        from scipy.signal import convolve2d

        return convolve2d(image, kernel, mode="valid", boundary="fill", fillvalue=0)
    except Exception:
        kh, kw = kernel.shape
        out_h = image.shape[0] - kh + 1
        out_w = image.shape[1] - kw + 1
        if out_h <= 0 or out_w <= 0:
            return image
        output = np.empty((out_h, out_w), dtype=np.float64)
        for y in range(out_h):
            for x in range(out_w):
                output[y, x] = np.sum(image[y : y + kh, x : x + kw] * kernel)
        return output


def ssim_y(sr, hr, scale):
    img1 = crop_border(rgb_to_y(sr), scale)
    img2 = crop_border(rgb_to_y(hr), scale)
    if img1.shape[0] < 11 or img1.shape[1] < 11:
        return float("nan")

    window = gaussian_kernel()
    k1, k2, value_range = 0.01, 0.03, 255.0
    c1 = (k1 * value_range) ** 2
    c2 = (k2 * value_range) ** 2

    mu1 = convolve2d_valid(img1, window)
    mu2 = convolve2d_valid(img2, window)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = convolve2d_valid(img1 * img1, window) - mu1_sq
    sigma2_sq = convolve2d_valid(img2 * img2, window) - mu2_sq
    sigma12 = convolve2d_valid(img1 * img2, window) - mu1_mu2

    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(np.mean(ssim_map))


def open_image(path):
    return Image.open(path).convert("RGB")


def find_input_stem(root, dataset, requested):
    original_dir = root / "OriginalTestData" / dataset
    candidates = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        candidates.extend(original_dir.glob(pattern))
    stems = {path.stem.lower(): path.stem for path in candidates}
    if requested.lower() in stems:
        return stems[requested.lower()]
    raise FileNotFoundError(
        "Could not find image '{}' in {}. Available stems: {}".format(
            requested, original_dir, ", ".join(sorted(stems.values()))
        )
    )


def image_for_method(root, dataset, scale, degradation, method, stem, hr):
    method_key = method.lower()
    if method_key in ("hr", "gt", "groundtruth", "ground_truth"):
        return hr, "HR"

    if method_key in ("bicubic", "bi", "lrbi"):
        lr_path = root / "LR" / "LRBI" / dataset / "x{}".format(scale) / "{}_LRBI_x{}.png".format(stem, scale)
        lr = open_image(lr_path)
        return lr.resize(hr.size, RESAMPLE_BICUBIC), "Bicubic"

    sr_path = (
        root
        / "SR"
        / degradation
        / method
        / dataset
        / "x{}".format(scale)
        / "{}_{}_x{}.png".format(stem, method, scale)
    )
    return open_image(sr_path), method


def normalize_size(image, size):
    if image.size == size:
        return image
    return image.resize(size, RESAMPLE_BICUBIC)


def crop_patch(image, crop):
    if crop is None:
        return image
    x, y, width, height = crop
    return image.crop((x, y, x + width, y + height))


def default_crop(size, patch_size):
    width, height = size
    side = min(patch_size, width, height)
    x = max(0, (width - side) // 2)
    y = max(0, (height - side) // 2)
    return (x, y, side, side)


def draw_label(draw, box, label, font, small_font, fill):
    x0, y0, x1, y1 = box
    lines = label.split("\n")
    padding = 8
    line_heights = []
    max_width = 0
    for index, line in enumerate(lines):
        active_font = font if index == 0 else small_font
        bbox = draw.textbbox((0, 0), line, font=active_font)
        line_heights.append(bbox[3] - bbox[1])
        max_width = max(max_width, bbox[2] - bbox[0])
    label_height = sum(line_heights) + padding * 2 + (len(lines) - 1) * 2
    draw.rectangle((x0, y1 - label_height, x0 + max_width + padding * 2, y1), fill=(0, 0, 0))
    cursor_y = y1 - label_height + padding
    for index, line in enumerate(lines):
        active_font = font if index == 0 else small_font
        draw.text((x0 + padding, cursor_y), line, font=active_font, fill=fill)
        cursor_y += line_heights[index] + 2


def build_figure(root, dataset, stem, scale, degradation, methods, crop, patch_size, output):
    hr_path = root / "HR" / dataset / "x{}".format(scale) / "{}_HR_x{}.png".format(stem, scale)
    hr = open_image(hr_path)

    entries = []
    for method in methods:
        image, label_name = image_for_method(root, dataset, scale, degradation, method, stem, hr)
        image = normalize_size(image, hr.size)
        if label_name != "HR":
            score = "{:.2f} / {:.4f}".format(psnr_y(image, hr, scale), ssim_y(image, hr, scale))
            label = "{}\nPSNR/SSIM {}".format(label_name, score)
        else:
            label = "HR"
        entries.append((label, image))

    if crop is None:
        crop = default_crop(hr.size, patch_size)

    patches = [(label, crop_patch(image, crop)) for label, image in entries]
    patch_w, patch_h = patches[0][1].size
    gap = 8
    margin = 12
    title_h = 42
    canvas_w = margin * 2 + patch_w * len(patches) + gap * (len(patches) - 1)
    canvas_h = margin * 2 + title_h + patch_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
        small_font = ImageFont.truetype("arial.ttf", 13)
        title_font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    title = "{} BI x{} visual comparison, crop x={} y={} w={} h={}".format(
        stem, scale, crop[0], crop[1], crop[2], crop[3]
    )
    draw.text((margin, margin), title, font=title_font, fill=(20, 20, 20))

    x = margin
    y = margin + title_h
    for label, patch in patches:
        canvas.paste(patch, (x, y))
        draw.rectangle((x, y, x + patch_w - 1, y + patch_h - 1), outline=(35, 35, 35), width=1)
        draw_label(draw, (x, y, x + patch_w, y + patch_h), label, font, small_font, (255, 255, 255))
        x += patch_w + gap

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


def parse_crop(text):
    if text is None:
        return None
    parts = [int(item.strip()) for item in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--crop must be x,y,w,h")
    return tuple(parts)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Make a Fig.5-style visual comparison image with PSNR/SSIM labels."
    )
    parser.add_argument("--image", required=True, help="Image stem in OriginalTestData, e.g. baby or picture.")
    parser.add_argument("--dataset", default="Set5", help="Dataset folder name.")
    parser.add_argument("--scale", type=int, default=4, help="SR scale.")
    parser.add_argument("--degradation", default="BI", help="Degradation folder under SR, default BI.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["HR", "Bicubic", "RCAN", "RCANplus"],
        help="Methods to show. Built-ins: HR, Bicubic. SR methods use SR/<degradation>/<method>/...",
    )
    parser.add_argument("--crop", type=parse_crop, help="Optional crop in HR coordinates: x,y,w,h.")
    parser.add_argument("--patch-size", type=int, default=180, help="Center crop size when --crop is omitted.")
    parser.add_argument(
        "--root",
        default=Path(__file__).resolve().parent,
        type=Path,
        help="RCAN_TestCode folder.",
    )
    parser.add_argument("--output", type=Path, help="Output PNG path.")
    return parser.parse_args()


def main():
    args = parse_args()
    root = args.root.resolve()
    stem = find_input_stem(root, args.dataset, args.image)
    output = args.output
    if output is None:
        output = root / "VisualCompare" / "fig5_like_{}_bi_x{}.png".format(stem, args.scale)
    else:
        output = output.resolve()
    result = build_figure(
        root,
        args.dataset,
        stem,
        args.scale,
        args.degradation,
        args.methods,
        args.crop,
        args.patch_size,
        output,
    )
    print("Saved {}".format(result))


if __name__ == "__main__":
    main()
