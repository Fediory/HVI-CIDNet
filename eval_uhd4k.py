import os
import csv
import argparse
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import ToTensor, ToPILImage
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from net.CIDNet import CIDNet
import lpips


def uhd_psnr(pred, gt):
    """LLFormer evaluation.py: skimage PSNR on uint8 RGB."""
    return float(peak_signal_noise_ratio(gt, pred))


def uhd_ssim(pred, gt):
    """LLFormer evaluation.py: skimage SSIM, 7x7 window, multichannel."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        score = structural_similarity(gt, pred, full=True, multichannel=True)
    if isinstance(score, tuple):
        score = score[0]
    return float(score)


def sliding_starts(length, patch, stride):
    """Start indices that cover [0, length] with tiles of `patch` every `stride`."""
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    if starts[-1] != last:
        starts.append(last)
    return starts


def linear_blend_window(size, fade_in, fade_out):
    """1D fusion weight. Overlap bands ramp linearly between 0 and 1.

    fade_in pixels on the leading side go 0 -> 1 toward the patch center.
    fade_out pixels on the trailing side go 1 -> 0 toward the outer edge.
    The center, and any side that lies on the image border (fade == 0), stays 1.
    Adjacent patches therefore cross-fade across the overlap instead of
    leaving a hard seam.
    """
    weight = torch.ones(size, dtype=torch.float32)
    fade_in = int(min(max(fade_in, 0), size))
    fade_out = int(min(max(fade_out, 0), size))
    if fade_in > 1:
        weight[:fade_in] = torch.linspace(0, 1, fade_in)
    elif fade_in == 1:
        weight[0] = 0.5
    if fade_out > 0:
        ramp = torch.tensor([0.5]) if fade_out == 1 else torch.linspace(1, 0, fade_out)
        start = size - fade_out
        if fade_in + fade_out > size:
            weight[start:] = torch.minimum(weight[start:], ramp)
        else:
            weight[start:] = ramp
    return weight


def iter_patch_weights(height, width, patch_h, patch_w, stride_h, stride_w):
    """LLFormer test grid: 720x1280 patches, stride half of each side.

    A final tile is added when the image edge is not an exact multiple, so the
    linear fusion still covers every pixel.
    """
    patch_h = min(patch_h, height)
    patch_w = min(patch_w, width)
    stride_h = patch_h if height <= patch_h else stride_h
    stride_w = patch_w if width <= patch_w else stride_w
    ys = sliding_starts(height, patch_h, stride_h)
    xs = sliding_starts(width, patch_w, stride_w)
    y_windows = []
    for iy, y in enumerate(ys):
        fade_top = 0 if iy == 0 else ys[iy - 1] + patch_h - y
        fade_bottom = 0 if iy == len(ys) - 1 else y + patch_h - ys[iy + 1]
        y_windows.append(linear_blend_window(patch_h, fade_top, fade_bottom))
    x_windows = []
    for ix, x in enumerate(xs):
        fade_left = 0 if ix == 0 else xs[ix - 1] + patch_w - x
        fade_right = 0 if ix == len(xs) - 1 else x + patch_w - xs[ix + 1]
        x_windows.append(linear_blend_window(patch_w, fade_left, fade_right))
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            weight = y_windows[iy][:, None] * x_windows[ix][None, :]
            yield y, x, patch_h, patch_w, weight


def blend_coverage(height, width, patch_h, patch_w, stride_h, stride_w):
    """Accumulated fusion weight. Interior pixels of a regular grid sum to 1."""
    acc = torch.zeros(height, width)
    count = 0
    for y, x, ph, pw, weight in iter_patch_weights(height, width, patch_h, patch_w, stride_h, stride_w):
        acc[y:y + ph, x:x + pw] += weight
        count += 1
    return acc, count


@torch.inference_mode()
def forward_patch(model, patch, gamma, factor=8):
    _, _, h, w = patch.shape
    pad_h = (factor - h % factor) % factor
    pad_w = (factor - w % factor) % factor
    if pad_h or pad_w:
        patch = F.pad(patch, (0, pad_w, 0, pad_h), mode="reflect")
    output = model(patch ** gamma)
    return output[:, :, :h, :w].clamp(0, 1)


@torch.inference_mode()
def enhance_image(model, image, patch_h, patch_w, stride_h, stride_w, gamma):
    """image: 1x3xHxW. Overlapping patches are fused with the linear window."""
    _, _, height, width = image.shape
    acc = torch.zeros(1, 3, height, width, device=image.device)
    weight_acc = torch.zeros(1, 1, height, width, device=image.device)
    for y, x, ph, pw, weight in iter_patch_weights(height, width, patch_h, patch_w, stride_h, stride_w):
        weight = weight.to(device=image.device, dtype=image.dtype)
        pred = forward_patch(model, image[:, :, y:y + ph, x:x + pw], gamma)
        acc[:, :, y:y + ph, x:x + pw] += pred * weight
        weight_acc[:, :, y:y + ph, x:x + pw] += weight
    return (acc / weight_acc.clamp_min(1e-8)).clamp(0, 1)


SPLITS = {
    "4k": {
        "input_dir": "./datasets/UHD_4K/test/low",
        "gt_dir": "./datasets/UHD_4K/test/high",
        "output_dir": "./output/UHD_4K/",
    },
    "8k": {
        "input_dir": "./datasets/UHD_8K/test/low",
        "gt_dir": "./datasets/UHD_8K/test/high",
        "output_dir": "./output/UHD_8K/",
    },
}


def list_images(folder):
    names = [name for name in os.listdir(folder) if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    names.sort()
    return names


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CIDNet on UHD-4K or UHD-8K")
    parser.add_argument("--dataset", type=str, default="4k", choices=sorted(SPLITS))
    parser.add_argument("--weights", type=str, default="./weights/train/epoch_14.pth")
    parser.add_argument("--input_dir", type=str, default=None, help="default comes from --dataset")
    parser.add_argument("--gt_dir", type=str, default=None, help="default comes from --dataset")
    parser.add_argument("--output_dir", type=str, default=None, help="default comes from --dataset")
    parser.add_argument("--no_patch", action="store_true", help="forward the whole image in one pass, without patch fusion")
    parser.add_argument("--patch_height", type=int, default=720, help="LLFormer UHD patch height")
    parser.add_argument("--patch_width", type=int, default=1280, help="LLFormer UHD patch width")
    parser.add_argument("--stride_height", type=int, default=360, help="LLFormer vertical stride, half the patch height")
    parser.add_argument("--stride_width", type=int, default=640, help="LLFormer horizontal stride, half the patch width")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0, help="evaluate at most N images; 0 means the whole split")
    parser.add_argument("--gpu_memory_fraction", type=float, default=0.0, help="cap this process to a fraction of GPU memory; 0 disables the cap")
    args = parser.parse_args()
    spec = SPLITS[args.dataset]
    if args.input_dir is None:
        args.input_dir = spec["input_dir"]
    if args.gt_dir is None:
        args.gt_dir = spec["gt_dir"]
    if args.output_dir is None:
        output_dir = spec["output_dir"]
        if args.no_patch:
            output_dir = output_dir.rstrip("/") + "_full/"
        args.output_dir = output_dir
    return args


def main():
    args = parse_args()
    if not args.no_patch:
        if min(args.patch_height, args.patch_width, args.stride_height, args.stride_width) <= 0:
            raise ValueError("patch and stride must be positive")
        if args.stride_height > args.patch_height or args.stride_width > args.patch_width:
            raise ValueError("each stride must be <= its patch side so neighboring patches overlap or abut")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cudnn.benchmark = True
    if args.gpu_memory_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)

    names = list_images(args.input_dir)
    if args.limit > 0:
        names = names[:args.limit]
    if not names:
        raise FileNotFoundError("no images in %s" % args.input_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    with Image.open(os.path.join(args.input_dir, names[0])) as sample:
        sample_w, sample_h = sample.size
    if args.no_patch:
        print("dataset %s, %dx%d, full-image inference" % (args.dataset, sample_w, sample_h))
    else:
        coverage, n_patches = blend_coverage(
            sample_h, sample_w, args.patch_height, args.patch_width, args.stride_height, args.stride_width
        )
        print(
            "dataset %s, %dx%d, patch %dx%d stride %dx%d, %d patches, weight sum min %.4f max %.4f"
            % (
                args.dataset,
                sample_w,
                sample_h,
                args.patch_height,
                args.patch_width,
                args.stride_height,
                args.stride_width,
                n_patches,
                float(coverage.min()),
                float(coverage.max()),
            )
        )

    model = CIDNet().cuda()
    state = torch.load(args.weights, map_location="cuda")
    model.load_state_dict(state)
    model.eval()
    print("loaded %s" % args.weights)

    loss_fn = lpips.LPIPS(net="alex").cuda()
    to_tensor = ToTensor()
    to_image = ToPILImage()
    scores = []
    csv_path = os.path.join(args.output_dir, "per_image.csv")
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["name", "psnr", "ssim", "lpips"])
        for name in tqdm(names):
            out_path = os.path.join(args.output_dir, name)
            pred = None
            if os.path.isfile(out_path):
                try:
                    pred = np.array(Image.open(out_path).convert("RGB"))
                except Exception:
                    pred = None
            if pred is None:
                low = Image.open(os.path.join(args.input_dir, name)).convert("RGB")
                image = to_tensor(low).unsqueeze(0).cuda()
                if args.no_patch:
                    output = forward_patch(model, image, args.gamma)
                else:
                    output = enhance_image(
                        model,
                        image,
                        args.patch_height,
                        args.patch_width,
                        args.stride_height,
                        args.stride_width,
                        args.gamma,
                    )
                to_image(output.squeeze(0).cpu()).save(out_path)
                pred = np.array(to_image(output.squeeze(0).cpu()))
                del image, output
                torch.cuda.empty_cache()

            gt_path = os.path.join(args.gt_dir, name)
            if not os.path.isfile(gt_path):
                continue
            gt = np.array(Image.open(gt_path).convert("RGB"))
            if pred.shape != gt.shape:
                pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.BICUBIC))
            psnr = uhd_psnr(pred, gt)
            ssim = uhd_ssim(pred, gt)
            lp = loss_fn(lpips.im2tensor(gt).cuda(), lpips.im2tensor(pred).cuda()).item()
            scores.append((name, psnr, ssim, lp))
            writer.writerow([name, "%.6f" % psnr, "%.6f" % ssim, "%.6f" % lp])
            csv_file.flush()

    if not scores:
        print("no paired ground truth, images saved to %s" % args.output_dir)
        return
    avg_psnr = sum(item[1] for item in scores) / len(scores)
    avg_ssim = sum(item[2] for item in scores) / len(scores)
    avg_lpips = sum(item[3] for item in scores) / len(scores)
    print("===> Avg.PSNR: {:.4f} dB".format(avg_psnr))
    print("===> Avg.SSIM: {:.4f}".format(avg_ssim))
    print("===> Avg.LPIPS: {:.4f}".format(avg_lpips))
    summary = os.path.join(args.output_dir, "metrics.md")
    with open(summary, "w") as f:
        f.write("dataset: %s\n" % args.dataset)
        f.write("weights: %s\n" % args.weights)
        f.write("input: %s\n" % args.input_dir)
        f.write("no_patch: %s\n" % args.no_patch)
        if not args.no_patch:
            f.write("patch: %d x %d\n" % (args.patch_height, args.patch_width))
            f.write("stride: %d x %d\n" % (args.stride_height, args.stride_width))
        f.write("images: %d\n" % len(scores))
        f.write("| PSNR | SSIM | LPIPS |\n")
        f.write("|---|---|---|\n")
        f.write("| %.4f | %.4f | %.4f |\n" % (avg_psnr, avg_ssim, avg_lpips))
    print("saved %s" % summary)


if __name__ == "__main__":
    main()
