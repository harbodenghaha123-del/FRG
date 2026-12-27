import argparse
import os
import sys

import cv2
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

from attnflow.backends.flux2klein import Flux2KleinBackend
from attnflow.backends.zimage import ZImageBackend
from attnflow.geometry import pixel_point_pairs, resize_pair
from attnflow.loop import run_drag


WEIGHTS = {
    "zimage": "/sharefiles4/denghaobo/models/AttnDragFrontier/Z-Image",
    "flux2": "/sharefiles4/denghaobo/models/AttnDragFrontier/FLUX.2-klein-base-4B",
}
DEFAULT_IMAGE = "/sharefiles4/denghaobo/datasets/Flickr1024/1/input/002.png"
DEFAULT_MASK = "/sharefiles4/denghaobo/datasets/Flickr1024/1/mask_erode/002.png"


def pick_4090():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    chosen = None
    for index in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(index)
        print(f"gpu {index}: {name}", flush=True)
        if chosen is None and "4090" in name:
            chosen = index
    if chosen is None:
        raise SystemExit("RTX 4090 is not visible")
    return f"cuda:{chosen}"


def report(original, result, content):
    diff = np.abs(result.astype(np.float32) - original.astype(np.float32)).mean(axis=2)
    hole = content < 1
    print(f"mae_all {diff.mean():.3f}", flush=True)
    print(f"mae_content {diff[~hole].mean():.3f}", flush=True)
    if hole.any():
        print(f"mae_hole {diff[hole].mean():.3f}", flush=True)
    print(f"content_ratio {content.mean():.4f} points_done", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Z-Image rectangling drag, no attention gradient yet.")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--mask", default=DEFAULT_MASK)
    parser.add_argument("--output", default="")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--start-t", type=float, default=0.4)
    parser.add_argument("--end-t", type=float, default=0.3)
    parser.add_argument("--noise-scale", type=float, default=0.6)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="A photo of a scene.")
    parser.add_argument("--model", choices=["zimage", "flux2"], default="zimage")
    parser.add_argument("--guidance", action="store_true")
    parser.add_argument("--g-weight", type=float, default=150.0)
    parser.add_argument("--loss-mode", choices=["keep", "content"], default="keep")
    parser.add_argument("--update-cap", type=float, default=0.2)
    parser.add_argument("--inner-steps", type=int, default=0)
    parser.add_argument("--latent-step", type=float, default=8.0)
    args = parser.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise SystemExit(f"could not read {args.image} or {args.mask}")
    image, mask = resize_pair(image, mask, args.max_side)
    content, source, target = pixel_point_pairs(image, mask)
    print(f"image {image.shape[0]}x{image.shape[1]} points {len(source)}", flush=True)

    device = pick_4090()
    backend_cls = ZImageBackend if args.model == "zimage" else Flux2KleinBackend
    backend = backend_cls(WEIGHTS[args.model], device)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(
        f"model {args.model} guidance {args.guidance} mode {args.loss_mode} "
        f"g_weight {args.g_weight} cap {args.update_cap}",
        flush=True,
    )
    result_rgb = run_drag(
        backend,
        rgb,
        source,
        target,
        args.prompt,
        steps=args.steps,
        start_t=args.start_t,
        end_t=args.end_t,
        noise_scale=args.noise_scale,
        seed=args.seed,
        guidance=args.guidance,
        g_weight=args.g_weight,
        loss_mode=args.loss_mode,
        content_mask=content,
        update_cap=args.update_cap,
        inner_steps=args.inner_steps,
        latent_step=args.latent_step,
    )
    result = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
    report(image, result, content)
    tag = "guided" if args.guidance else "plain"
    output = args.output or os.path.join(PROJECT, "runs", f"{args.model}_002_{tag}.png")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    cv2.imwrite(output, result)
    cv2.imwrite(os.path.join(os.path.dirname(output), f"{args.model}_002_input.png"), image)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
