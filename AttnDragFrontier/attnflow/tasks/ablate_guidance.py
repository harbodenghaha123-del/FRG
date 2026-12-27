"""Ablate guidance weight and content-token loss on one Z-Image load."""
import os
import sys
import traceback

import cv2

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

from attnflow.backends.zimage import ZImageBackend
from attnflow.geometry import pixel_point_pairs, resize_pair
from attnflow.loop import run_drag
from attnflow.tasks.rectangle import DEFAULT_IMAGE, DEFAULT_MASK, WEIGHTS, pick_4090, report


CONFIGS = [
    ("keep", 10000.0),
    ("keep", 50000.0),
    ("content", 200.0),
    ("content", 2000.0),
]


def main():
    image = cv2.imread(DEFAULT_IMAGE, cv2.IMREAD_COLOR)
    mask = cv2.imread(DEFAULT_MASK, cv2.IMREAD_GRAYSCALE)
    image, mask = resize_pair(image, mask, 512)
    content, source, target = pixel_point_pairs(image, mask)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    device = pick_4090()
    backend = ZImageBackend(WEIGHTS["zimage"], device)
    out_dir = os.path.join(PROJECT, "runs", "ablation")
    os.makedirs(out_dir, exist_ok=True)
    print(f"image {image.shape[0]}x{image.shape[1]} points {len(source)}", flush=True)

    for mode, weight in CONFIGS:
        name = f"zimage_{mode}_g{int(weight)}.png"
        print(f"\n=== {name} ===", flush=True)
        try:
            result_rgb = run_drag(
                backend,
                rgb,
                source,
                target,
                "A photo of a scene.",
                steps=12,
                start_t=0.4,
                end_t=0.3,
                noise_scale=0.6,
                seed=42,
                guidance=True,
                g_weight=weight,
                loss_mode=mode,
                content_mask=content,
                update_cap=0.0,
            )
            result = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            report(image, result, content)
            path = os.path.join(out_dir, name)
            cv2.imwrite(path, result)
            print(f"wrote {path}", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"FAILED {name}", flush=True)
    print("ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
