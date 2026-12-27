import cv2
import numpy as np

from drag_utils import preprocessing_utils as pre_util


def resize_pair(image, mask, max_side=512):
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    new_h = max(16, int(round(height * scale)) // 16 * 16)
    new_w = max(16, int(round(width * scale)) // 16 * 16)
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return image, mask


def content_regions(mask):
    content = np.zeros(mask.shape[:2], np.uint8)
    content[mask >= 250] = 1
    handle = np.zeros_like(content)
    handle[1:-1, 1:-1] = content[1:-1, 1:-1]
    target = np.ones_like(content)
    return content, handle, target


def pixel_point_pairs(image, mask):
    content, handle, target = content_regions(mask)
    _, source, target_pts = pre_util.preview_out_image_m(
        image.copy(), [handle, target]
    )
    if source is None or target_pts is None or len(source) == 0:
        raise RuntimeError("point pairing returned no points")
    return content, source, target_pts
