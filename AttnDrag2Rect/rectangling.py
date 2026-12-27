import os
import cv2
import argparse
import datetime
import numpy as np
import utils.drag as drag
import utils.drag1 as drag1

def rectangling_fill(original_image_path, mask_path, file_name):
    original_image = cv2.imread(original_image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask[mask <= 250] = 0
    mask[mask > 250] = 1
    drag.load_model_interfence()
    #drag.lora_model_interfence(image_path = original_image_path, mask_path = mask_path)

    #prompt in that case of pipe and task is useless
    #result_image = drag.criminis_reconstruct(ori_image=original_image, mask=mask, prompt="",
    #                                    start_t=0.5, end_t=0.2, steps=80, save_path='output/save', seed=42)
    result_image = drag.patchmatch_reconstruct(ori_image=original_image, mask=mask, prompt="",
                                        start_t=0.5, end_t=0.2, steps=80, save_path='output/save', seed=42)
    if not os.path.exists('output/original') :
        os.makedirs('output/original', exist_ok=True)
        os.makedirs('output/result', exist_ok=True)
    cv2.imwrite(os.path.join('output/original', file_name), original_image)
    cv2.imwrite(os.path.join('output/result', file_name), result_image)

if __name__ == '__main__':
    # CP then encode
    parser = argparse.ArgumentParser(description="Simple example of a pipeline script.")
    parser.add_argument(
        "--pic_path",
        type=str,
        required=True,
        help="picture path",
    )
    parser.add_argument(
        "--mask_path",
        type=str,
        required=True,
        help="path of mask of stitched picture",
    )
    parser.add_argument(
        "--file_name",
        type=str,
        required=True,
        help="path of output",
    )
    args = parser.parse_args()
    pic_path = args.pic_path
    mask_path = args.mask_path
    file_name = args.file_name
    rectangling_fill(pic_path, mask_path, file_name)
