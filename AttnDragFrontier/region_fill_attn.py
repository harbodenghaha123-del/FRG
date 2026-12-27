import os
import cv2
import argparse
import datetime
import numpy as np
import drag_utils.preprocessing_utils as pre_util
import drag_utils.auto_sequencedrag_redoing_withattn as adsria

from time import time
from drag_utils.drag import lora_model_interfence, load_model_interfence
from drag_utils.attntools import *

def get_redistribution_ht_region_mask(mask_path):

    content_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    content_mask[np.where(content_mask < 250)] = 0.0

    content_mask[np.where(content_mask >= 250)] = 1.0

    handle_region = np.zeros(content_mask.shape, np.uint8)

    target_region = np.ones(content_mask.shape, np.uint8)

    height, width = content_mask.shape

    for i in range(1, width - 1):

        for j in range(1, height - 1):

            if content_mask[j, i] != 0.0:

                handle_region[j, i] = 1.0

    return handle_region, target_region

def auto_match_fill(original_image_path, mask_path, filename):
    adsria.load_model_interfence()
    # lora_model_interfence(image_path=original_image_path, mask_path=mask_path)
    original_image = cv2.imread(original_image_path)

    handle_region, target_region = get_redistribution_ht_region_mask(mask_path)
    masked_image = pre_util.mask_image(original_image.copy(), handle_region)
    pre_util.draw_mask_border(masked_image, handle_region)
    masked_image = pre_util.mask_image(masked_image, target_region, color=[0, 0, 255])
    pre_util.draw_mask_border(masked_image, target_region)
    preview_image, src_points, trg_points = pre_util.preview_out_image_m(image=original_image.copy(),
                                                                         selected_masks=[handle_region, target_region])
    #import pdb;pdb.set_trace()
    source=src_points // 8
    target=trg_points // 8
    
    #source=None
    #target=None
    
    content_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    h, w, _ = original_image.shape
    """
    if h < w and w > 512:
        new_w = 512
        new_h = int(h * 512 / w)
        original_image = cv2.resize(original_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        content_mask= cv2.resize(content_mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    elif h >= w and h > 512:
        new_h = 512
        new_w = int(w * 512 / h)
        original_image = cv2.resize(original_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        content_mask= cv2.resize(content_mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
    """
    new_h, new_w = h, w
    content_mask[np.where(content_mask < 250)] = 0.0
    content_mask[np.where(content_mask >= 250)] = 1.0
    h, new_h=new_h, h
    w, new_w=new_w, w
    keep_guidance = partial(consistency_keep, appearance_weight=0.5, shape_weight=1, size_weight=1, h=h, w=w)
    #ori_image, prompt, ori_prompt, mask, guidance_func, max_guidance_iter_per_step, g_weights, feature_layer, objects, obj_to_edit = drag_data.values()
    drag_data = {
        'ori_image': original_image,
        'prompt': "A photo of a scene.",
        'ori_prompt': None,
        'mask': content_mask,
        'guidance_func': keep_guidance,
        'max_guidance_iter_per_step': 1,
        'g_weights': 300,
        'feature_layer': None,
        'objects': None,
        'obj_to_edit': None#检查一下如果objects和obj_to_edit为空indices返回值
    }
    
    #A*B=(A IN B Style) backward
    start_time = time()
    result_image = adsria.auto_drag(drag_data=drag_data, steps=40, start_t=0.4, end_t=0.3, noise_scale=0.6, seed=42, source=source, target=target)
    end_time = time()  # 计时结束点
    print('图像修复结束')
    print(f"修复时间: {end_time - start_time}秒")
    #result_image = cv2.resize(result_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(filename, result_image)
    return end_time - start_time


if __name__ == '__main__':
    times_list=[]
    for filename in os.listdir(r"/root/autodl-tmp/Flickr1024/r1/input2"):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        image_path = os.path.join(r"/root/autodl-tmp/Flickr1024/r1/input2", filename)
        mask_path = os.path.join(r"/root/autodl-tmp/Flickr1024/r1/mask2", filename)
        output_path = os.path.join(r"/root/autodl-tmp/AttnDrag2Rect/resultoutput_withoutCSM", filename)
        pic_path = image_path
        mask_path = mask_path
        file_name = output_path
        runtime=auto_match_fill(pic_path, mask_path, file_name)
        times_list.append(runtime)
    print(times_list)
    times_array = np.array(times_list)
    print(times_array.mean())
    