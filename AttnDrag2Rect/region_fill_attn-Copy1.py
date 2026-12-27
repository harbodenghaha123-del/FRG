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

def auto_match_fill(original_image_path, mask_path, filename):
    adsria.load_model_interfence()
    # lora_model_interfence(image_path=original_image_path, mask_path=mask_path)
    original_image = cv2.imread(original_image_path)
    keep_guidance = partial(consistency_keep, appearance_weight=0.5, shape_weight=1, size_weight=1,)
    content_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    content_mask[np.where(content_mask < 250)] = 0.0
    content_mask[np.where(content_mask >= 250)] = 1.0
    #ori_image, prompt, ori_prompt, mask, guidance_func, max_guidance_iter_per_step, g_weights, feature_layer, objects, obj_to_edit = drag_data.values()
    drag_data = {
        'ori_image': original_image,
        'prompt': "A photo of a scene.",
        'ori_prompt': None,
        'mask': content_mask,
        'guidance_func': keep_guidance,
        'max_guidance_iter_per_step': 1,
        'g_weights': 7500,
        'feature_layer': None,
        'objects': None,
        'obj_to_edit': None#检查一下如果objects和obj_to_edit为空indices返回值
    }
    
    #A*B=(A IN B Style) backward
    start_time = time()
    result_image = adsria.auto_drag(drag_data=drag_data, steps=40, start_t=0.5, end_t=0.3, noise_scale=0.6, seed=42)
    end_time = time()  # 计时结束点
    print('图像修复结束')
    print(f"修复时间: {end_time - start_time}秒")
    os.makedirs('output_redoing(AINBStyle)_attn/retribution/return', exist_ok=True)
    cv2.imwrite(os.path.join('output_redoing(AINBStyle)_attn/retribution/return', filename), result_image)
    return end_time - start_time


if __name__ == '__main__':
    times_list=[]
    for filename in os.listdir(r"/root/autodl-tmp/DIR-D/testing/i18"):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        image_path = os.path.join(r"/root/autodl-tmp/DIR-D/testing/i18", filename)
        mask_path = os.path.join(r"/root/autodl-tmp/DIR-D/testing/m18", filename)
        output_path = os.path.join(r"/root/autodl-tmp/Drag2Rectangling/output_time", filename)
        pic_path = image_path
        mask_path = mask_path
        file_name = output_path
        runtime=auto_match_fill(pic_path, mask_path, file_name)
        times_list.append(runtime)
    print(times_list)
    times_array = np.array(times_list)
    print(times_array.mean())
    