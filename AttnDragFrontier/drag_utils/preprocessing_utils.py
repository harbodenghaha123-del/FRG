import datetime
import os
import cv2
import numpy as np
import torch

# 1. Common utils
def get_W_H(max_length, aspect_ratio):
    height = int(max_length / aspect_ratio) if aspect_ratio >= 1 else max_length
    width = max_length if aspect_ratio >= 1 else int(max_length * aspect_ratio)
    height = int(height / 8) * 8
    width = int(width / 8) * 8
    return width, height

def draw_mask_border(image, mask):
    """Find the contours of shapes in the mask and draw them on the image."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (255, 255, 255), 2)

def mask_image(image, mask, color=[255,0,0], alpha=0.3):
    """Apply a binary mask to an image, highlighting the masked regions with a specified color and transparency."""
    out = image.copy()
    out[mask == 1] = color
    out = cv2.addWeighted(out, alpha, image, 1-alpha, 0, out)
    return out
    
@torch.no_grad()
def run_process(original_image, mask, preview_image, src_points, trg_points, prompt, start_t, end_t, steps, noise_scale, data_path, seed):
    from .drag import drag
    mask = np.ones_like(mask)
    if src_points is None or len(src_points) == 0:
        return original_image
    drag_data = {
        'ori_image' : original_image, 
        'preview' : preview_image, 
        'prompt' : prompt, 
        'mask' : mask, 
        'source' : src_points, 
        'target' : trg_points
    }
    return drag(drag_data=drag_data, steps=steps, start_t=start_t, end_t=end_t, noise_scale=noise_scale, seed=seed, save_path=data_path)

# 2. region pairs utils
def draw_input_image_m(image, selected_masks):
    """Draw an image reflecting user's intentions."""
    for i, mask in enumerate(selected_masks):
        color = [255, 0, 0] if i % 2 == 0 else [0, 0, 255]
        image = mask_image(image, mask, color=color, alpha=0.3)
        draw_mask_border(image, mask)
    return image

#vertical way and row by row scaling
#added 10 28
@torch.no_grad()
def region_pair_to_pts_vertical(src_region, trg_region, scale=1):
    def mask_min_max(tensor, mask, dim=None):
        # Apply the mask by using a very small or very large number for min/max respectively
        masked_tensor = torch.where(mask, tensor, torch.inf)
        masked_min = torch.min(masked_tensor, dim=dim)[0] if dim is not None else torch.min(masked_tensor)
        masked_tensor = torch.where(mask, tensor, -torch.inf)
        masked_max = torch.max(masked_tensor, dim=dim)[0] if dim is not None else torch.max(masked_tensor)
        return masked_min, masked_max
    src_region = cv2.resize(src_region, (int(src_region.shape[1]*scale), int(src_region.shape[0]*scale))).T
    trg_region = cv2.resize(trg_region, (int(trg_region.shape[1]*scale), int(trg_region.shape[0]*scale))).T
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    src_region = torch.from_numpy(src_region).to(device).bool()
    trg_region = torch.from_numpy(trg_region).to(device).bool()
    h, w = src_region.shape
    src_grid = trg_grid = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij'), dim=-1).to(device).float()
    trg_pts = trg_grid[torch.where(trg_region)]
    src_x_min, src_x_max = mask_min_max(src_grid[:, :, 1], mask=src_region)
    trg_x_min, trg_x_max = mask_min_max(trg_grid[:, :, 1], mask=trg_region)
    scale_x = (src_x_max - src_x_min) / (trg_x_max - trg_x_min).clamp(min=1e-4)
    trg_grid[:, :, 1] = ((trg_grid[:, :, 1] - trg_x_min) * scale_x + src_x_min)
    trg_grid[:, :, 1] = torch.where(trg_region, trg_grid[:, :, 1], 0)
    src_y_min, src_y_max = mask_min_max(src_grid[:, :, 0], mask=src_region, dim=0)
    trg_y_min, trg_y_max = mask_min_max(trg_grid[:, :, 0], mask=trg_region, dim=0)
    src_y_min, src_y_max = src_y_min[trg_grid[:, :, 1].int()], src_y_max[trg_grid[:, :, 1].int()]
    scale_y = (src_y_max - src_y_min) / (trg_y_max - trg_y_min).clamp(min=1e-4)
    trg_grid[:, :, 0] = ((trg_grid[:, :, 0] - trg_y_min) * scale_y + src_y_min)
    warp_trg_pts = trg_grid[torch.where(trg_region)]
    return warp_trg_pts[:, [0, 1]].int(), trg_pts[:, [0, 1]].int()
    
@torch.no_grad()
def region_pair_to_pts_horizon(src_region, trg_region, scale=1):
    def mask_min_max(tensor, mask, dim=None):
        # Apply the mask by using a very small or very large number for min/max respectively
        masked_tensor = torch.where(mask, tensor, torch.inf)
        masked_min = torch.min(masked_tensor, dim=dim)[0] if dim is not None else torch.min(masked_tensor)
        masked_tensor = torch.where(mask, tensor, -torch.inf)
        masked_max = torch.max(masked_tensor, dim=dim)[0] if dim is not None else torch.max(masked_tensor)
        return masked_min, masked_max
    src_region = cv2.resize(src_region, (int(src_region.shape[1]*scale), int(src_region.shape[0]*scale)))
    trg_region = cv2.resize(trg_region, (int(trg_region.shape[1]*scale), int(trg_region.shape[0]*scale)))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    src_region = torch.from_numpy(src_region).to(device).bool()
    trg_region = torch.from_numpy(trg_region).to(device).bool()
    h, w = src_region.shape
    src_grid = trg_grid = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij'), dim=-1).to(device).float()
    trg_pts = trg_grid[torch.where(trg_region)]
    src_x_min, src_x_max = mask_min_max(src_grid[:, :, 1], mask=src_region)
    trg_x_min, trg_x_max = mask_min_max(trg_grid[:, :, 1], mask=trg_region)
    scale_x = (src_x_max - src_x_min) / (trg_x_max - trg_x_min).clamp(min=1e-4)
    trg_grid[:, :, 1] = ((trg_grid[:, :, 1] - trg_x_min) * scale_x + src_x_min)
    trg_grid[:, :, 1] = torch.where(trg_region, trg_grid[:, :, 1], 0)
    src_y_min, src_y_max = mask_min_max(src_grid[:, :, 0], mask=src_region, dim=0)
    trg_y_min, trg_y_max = mask_min_max(trg_grid[:, :, 0], mask=trg_region, dim=0)
    src_y_min, src_y_max = src_y_min[trg_grid[:, :, 1].int()], src_y_max[trg_grid[:, :, 1].int()]
    scale_y = (src_y_max - src_y_min) / (trg_y_max - trg_y_min).clamp(min=1e-4)
    trg_grid[:, :, 0] = ((trg_grid[:, :, 0] - trg_y_min) * scale_y + src_y_min)
    warp_trg_pts = trg_grid[torch.where(trg_region)]
    return warp_trg_pts[:, [1, 0]].int(), trg_pts[:, [1, 0]].int()

#added 10 28 just for visualization
def get_points(img,
               hld_pix,
               trg_pix,
              endname):
    # draw pointss
    hld_pix=hld_pix*2
    trg_pix=trg_pix*2
    height,width,_=img.shape
    img=cv2.resize(img,(2*width,2*height),interpolation=cv2.INTER_LINEAR)
    existed_points=[]
    for idx in range(len(hld_pix)):
        point1=[hld_pix[idx,0].item(),hld_pix[idx,1].item()]
        point2=[trg_pix[idx,0].item(),trg_pix[idx,1].item()]
        cv2.circle(img, tuple(point1), 2, (255, 0, 0), -1)
        cv2.circle(img, tuple(point2), 2, (0, 0, 255), -1)
        points = [tuple(point1),tuple(point2)]
        cv2.arrowedLine(img, points[0], points[1], (0, 0, 0), 1, tipLength=0.1)
        existed_points.append(point1)
        existed_points.append(point2)
    save_prefix = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
    np.savetxt(os.path.join('outputpointed', save_prefix + endname + '_data.txt'),np.array(existed_points),fmt="%d",delimiter='-')
    return img if isinstance(img, np.ndarray) else np.array(img)

def is_edge_pixel(surrounding_array):
    result = np.any(surrounding_array == 0.0)
    return result

def get_edge_pointpairs(src_regions,src_points,trg_points):
    _, height, width=src_regions.shape
    edge_region = np.zeros((height, width))
    no_content_region = np.zeros((height, width))
    for i in range(3, width - 3):
        for j in range(3, height - 3):
            if src_regions[0, j, i] != 0.0 and is_edge_pixel(src_regions[0, j - 3:j + 3, i - 3:i + 3]):
                edge_region[j, i] = 1.0
    for i in range(0, width):
        for j in range(0, height):
            if src_regions[0, j, i] == 0.0:
                no_content_region[j, i] = 1.0
    src_list=[]
    trg_list=[]
    for idx in range(len(src_points)):
        src_idx_ele = [src_points[idx, 0].item(), src_points[idx, 1].item()]
        trg_idx_ele = [trg_points[idx, 0].item(), trg_points[idx, 1].item()]
        if  (edge_region[src_points[idx, 0].item(),src_points[idx, 1].item()] == 1.0 or
                no_content_region[trg_points[idx, 0].item(), trg_points[idx, 1].item()] == 1.0):
            src_list.append(src_idx_ele)
            trg_list.append(trg_idx_ele)
    return src_list,trg_list

#use points-pairs of horizontal region-to-point as base pairs
#use points-pairs of vertical region-to-point as reference pairs
def get_better_point_pairs(image_h, image_w, src_points_horizontal, trg_points_horizontal,
                           src_points_vertical, trg_points_vertical):
    #map initialized by reference pairs to dictionary use trg_points as key
    point_pairs_map = np.ones((image_h, image_w, 2)) * -1
    
    for i in range(len(trg_points_horizontal)):
        src_point = src_points_horizontal[i]
        point_pairs_map[trg_points_horizontal[i][0], trg_points_horizontal[i][1], 0] = src_point[0]
        point_pairs_map[trg_points_horizontal[i][0], trg_points_horizontal[i][1], 1] = src_point[1]
    '''
    for i in range(len(trg_points_vertical)):
        src_point = src_points_vertical[i]
        point_pairs_map[trg_points_vertical[i][0], trg_points_vertical[i][1], 0] = src_point[0]
        point_pairs_map[trg_points_vertical[i][0], trg_points_vertical[i][1], 1] = src_point[1]
    '''
    trg_list=[]
    src_list=[]

    comparing = 0
    exchanging = 0
    for i in range(len(trg_points_vertical)):
        trg_idx_v=trg_points_vertical[i]
        src_idx_v=src_points_vertical[i]
        trg_list.append(trg_idx_v)
        if point_pairs_map[trg_idx_v[0], trg_idx_v[1], 0] != -1 and point_pairs_map[trg_idx_v[0], trg_idx_v[1], 1] != -1 :
            comparing += 1
            src_idx_h = [point_pairs_map[trg_idx_v[0], trg_idx_v[1], 0], point_pairs_map[trg_idx_v[0], trg_idx_v[1], 1]]
            v_dist = abs(trg_idx_v[1] - src_idx_v[1]) + abs(trg_idx_v[0] - src_idx_v[0])
            h_dist = abs(trg_idx_v[1] - src_idx_h[1]) + abs(trg_idx_v[0] - src_idx_h[0])
            if v_dist > h_dist:
                src_list.append(src_idx_h)
                exchanging += 1
            else:
                src_list.append(src_idx_v)
        else:
            src_list.append(src_idx_v)
    '''
    comparing = 0
    exchanging = 0
    for i in range(len(trg_points_horizontal)):
        trg_idx_h = trg_points_horizontal[i]
        src_idx_h = src_points_horizontal[i]
        trg_list.append(trg_idx_h)
        
        if point_pairs_map[trg_idx_h[0], trg_idx_h[1], 0] != -1 and point_pairs_map[trg_idx_h[0], trg_idx_h[1], 1] != -1 :
            comparing += 1
            src_idx_v = [point_pairs_map[trg_idx_h[0], trg_idx_h[1], 0], point_pairs_map[trg_idx_h[0], trg_idx_h[1], 1]]
            v_dist = abs(trg_idx_h[1] - src_idx_h[1]) + abs(trg_idx_h[0] - src_idx_h[0])
            h_dist = abs(trg_idx_h[1] - src_idx_v[1]) + abs(trg_idx_h[0] - src_idx_v[0])
            if v_dist < h_dist:
                src_list.append(src_idx_v)
                exchanging += 1
            else:
                src_list.append(src_idx_h)
        else:
            src_list.append(src_idx_h)
    '''
    print("comparing"+str(comparing))
    print("exchanging"+str(exchanging))
    return trg_list,src_list

"""
-> src_points_h, trg_points_h = map(torch.cat, zip(*[region_pair_to_pts_horizon(src_region, trg_region, scale=1/8) for src_region, trg_region in zip(src_regions, trg_regions)]))
(Pdb) n
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(257)preview_out_image_m()
-> src_idx_h, trg_idx_h = get_edge_pointpairs(np.array(src_regions), src_points_h[:, [1, 0]].cpu().numpy()*8, trg_points_h[:, [1, 0]].cpu().numpy()*8)
(Pdb) n
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(258)preview_out_image_m()
-> trg_list, src_list = get_better_point_pairs(height, width, src_idx_h, trg_idx_h, src_idx_v, trg_idx_v)
(Pdb) n
comparing927
exchanging173
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(261)preview_out_image_m()
-> trg_points = torch.from_numpy(np.array(trg_list)[:, [1, 0]]).to(device).to(dtype)
(Pdb) n
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(262)preview_out_image_m()
-> src_points = torch.from_numpy(np.array(src_list)[:, [1, 0]]).to(device).to(dtype)
(Pdb) n
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(265)preview_out_image_m()
-> pointed_image = get_points(original_source_image, src_points, trg_points,"suo")
(Pdb) n
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(266)preview_out_image_m()
-> save_prefix = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
(Pdb) n
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(267)preview_out_image_m()
-> cv2.imwrite(os.path.join('outputpointed', save_prefix + '_pointed.png'), pointed_image)
(Pdb) n
> /root/autodl-tmp/RectanglingDrag/utils/preprocessing_utils.py(270)preview_out_image_m()
-> return image, src_points, trg_points
(Pdb) src_points
tensor([[   0,    8],
        [   0,    8],
        [   0,   16],
        ...,
        [ 888, 1256],
        [ 888, 1256],
        [ 888, 1264]], device='cuda:0', dtype=torch.int32)
(Pdb) trg_points
tensor([[   0,    0],
        [   0,    8],
        [   0,   16],
        ...,
        [ 888, 1280],
        [ 888, 1288],
        [ 888, 1296]], device='cuda:0', dtype=torch.int32)
(Pdb) 
"""

#handle region target region
def preview_out_image_m(image, selected_masks):
    if len(selected_masks) < 2:
        return image, None, None
    height,width,_=image.shape
    original_source_image = image.copy()
    src_regions = selected_masks[0:-1:2]
    trg_regions = selected_masks[1::2]
    
    src_points_v, trg_points_v = map(torch.cat, zip(*[region_pair_to_pts_vertical(src_region, trg_region) for src_region, trg_region in zip(src_regions, trg_regions)]))
    src_idx_v, trg_idx_v = get_edge_pointpairs(np.array(src_regions), src_points_v[:, [1, 0]].cpu().numpy(), trg_points_v[:, [1, 0]].cpu().numpy())
    src_points_h, trg_points_h = map(torch.cat, zip(*[region_pair_to_pts_horizon(src_region, trg_region) for src_region, trg_region in zip(src_regions, trg_regions)]))
    src_idx_h, trg_idx_h = get_edge_pointpairs(np.array(src_regions), src_points_h[:, [1, 0]].cpu().numpy(), trg_points_h[:, [1, 0]].cpu().numpy())
    trg_list, src_list = get_better_point_pairs(height, width, src_idx_h, trg_idx_h, src_idx_v, trg_idx_v)
    
    trg_idx = np.array(trg_list, dtype=np.int32)
    src_idx = np.array(src_list, dtype=np.int32)

    #import pdb;pdb.set_trace()
    image[tuple(trg_idx.T)] = image[tuple(src_idx.T)]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.int32
    src_points_v, trg_points_v = map(torch.cat, zip(*[region_pair_to_pts_vertical(src_region, trg_region, scale=1/8) for src_region, trg_region in zip(src_regions, trg_regions)]))
    src_idx_v, trg_idx_v = get_edge_pointpairs(np.array(src_regions), src_points_v[:, [1, 0]].cpu().numpy()*8, trg_points_v[:, [1, 0]].cpu().numpy()*8)
    src_points_h, trg_points_h = map(torch.cat, zip(*[region_pair_to_pts_horizon(src_region, trg_region, scale=1/8) for src_region, trg_region in zip(src_regions, trg_regions)]))
    src_idx_h, trg_idx_h = get_edge_pointpairs(np.array(src_regions), src_points_h[:, [1, 0]].cpu().numpy()*8, trg_points_h[:, [1, 0]].cpu().numpy()*8)
    trg_list, src_list = get_better_point_pairs(height, width, src_idx_h, trg_idx_h, src_idx_v, trg_idx_v)

    #import pdb;pdb.set_trace()
    trg_points = torch.from_numpy(np.array(trg_list)[:, [1, 0]]).to(device).to(dtype)
    src_points = torch.from_numpy(np.array(src_list)[:, [1, 0]]).to(device).to(dtype)

    #added 10 25
    #pointed_image = get_points(original_source_image, src_points, trg_points,"suo")
    #save_prefix = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
    #cv2.imwrite(os.path.join('outputpointed', save_prefix + '_pointed.png'), pointed_image)
    
    
    return image, src_points, trg_points