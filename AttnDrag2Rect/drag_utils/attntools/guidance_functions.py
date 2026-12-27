import torch
from torch import tensor
from einops import rearrange
from .functions import normalize
import numpy as np
import fastcore.all as fc
import math
import torch.nn.functional as F
from sklearn.decomposition import PCA
import torchvision.transforms as T
from PIL import Image
import os

# the calculation of character or attribute
def threshold_attention(attn, s=10):
    norm_attn = s * (normalize(attn) - 0.5)
    return normalize(norm_attn.sigmoid())

def get_shape(attn, s=20): 
    return threshold_attention(attn, s)

def get_size(attn): 
    return 1/attn.shape[-2] * threshold_attention(attn).sum((0,1)).mean()

import math

def infer_hw_from_original_size(x, h0=None, w0=None):
    """
    x: token feature, x.shape[-2] = N = H * W
    h0, w0: original image size
    """
    N = x.shape[-2]
    # Case 1: 用户提供了原图尺寸
    if h0 is not None or w0 is not None:
        if h0 is None or w0 is None:
            raise ValueError("Must provide both h0 and w0 (original image size).")
        ratio = (h0 * w0) / N
        k = math.sqrt(ratio)
        #if not k.is_integer():
        #    print(
        #        f"downsample ratio: (h0*w0)/N = {ratio}, "
        #        "cannot infer integer downsampling factor."
        #    )
        k = int(k)
        h = h0 // k
        w = w0 // k

        if h * w != N:
            raise ValueError("Inferred (h, w) inconsistent with token count.")
        return h, w, k

    # Case 2: fallback（legacy square）
    h = int(math.sqrt(N))
    if h * h != N:
        raise ValueError(
            f"Token count {N} is not a perfect square; "
            "cannot infer spatial size without original resolution."
        )
    return h, h, None


def get_centroid(attn, h=None, w=None):
    if not len(attn.shape) == 3: attn = attn[:,:,None]
    #h = w = int(tensor(attn.shape[-2]).sqrt().item())
    h, w, _ = infer_hw_from_original_size(attn, h, w)
    hs = torch.arange(h).view(-1, 1, 1).to(attn.device)
    ws = torch.arange(w).view(1, -1, 1).to(attn.device)
    attn = rearrange(attn.mean(0), '(h w) d -> h w d', h=h)
    weighted_w = torch.sum(ws * attn, dim=[0,1])
    weighted_h = torch.sum(hs * attn, dim=[0,1])
    return torch.stack([weighted_w, weighted_h]) / attn.sum((0,1))

def get_appearance(attn, feats, h=None, w=None):
    if not len(attn.shape) == 3: attn = attn[:,:,None]
    #h = w = int(tensor(attn.shape[-2]).sqrt().item())
    h, w, _ = infer_hw_from_original_size(attn, h, w)
    shape = get_shape(attn).detach().mean(0).view(h,w,attn.shape[-1])
    feats = feats.mean((0,1))[:,:,None]
    return (shape * feats).sum() / shape.sum()

def get_attns(attn_storage):
    if attn_storage is not None:
        origs = attn_storage.maps('ori')
        edits = attn_storage.maps('edit')
    return origs, edits

# get character or attribute from attention layer or resnet layers
def fix_shapes_l1(orig_attns, edit_attns, indices, tau=1):
    shapes = []
    for location in ["mid", "up", "down"]:
        for o in indices:
            deltas = []
            for edit_attn_map_integrated, ori_attn_map_integrated in zip(edit_attns[location], orig_attns[location]):
                edit_attn_map = edit_attn_map_integrated.chunk(2)[1]
                ori_attn_map = ori_attn_map_integrated.chunk(2)[1]
                b, i, _ = edit_attn_map.shape
                H = W = int(np.sqrt(i))
                orig, edit = ori_attn_map[:,:,o], edit_attn_map[:,:,o]
                delta = tau * get_shape(orig) - get_shape(edit)
                deltas.append(delta.mean())
            #import pdb;pdb.set_trace()
            shapes.append(torch.stack(deltas).mean())
    return torch.stack(shapes).mean()

def fix_shapes_l3(orig_attns, edit_attns, indices, tau=fc.noop):
    shapes = []
    for location in ["mid", "up", "down"]:
        for o in indices:
            deltas = []
            for edit_attn_map_integrated, ori_attn_map_integrated in zip(edit_attns[location], orig_attns[location]):
                edit_attn_map = edit_attn_map_integrated.chunk(2)[1]
                ori_attn_map = ori_attn_map_integrated.chunk(2)[1]
                orig, edit = ori_attn_map[:,:,o], edit_attn_map[:,:,o]
                if len(orig.shape) < 3: orig, edit = orig[...,None], edit[...,None]
                t = orig + (orig.max())
                delta = (get_shape((orig + t).clip(min=0))) - get_shape(edit)
                deltas.append(delta.mean())
            shapes.append(torch.stack(deltas).mean())
    return torch.stack(shapes).mean()

def fix_appearances(orig_attns, ori_feats, edit_attns, edit_feats, indices, h=None, w=None):
    appearances = []
    for o in indices:
        orig = torch.stack([a.chunk(2)[1][:,:,o] for a in edit_attns['up'][-3:]]).mean(0)
        edit = torch.stack([b.chunk(2)[1][:,:,o] for b in orig_attns['up'][-3:]]).mean(0)
        appearances.append((get_appearance(orig, ori_feats, h, w) - get_appearance(edit, edit_feats, h, w)).pow(2).mean())
    return torch.stack(appearances).mean()

def fix_sizes(orig_attns, edit_attns, indices, tau=1):
    sizes = []
    for location in ["mid", "up", "down"]:
        for o in indices:
            for edit_attn_map_integrated, ori_attn_map_integrated in zip(edit_attns[location], orig_attns[location]):
                edit_attn_map = edit_attn_map_integrated.chunk(2)[1]
                ori_attn_map = ori_attn_map_integrated.chunk(2)[1]
                orig, edit = ori_attn_map[:,:,o], edit_attn_map[:,:,o]
                sizes.append((tau*get_size(orig) - get_size(edit)).abs())
    #import pdb;pdb.set_trace()
    return torch.stack(sizes).mean()

def position_deltas(orig_attns, edit_attns, indices, target_centroid=None):
    positions = []
    for location in ["mid", "up", "down"]:
        for o in indices:
            for edit_attn_map_integrated, ori_attn_map_integrated in zip(edit_attns[location], orig_attns[location]):
                edit_attn_map = edit_attn_map_integrated.chunk(2)[1]
                ori_attn_map = ori_attn_map_integrated.chunk(2)[1]
                orig, edit = ori_attn_map[:,:,o], edit_attn_map[:,:,o]
                target = tensor(target_centroid) if target_centroid is not None else get_centroid(orig)
                positions.append(target.to(orig.device) - get_centroid(edit))
    return torch.stack(positions).mean()

# guidance functions
def consistency_keep(attn_storage, indices, appearance_weight=0.5, shape_weight=1, size_weight=1, ori_feats=None, edit_feats=None,h=None, w=None, **kwargs):
    origs, edits = get_attns(attn_storage)
    #import pdb;pdb.set_trace()
    shape_term = shape_weight * fix_shapes_l1(origs, edits, indices)
    appearance_term = appearance_weight * fix_appearances(origs, ori_feats, edits, edit_feats, indices, h, w)
    #size_term = size_weight * fix_sizes(origs, edits, indices)
    return shape_term + appearance_term #+ size_term

def edit_layout(attn_storage, indices, appearance_weight=0.5, ori_feats=None, edit_feats=None, **kwargs):
    origs, edits = get_attns(attn_storage)
    return appearance_weight * fix_appearances(origs, ori_feats, edits, edit_feats, indices, **kwargs)

def edit_appearance(attn_storage, indices, shape_weight=1, **kwargs):
    """
    (Pdb) indices
    tensor([ 4,  5,  6,  1,  8,  9, 10])
    (Pdb) len(indices)
    7
    """
    origs, edits = get_attns(attn_storage)
    return shape_weight * fix_shapes_l1(origs, edits, indices)

def resize_object_by_size(attn_storage, indices, relative_size=2, shape_weight=1, size_weight=1, appearance_weight=0.1, ori_feats=None, edit_feats=None, **kwargs):
    origs, edits = get_attns(attn_storage)
    if len(indices) > 1:
        obj_idx, other_idx = indices
        indices = torch.cat([obj_idx, other_idx])
    shape_term = shape_weight * fix_shapes_l1(origs, edits, indices)
    appearance_term = appearance_weight * fix_appearances(origs, ori_feats, edits, edit_feats, indices)
    size_term = size_weight * fix_sizes(origs, edits, indices, tau=relative_size)
    return shape_term + appearance_term + size_term

def fix_appearances_by_feature(ori_feats, edit_feats, indices):
    appearances = []
    for o in indices: appearances.append((ori_feats - edit_feats).pow(2).mean())
    return torch.stack(appearances).mean()

def edit_layout_by_feature(attn_storage, indices, appearance_weight=0.5, ori_feats=None, edit_feats=None, **kwargs):
    return appearance_weight * fix_appearances_by_feature(ori_feats, edit_feats, indices)