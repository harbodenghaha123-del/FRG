import torch
import torch.nn.functional as F


def consistency_loss(bank):
    from drag_utils.attntools.guidance_functions import consistency_keep

    height, width = bank.grid
    return consistency_keep(
        bank,
        bank.indices,
        appearance_weight=0.5,
        shape_weight=1.0,
        size_weight=1.0,
        ori_feats=bank.features["ori"],
        edit_feats=bank.features["edit"],
        h=height,
        w=width,
    )


def content_region_loss(bank, token_mask):
    """Spatial L1 on content tokens only.

    The original consistency_keep averages a min-max normalized map, so a
    spatial mismatch can still have a near-zero mean. DragDiffusion and
    DiffEditor instead match features inside the region that should stay put.
    """
    mask = token_mask.reshape(-1).to(dtype=torch.float32)
    if int(mask.numel()) != bank.grid[0] * bank.grid[1]:
        raise RuntimeError(
            f"content token mask {tuple(mask.shape)} does not match grid {bank.grid}"
        )
    attn_terms = []
    for place in ("down", "mid", "up"):
        ori_maps = bank.maps("ori")[place]
        edit_maps = bank.maps("edit")[place]
        for ori_map, edit_map in zip(ori_maps, edit_maps):
            ori = ori_map.chunk(2, dim=0)[1].detach()
            edit = edit_map.chunk(2, dim=0)[1]
            spatial = (edit - ori).abs().mean(dim=(0, 2))
            mask = mask.to(spatial.device)
            attn_terms.append((spatial * mask).sum() / mask.sum().clamp(min=1))
    if not attn_terms:
        raise RuntimeError("no attention maps were recorded")
    attn_loss = torch.stack(attn_terms).mean()

    ori_feat = bank.features["ori"].detach()
    edit_feat = bank.features["edit"]
    ori_unit = ori_feat / ori_feat.norm(dim=1, keepdim=True).clamp(min=1e-6)
    edit_unit = edit_feat / edit_feat.norm(dim=1, keepdim=True).clamp(min=1e-6)
    feat_map = (edit_unit - ori_unit).abs().mean(dim=1)[0].reshape(-1)
    feat_loss = (feat_map * mask.to(feat_map.device)).sum() / mask.sum().clamp(min=1)
    return attn_loss + 0.5 * feat_loss


def resize_mask(mask, size, device):
    tensor = torch.as_tensor(mask, dtype=torch.float32, device=device)[None, None]
    resized = F.interpolate(tensor, size=size, mode="nearest")
    return resized > 0.5
