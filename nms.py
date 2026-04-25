import torch
from torchvision.ops import nms


def apply_nms(boxes, scores, iou_threshold=0.5, labels=None):
    """Apply NMS. If `labels` is provided, runs class-aware NMS (per-label grouping).

    boxes: Nx4 tensor [x1,y1,x2,y2]
    scores: N tensor
    labels: optional N tensor of ints
    """
    if boxes.numel() == 0:
        return torch.tensor([], dtype=torch.long)

    if labels is None:
        return nms(boxes, scores, iou_threshold)

    keep_all = []
    unique_labels = labels.unique()
    for lab in unique_labels:
        mask = labels == lab
        if mask.sum() == 0:
            continue
        sub_boxes = boxes[mask]
        sub_scores = scores[mask]
        keep = nms(sub_boxes, sub_scores, iou_threshold)
        orig_indices = torch.where(mask)[0]
        keep_all.append(orig_indices[keep])

    if not keep_all:
        return torch.tensor([], dtype=torch.long)

    return torch.cat(keep_all)