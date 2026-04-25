import cv2
import torch
from PIL import Image
from typing import List
from pathlib import Path
from PIL import ImageDraw

# imports from your modules
from selective_search import get_region_proposals_bgr
from clip_encoder import CLIPEncoder
from nms import apply_nms
from visualization import draw_detections


def crop_bgr_to_pil(img_bgr, bbox):
    x, y, w, h = bbox
    crop = img_bgr[y:y+h, x:x+w]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb)


def run_on_image(image_path: str,
                 text_prompts: List[str],
                 clip_model: CLIPEncoder,
                 max_proposals=150,
                 batch_size=16,
                 score_thresh=0.25,
                 top_k=1,
                 iou_thresh=0.4):
    """Run proposal -> CLIP -> score -> NMS -> visualize pipeline on a single image.

    Returns a list of detections: [((x,y,w,h), label, score), ...]
    """
    # 1) Read image and check
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # 2) Proposals
    proposals = get_region_proposals_bgr(img_bgr, max_proposals=max_proposals)
    if not proposals:
        return []

    # 3) Prepare device and text embeddings
    device = getattr(clip_model, "device", torch.device("cpu"))
    text_emb = clip_model.encode_texts(text_prompts).to(device)

    # 4) Crop & batch encode, track best score + label per proposal
    all_scores = []
    all_boxes = []
    all_labels = []
    crops = []
    idxs = []
    for i, bbox in enumerate(proposals):
        x, y, w, h = bbox

        # Skip invalid regions
        if w <= 0 or h <= 0:
            continue

        crop = img_bgr[y:y+h, x:x+w]

        # Skip empty crops
        if crop is None or crop.size == 0:
            continue

        # Skip too small regions
        if w < 20 or h < 20:
            continue

        pil = crop_bgr_to_pil(img_bgr, bbox)

        crops.append(pil)
        idxs.append(i)

        # Batch processing
        if len(crops) == batch_size or i == len(proposals) - 1:

            if len(crops) == 0:
                continue

            img_embs = clip_model.encode_images(crops)

            if img_embs is None:
                continue

            if getattr(img_embs, 'device', None) is not None and img_embs.device != device:
                img_embs = img_embs.to(device)

            sims = (img_embs @ text_emb.T).cpu()
            top_vals, top_idxs = sims.max(dim=1)

            for j in range(sims.size(0)):
                all_scores.append(float(top_vals[j].item()))
                all_labels.append(int(top_idxs[j].item()))
                all_boxes.append(proposals[idxs[j]])

            crops = []
            idxs = []

    # 5) Filter by score threshold and prepare for NMS
    boxes_keep = []
    scores_keep = []
    labels_keep = []
    for (x, y, w, h), score, lab in zip(all_boxes, all_scores, all_labels):
        if score >= score_thresh:
            boxes_keep.append([x, y, x + w, y + h])
            scores_keep.append(score)
            labels_keep.append(lab)

    if not boxes_keep:
        return []

    boxes_t = torch.tensor(boxes_keep, dtype=torch.float32)
    scores_t = torch.tensor(scores_keep, dtype=torch.float32)
    labels_t = torch.tensor(labels_keep, dtype=torch.long)

    # 6) Class-aware NMS
    keep_idx = apply_nms(boxes_t, scores_t, iou_threshold=iou_thresh, labels=labels_t)
    if isinstance(keep_idx, torch.Tensor):
        keep_idx = keep_idx.tolist()

    # 7) Build final detections with labels
    final_dets = []
    for k in keep_idx:
        k = int(k)
        x1, y1, x2, y2 = boxes_t[k].tolist()
        w, h = int(x2 - x1), int(y2 - y1)
        score = float(scores_t[k].item())
        label_idx = labels_keep[k] if k < len(labels_keep) else -1
        label = text_prompts[label_idx] if 0 <= label_idx < len(text_prompts) else str(label_idx)
        final_dets.append(((int(x1), int(y1), int(w), int(h)), label, score))

    # 8) Visualization
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    _ = draw_detections(pil, final_dets, out_path=None)
    return final_dets


def run_compositional_query(image_path: str,
                            concept_a: str,
                            concept_b: str,
                            clip_model: CLIPEncoder,
                            operation="add",
                            max_proposals=150,
                            top_k=5):
    """Retrieve regions matching composed concepts (e.g., 'dog + beach')."""
    import torch
    from compositional import compose_embeddings, score_regions_with_composed
    
    img_bgr = cv2.imread(image_path)
    proposals = get_region_proposals_bgr(img_bgr, max_proposals=max_proposals)
    
    # Encode concepts
    text_embs = clip_model.encode_texts([concept_a, concept_b])
    composed = compose_embeddings([text_embs[0], text_embs[1]])
    
    # Encode all regions (flatten per-region embeddings) with safety checks
    region_embs = []
    for bbox in proposals:
        x, y, w, h = bbox

        # Skip invalid regions
        if w <= 0 or h <= 0:
            continue

        crop = img_bgr[y:y+h, x:x+w]

        # Skip empty crops
        if crop is None or crop.size == 0:
            continue

        # Skip too small regions
        if w < 20 or h < 20:
            continue

        pil = crop_bgr_to_pil(img_bgr, bbox)

        emb = clip_model.encode_images([pil])
        if emb is None:
            continue

        # emb shape expected (1, D) for single image batch; take [0] to flatten
        region_embs.append(emb[0])

    # Safety: no region embeddings
    if len(region_embs) == 0:
        return []

    region_embs = torch.stack(region_embs, dim=0)  # (N, D)
    scores, indices = score_regions_with_composed(region_embs, composed)
    
    # Build detections
    detections = []
    for idx in indices[:top_k]:
        bbox = proposals[idx]
        score = scores[idx]
        detections.append((bbox, f"{concept_a}+{concept_b}", score))
    
    # Visualize
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw_detections(pil, detections, out_path=f"data/results/{concept_a}_{concept_b}.png")
    return detections

def make_synthetic(path: Path):
    img = Image.new("RGB", (800, 600), "#87CEEB")  # Sky
    draw = ImageDraw.Draw(img)
    
    # Street (gray)
    draw.rectangle([0, 400, 800, 600], fill="#696969")
    
    # Sun (yellow circle)
    draw.ellipse([650, 50, 750, 150], fill="#FFD700")
    
    # Tree (brown trunk + green leaves)
    draw.rectangle([100, 250, 140, 400], fill="#8B4513")
    draw.ellipse([60, 150, 180, 300], fill="#228B22")
    
    # Car (red body + dark wheels)
    draw.rectangle([300, 420, 500, 500], fill="#DC143C")
    draw.ellipse([320, 480, 370, 530], fill="#2F4F4F")
    draw.ellipse([430, 480, 480, 530], fill="#2F4F4F")
    
    # House (beige walls + red roof + blue window)
    draw.rectangle([550, 200, 750, 400], fill="#F5F5DC")
    draw.polygon([(550, 200), (650, 100), (750, 200)], fill="#8B0000")
    draw.rectangle([630, 280, 670, 350], fill="#4169E1")
    
    # Dog (brown)
    draw.ellipse([50, 450, 120, 510], fill="#D2691E")
    draw.ellipse([20, 430, 70, 480], fill="#D2691E")
    
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path