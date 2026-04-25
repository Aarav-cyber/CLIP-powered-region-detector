import torch

def compute_iou(box_a, box_b):
    """Compute IoU between two boxes: (x,y,w,h) format."""
    x_a, y_a, w_a, h_a = box_a
    x_b, y_b, w_b, h_b = box_b
    
    x1 = max(x_a, x_b)
    y1 = max(y_a, y_b)
    x2 = min(x_a + w_a, x_b + w_b)
    y2 = min(y_a + h_a, y_b + h_b)
    
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = w_a * h_a
    area_b = w_b * h_b
    union = area_a + area_b - inter
    
    return inter / union if union > 0 else 0.0

def average_precision(retrieved_boxes, ground_truth, iou_thresh=0.5):
    """Compute AP for a single query."""
    if not retrieved_boxes:
        return 0.0
    
    correct = 0
    precisions = []
    for i, box in enumerate(retrieved_boxes):
        # Check if box matches any unmatched GT
        matched = False
        for gt in ground_truth:
            if compute_iou(box, gt) >= iou_thresh:
                matched = True
                break
        
        if matched:
            correct += 1
        
        precisions.append(correct / (i + 1))
    
    return sum(precisions) / len(precisions) if precisions else 0.0