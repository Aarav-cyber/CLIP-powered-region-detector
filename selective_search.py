import cv2

def get_region_proposals_bgr(img_bgr, max_proposals=200, min_size=50):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img_bgr)
    ss.switchToSelectiveSearchQuality()
    rects = ss.process()
    
    proposals = []
    seen = set()
    h, w = img_bgr.shape[:2]
    
    for (x, y, rw, rh) in rects:
        if rw < min_size or rh < min_size:
            continue
        if rw > 0.8 * w or rh > 0.8 * h:
            continue
        
        # Deduplicate: round to nearest 10 pixels
        key = (x // 10, y // 10, rw // 10, rh // 10)
        if key in seen:
            continue
        seen.add(key)
        
        proposals.append((x, y, rw, rh))
        if len(proposals) >= max_proposals:
            break
    
    return proposals