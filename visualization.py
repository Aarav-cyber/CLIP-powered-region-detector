from PIL import ImageDraw, ImageFont

def draw_detections(pil_img, detections, out_path=None):
    draw = ImageDraw.Draw(pil_img)
    
    # Color map for different labels
    colors = [
        '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', 
        '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F'
    ]
    
    unique_labels = list(dict.fromkeys([d[1] for d in detections]))  # preserve order, dedupe
    color_map = {label: colors[i % len(colors)] for i, label in enumerate(unique_labels)}
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except:
        font = ImageFont.load_default()
    
    for (x, y, w, h), label, score in detections:
        x2, y2 = x + w, y + h
        color = color_map.get(label, '#FF6B6B')
        
        # Draw box
        draw.rectangle([x, y, x2, y2], outline=color, width=3)
        
        # Draw label with background
        text = f"{label}: {score:.2f}"
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        
        # Label background
        draw.rectangle([x, y - th - 4, x + tw + 8, y], fill=color)
        draw.text((x + 4, y - th - 2), text, fill='white', font=font)
    
    if out_path:
        pil_img.save(out_path)
        print(f"Saved to {out_path}")
    
    return pil_img