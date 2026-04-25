from transformers import CLIPModel, CLIPProcessor
import torch
from PIL import Image
import numpy as np


class CLIPEncoder:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        # Normalize device to torch.device
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def encode_texts(self, texts):
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
            t = outputs.text_embeds
        t = t / t.norm(dim=-1, keepdim=True)
        return t

    def encode_images(self, pil_images):
        # Filter out invalid images early (None, zero-size)
        valid_images = []
        for im in pil_images:
            if im is None:
                continue
            try:
                sz = getattr(im, "size", None)
                if not sz:
                    continue
                w, h = sz
                if w <= 0 or h <= 0:
                    continue
            except Exception:
                continue
            valid_images.append(im)

        if len(valid_images) == 0:
            return None

        try:
            inputs = self.processor(images=valid_images, return_tensors="pt")
        except Exception:
            return None

        # Safety: ensure processor produced pixel values
        if "pixel_values" not in inputs or inputs.get("pixel_values") is None:
            return None

        # If pixel_values contains None entries, bail out
        pv = inputs.get("pixel_values")
        try:
            # tensor-like check
            _ = getattr(pv, "shape", None)
            if _ is None:
                return None
        except Exception:
            return None

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        try:
            with torch.no_grad():
                outputs = self.model(**inputs)
                imgs = outputs.image_embeds
        except Exception:
            # Defensive: if model fails (e.g., None pixel_values), return None
            return None

        if imgs is None:
            return None

        imgs = imgs / imgs.norm(dim=-1, keepdim=True)
        return imgs