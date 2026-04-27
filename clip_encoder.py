from transformers import CLIPModel, CLIPProcessor
import torch


class CLIPEncoder:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    # ✅ FIXED: use get_text_features
    def encode_texts(self, texts):
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            
        if not isinstance(text_features, torch.Tensor):
            if hasattr(text_features, "text_embeds"):
                text_features = text_features.text_embeds
            elif hasattr(text_features, "pooler_output"):
                text_features = text_features.pooler_output
            else:
                text_features = text_features[0]

        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    # ✅ FIXED: use get_image_features + safety checks
    def encode_images(self, pil_images):
        if pil_images is None or len(pil_images) == 0:
            return None

        # Filter invalid images
        valid_images = []
        for im in pil_images:
            if im is None:
                continue
            try:
                w, h = im.size
                if w > 0 and h > 0:
                    valid_images.append(im)
            except:
                continue

        if len(valid_images) == 0:
            return None

        try:
            inputs = self.processor(images=valid_images, return_tensors="pt")
        except:
            return None

        if "pixel_values" not in inputs or inputs["pixel_values"] is None:
            return None

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            
        if not isinstance(image_features, torch.Tensor):
            if hasattr(image_features, "image_embeds"):
                image_features = image_features.image_embeds
            elif hasattr(image_features, "pooler_output"):
                image_features = image_features.pooler_output
            else:
                image_features = image_features[0]

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features