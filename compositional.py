import torch
from typing import List

def normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)

def compose_embeddings(embs: List[torch.Tensor], weights: List[float] = None) -> torch.Tensor:
    if weights is None:
        weights = [1.0] * len(embs)
    out = sum(w * e for w, e in zip(weights, embs))
    return normalize(out)

def score_regions_with_composed(region_embs: torch.Tensor, composed: torch.Tensor):
    # region_embs: (N,D), composed: (D,)
    sims = (region_embs @ composed.unsqueeze(-1)).squeeze(-1)
    vals, idxs = sims.topk(min(10, sims.size(0)))
    return vals.tolist(), idxs.tolist()

# Example demo function (needs CLIPEncoder + pipeline integration)
def demo_composition(clip_encoder, image_path: str, prompt_a: str, prompt_b: str):
    text_embs = clip_encoder.encode_texts([prompt_a, prompt_b])  # (2,D)
    composed = compose_embeddings([text_embs[0], text_embs[1]])
    # To score regions you need region embeddings: one way is to run pipeline up to encoding step.
    # If you modify pipeline to return image embeddings per proposal, pass them here and call score_regions_with_composed().
    return composed