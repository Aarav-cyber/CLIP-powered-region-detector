# Region-based CLIP Pipeline

This project implements a simple region-based image understanding pipeline using CLIP embeddings and Selective Search proposals. It is organized as small, composable modules so you can run experiments, add NMS/evaluation, and try compositional queries.

---

**Quick summary**

- Input: image(s) in `data/test_images/`.
- Proposals: Selective Search (OpenCV ximgproc).
- Encoding: CLIP (transformers) encodes each region and text prompts.
- Scoring: cosine similarity between region embeddings and text prompt embeddings.
- Postprocess: class-aware NMS to remove duplicate detections.
- Output: visualized image(s) saved to `data/results/` and detection lists printed.

---

**Requirements**

- Python 3.8+
- See `requirements.txt` for exact packages. Install with:

```bash
pip install -r requirements.txt
```

Notes:

- Use `opencv-contrib-python` (includes `cv2.ximgproc`) not only `opencv-python`.
- If you have a GPU and want faster CLIP, install a CUDA-enabled `torch` build.

---

**Files and responsibilities**

- `main.py` — CLI entrypoint and demo. Creates a synthetic test image (if requested), loads the CLIP encoder, runs detections and optional compositional queries, and prints/saves results.
- `pipeline.py` — Orchestrator implementing the 5-step pipeline: read image → proposals → crop & batch-encode → scoring → class-aware NMS → visualization. Also contains `run_compositional_query()` and a synthetic image helper.
- `selective_search.py` — Generates region proposals using OpenCV's Selective Search (`cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()`). Includes deduplication and size filters.
- `clip_encoder.py` — Wrapper around Hugging Face `CLIPModel` + `CLIPProcessor`. Provides `encode_texts()` and `encode_images()` that return normalized torch tensors. Contains defensive checks to avoid passing invalid crops to the model.
- `nms.py` — Class-aware NMS wrapper. If `labels` are supplied, NMS runs per label; otherwise it uses standard `torchvision.ops.nms`.
- `visualization.py` — Draws colored boxes and legible label backgrounds on PIL images and saves outputs.
- `compositional.py` — Utilities for embedding composition (additive/weighted) and scoring regions with a composed embedding.
- `metrics.py` — Simple IoU and average-precision helpers for evaluation.
- `requirements.txt` — Python package requirements.

---

How the pipeline flows (detailed)

1. Read image: `pipeline.run_on_image(image_path, prompts, clip_encoder, ...)` — reads image with OpenCV (`cv2.imread`) and produces BGR numpy image.
2. Region proposals: `get_region_proposals_bgr(img_bgr)` — returns a list of `(x,y,w,h)` boxes. Proposals are deduplicated and filtered by size.
3. Crop & preprocess: For each proposal, the code:
   - Validates box (non-zero area, not too small).
   - Crops BGR region and converts to PIL RGB using `crop_bgr_to_pil()`.
   - Groups crops into batches (default `batch_size=16`) and passes batches to `CLIPEncoder.encode_images()`.
4. CLIP encoding and scoring:
   - `CLIPEncoder.encode_texts(prompts)` returns normalized text embeddings (T x D).
   - Image region embeddings (B x D) are compared to text embeddings via dot product to produce similarity scores.
   - The best label (highest similarity) per region is recorded with its score.
5. Filtering + Class-aware NMS:
   - Regions below `score_thresh` are discarded.
   - Boxes and labels are passed to `apply_nms(boxes, scores, labels, iou_threshold)` which runs NMS per label to avoid suppressing different-class overlaps.
6. Visualization: `visualization.draw_detections()` draws boxes with colored label backgrounds and saves images to `data/results/` if `out_path` is provided.

---

How to run

1. Create and activate a venv (recommended):

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS/Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate and run the synthetic demo image:

```bash
python main.py --image synthetic
```

4. Run on a custom image:

```bash
python main.py --image path/to/your.jpg --prompts "a red car" "a tree" "a dog"
```

5. Run a compositional demo (after detection):

```bash
python main.py --image synthetic --comp --concept_a "dog" --concept_b "street"
```

Outputs are saved to `data/results/` and printed to stdout.

---

Testing and synthetic images

- Put your test images in `data/test_images/` (project will create this folder if it doesn't exist). Pass the path to `--image`.
- The synthetic image generator (`make_synthetic`) creates a multi-object scene (sky, sun, tree, car, house, dog, street) which is useful for debugging.

---

Common issues & troubleshooting

- Error: AttributeError: 'NoneType' object has no attribute 'shape'
  - Cause: CLIP model received `pixel_values=None` from the processor. Solution: ensure `opencv-contrib-python` is installed and validate your crops. The code includes guards to skip invalid crops; upgrade to the latest version of this repo and ensure `clip_encoder.encode_images()` returns `None` for bad crops.
- Selective Search function missing: "module 'cv2' has no attribute 'ximgproc'"
  - Install `opencv-contrib-python` instead of only `opencv-python`:
    ```bash
    pip uninstall opencv-python
    pip install opencv-contrib-python
    ```
- CLIP model download fails or times out
  - Download can be large; if behind a slow network, download the model separately or use `transformers` caching options. You can also set `local_files_only=True` and manually cache models.
- Slow inference
  - Increase `batch_size` for CLIP image encoding (but watch GPU memory). Use GPU if available.
  - Filter proposals more aggressively (increase `min_size`, reduce `max_proposals`).

---

Development notes & extension ideas

- Return embeddings: add an option to `run_on_image()` to return per-proposal embeddings and labels for easier evaluation and compositional experiments.
- Class-aware NMS: already implemented in `nms.py` — extend to perform soft-NMS or class-prior weighting.
- Compositional queries: try different composition strategies in `compositional.py` (additive vs. multiplicative vs. learned linear combination).
- Quantitative evaluation: use `metrics.py` with annotated ground-truth boxes and measure AP for text queries.

---

Contact / next steps

- If you want, I can:
  - Add a `--save-embeddings` flag to `run_on_image()` to dump region embeddings for offline experiments.
  - Generate a small set of unit/smoke tests that run the pipeline on the synthetic image.
  - Add Dockerfile or `pyproject.toml` to make reproducible environments.

Open tasks I left you for review

- Validate `main.py` CLI flags and desired defaults.
- Confirm whether you want embeddings saved per region for later compositional experiments.

---

Enjoy experimenting — tell me which next task you want me to do (add tests, save embeddings, or update the CLI).
