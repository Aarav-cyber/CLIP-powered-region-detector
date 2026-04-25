import argparse
from pathlib import Path
from clip_encoder import CLIPEncoder
from pipeline import run_on_image
from PIL import Image, ImageDraw

def make_synthetic(path: Path):
    img = Image.new("RGB", (400, 300), "blue")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50,150,300,250], fill="red")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, help="Image path or 'synthetic'")
    p.add_argument("--out", type=str, default="data/results/output.png")
    p.add_argument("--prompts", nargs="+", default=["red car", "tree", "sun"])
    args = p.parse_args()

    if args.image == "synthetic":
        img_path = Path("data/test_images/synthetic.png")
        make_synthetic(img_path)
    else:
        img_path = Path(args.image)

    encoder = CLIPEncoder()  # loads model on CPU/GPU
    detections = run_on_image(str(img_path), args.prompts, encoder, batch_size=16, score_thresh=0.25)
    print("Detections:", detections)
    # run_on_image already visualizes; you can save or further process results here.

if __name__ == "__main__":
    main()