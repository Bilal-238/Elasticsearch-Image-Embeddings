"""
generate_embeddings.py
----------------------
Generates CLIP image embeddings for all *.jpg files in a folder
and saves them to embeddings.json.

Usage:
    python generate_embeddings.py --images_dir "D:/Datasets/fruits/train_zip/train" --output embeddings.json
"""

import os
import json
import glob
import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


def load_model():
    print("[*] Loading CLIP model (openai/clip-vit-base-patch32)...")
    model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor


def get_image_embedding(image_path: str, model, processor) -> list:
    image        = Image.open(image_path).convert("RGB")
    inputs       = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    with torch.no_grad():
        vision_outputs = model.vision_model(pixel_values=pixel_values)
        pooled         = vision_outputs.pooler_output
        projected      = model.visual_projection(pooled)
    normalized = F.normalize(projected, p=2, dim=-1)
    return normalized[0].tolist()


def generate_embeddings(images_dir: str, output_path: str):
    pattern     = os.path.join(images_dir, "*.jpg")
    image_paths = sorted(glob.glob(pattern))

    if not image_paths:
        print(f"[!] No .jpg files found in: {images_dir}")
        return

    print(f"[*] Found {len(image_paths)} images in {images_dir}")
    model, processor = load_model()

    records = []
    skipped = 0

    for i, image_path in enumerate(image_paths):
        image_name = Path(image_path).stem
        print(f"  [{i+1}/{len(image_paths)}] Embedding: {image_name}.jpg", end="")
        try:
            embedding = get_image_embedding(image_path, model, processor)
            records.append({
                "image_name": image_name,
                "image_path": image_path.replace("\\", "/"),
                "label":      image_name.rsplit("_", 1)[0],
                "embedding":  embedding
            })
            print(" ✓")
        except Exception as e:
            print(f"  [!] Skipped {image_name}: {e}")
            skipped += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print(f"\n[+] Done. {len(records)} embedded, {skipped} skipped.")
    print(f"[+] Output: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True, help="Folder containing .jpg images")
    parser.add_argument("--output",     default="embeddings.json")
    args = parser.parse_args()
    generate_embeddings(args.images_dir, args.output)
