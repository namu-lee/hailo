#!/usr/bin/env python3
"""
Download/save ImageNet-1k validation split from Hugging Face and create a map file
compatible with src/run_infer.py (lines: "<image_filename> <label>").

Usage:
  python scripts/save_imagenet_val_from_hf.py --out_dir Dataset/imagenet_val --map_file Dataset/imagenet_val/val_map.txt --dataset_id imagenet-1k

Options:
  --dataset_id: HF dataset id (default: imagenet-1k). Some HF mirrors use different ids; check huggingface.co.
  --split: split name (default: validation)
  --out_dir: directory to save images
  --map_file: path to write the generated map file
  --limit: optional integer to limit how many images to save (useful for quick tests)
  --use_auth_token: include this flag if the dataset requires an HF auth token
"""

import os
import argparse
from tqdm import tqdm

def save_validation(dataset_id: str, split: str, out_dir: str, map_file: str, limit: int, use_auth_token: bool):
    # Late imports to avoid heavy deps when the script isn't used
    from datasets import load_dataset
    from PIL import Image
    import shutil
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading dataset '{dataset_id}' split='{split}'...")
    # Some dataset builders may error if use_auth_token is provided as False; only pass it when requested
    if use_auth_token:
        ds = load_dataset(dataset_id, split=split, use_auth_token=True)
    else:
        ds = load_dataset(dataset_id, split=split)
    print(f"Dataset loaded. {len(ds)} items available (may be streaming).")

    # Identify image and label fields
    img_field = None
    label_field = None
    for name in ds.column_names:
        if name.lower() in ("image", "img", "images"):
            img_field = name
        if name.lower() in ("label", "labels", "class", "target"):
            label_field = name
    if img_field is None:
        # fallback: choose first Image feature
        for c in ds.features:
            if str(ds.features[c]).startswith("Image"):
                img_field = c
                break
    if label_field is None:
        # fallback to 'label' if present else second column
        label_field = 'label' if 'label' in ds.column_names else (ds.column_names[1] if len(ds.column_names) > 1 else None)

    print(f"Using image field: {img_field}, label field: {label_field}")
    if img_field is None or label_field is None:
        raise RuntimeError("Could not detect image or label fields in dataset; inspect dataset.column_names")

    map_lines = []
    it = enumerate(ds)
    for i, ex in tqdm(it, total=(limit if limit else None), desc='Saving images'):
        if limit and i >= limit:
            break
        img = ex[img_field]
        label = ex[label_field]

        fname = f"val_{i:06d}.JPEG"
        out_path = os.path.join(out_dir, fname)

        # Handle common image formats returned by HF datasets
        try:
            # PIL Image
            if hasattr(img, 'save'):
                img.save(out_path, format='JPEG')
            # dict with 'path'
            elif isinstance(img, dict) and 'path' in img:
                shutil.copy(img['path'], out_path)
            # numpy array
            elif isinstance(img, (list, tuple)) or (hasattr(img, 'shape') and isinstance(img, (np.ndarray,))):
                im = Image.fromarray(np.array(img))
                im.save(out_path, format='JPEG')
            # bytes
            elif isinstance(img, (bytes, bytearray)):
                from io import BytesIO
                im = Image.open(BytesIO(img)).convert('RGB')
                im.save(out_path, format='JPEG')
            else:
                # Try generic save via PIL
                im = Image.fromarray(img)
                im.save(out_path, format='JPEG')
        except Exception as e:
            print(f"Warning: failed to save image #{i}: {e}")
            continue

        # Attempt to coerce label to int
        try:
            lbl = int(label)
        except Exception:
            # If label is dict or string, try to extract index
            if isinstance(label, dict) and 'label' in label:
                lbl = int(label['label'])
            else:
                # fallback: 0
                try:
                    lbl = int(label[0])
                except Exception:
                    lbl = 0

        map_lines.append(f"{fname} {lbl}\n")

    # Write map file
    with open(map_file, 'w') as f:
        f.writelines(map_lines)

    print(f"Saved {len(map_lines)} images to '{out_dir}' and wrote map to '{map_file}'")


def main():
    parser = argparse.ArgumentParser(description='Save ImageNet validation split from Hugging Face and create map file')
    parser.add_argument('--dataset_id', type=str, default='imagenet-1k', help='Hugging Face dataset id (default: imagenet-1k)')
    parser.add_argument('--split', type=str, default='validation', help='Split name (default: validation)')
    parser.add_argument('--out_dir', type=str, required=True, help='Directory to save validation images')
    parser.add_argument('--map_file', type=str, required=True, help='Output map file path')
    parser.add_argument('--limit', type=int, default=0, help='Optional limit to number of images to save (0 = all)')
    parser.add_argument('--use_auth_token', action='store_true', help='Use HF auth token if required')

    args = parser.parse_args()
    limit = args.limit if args.limit > 0 else None
    save_validation(args.dataset_id, args.split, args.out_dir, args.map_file, limit, args.use_auth_token)


if __name__ == '__main__':
    main()
