#!/usr/bin/env python3
"""
Translate and compile an ONNX model using Hailo SDK ClientRunner.

Usage:
  python compile.py OUTPUT_NAME [--images_path PATH] [--optimization_level N]

This script will load calibration images from --images_path, build a calibration
dataset, apply the given optimization level in the model script, and compile to
a .hef file saved next to the ONNX model.
"""
import time
from datetime import timedelta
import argparse
import os
import numpy as np
from PIL import Image
try:
    import onnx  # for dynamic input shape extraction
except ImportError:  # optional; we will fallback if unavailable
    onnx = None

# hailo sdk client
from hailo_sdk_client import ClientRunner


def main():
    from argparse import RawDescriptionHelpFormatter
    EXAMPLES = (
        "Examples:\n"
        "  python compile.py my_model --images_path Dataset/imagenet-1k/calibration --optimization_level 2\n"
        "  python compile.py output_name\n"
    )
    parser = argparse.ArgumentParser(
        description='Translate and compile ONNX model with Hailo SDK',
        formatter_class=RawDescriptionHelpFormatter,
        epilog=EXAMPLES,
    )
    parser.add_argument('output_name', help='Output hef file base name (without extension)')
    parser.add_argument('--images_path', default='/home/sanghyeon/hailo/shared_with_docker/Dataset/imagenet-1k/calibration',
                        help='Path to calibration images')
    parser.add_argument('--onnx_path', type=str, default='./Model/Classification/regnet_x_800mf_opset10.onnx',
                        help='Path to the original ONNX model to translate')
    parser.add_argument('--model_script', type=str, default='',
                        help='Path to the model script (.alls)')
    args = parser.parse_args()

    output_name = args.output_name
    images_path = args.images_path

    chosen_hw_arch = "hailo8"
    onnx_path = args.onnx_path
    # Derive model name from ONNX file (basename without extension)
    onnx_model_name = os.path.splitext(os.path.basename(onnx_path))[0]
    model_script = args.model_script
    print(f"Derived ONNX model name: {onnx_model_name}")
    
    runner = ClientRunner(hw_arch=chosen_hw_arch)
    hn, npz = runner.translate_onnx_model(onnx_path, onnx_model_name)

    # Collect images
    if not os.path.isdir(images_path):
        raise RuntimeError(f"images_path not found: {images_path}")

    images_list = sorted([img for img in os.listdir(images_path) if os.path.isfile(os.path.join(images_path, img))])
    if len(images_list) == 0:
        raise RuntimeError(f"No images found in images_path: {images_path}")

    # Determine model input spatial size (H, W) dynamically.
    def _get_model_input_hw(model_path):
        if onnx is None:
            return None
        try:
            m = onnx.load(model_path)
            # Use first input tensor; expect NCHW
            inp = m.graph.input[0]
            dims = inp.type.tensor_type.shape.dim
            # dims: [N, C, H, W]; dim_value may be 0 if dynamic
            if len(dims) >= 4:
                h = dims[2].dim_value
                w = dims[3].dim_value
                if h > 0 and w > 0:
                    return (h, w)
        except Exception:
            return None
        return None

    hw = _get_model_input_hw(onnx_path)
    if hw is None:
        # fallback: use size of first image or default 224
        first_img = Image.open(os.path.join(images_path, images_list[0])).convert("RGB")
        fh, fw = first_img.height, first_img.width
        if fh == 0 or fw == 0:
            hw = (224, 224)
        else:
            hw = (fh, fw)
        print(f"[warn] Could not read ONNX input shape; using first image size {hw} (H,W).")
    else:
        print(f"Detected ONNX model input size: H={hw[0]} W={hw[1]}")

    input_h, input_w = hw
    
    # Build calibration dataset as N x H x W x C (RGB)
    calib_dataset = np.zeros((len(images_list), input_h, input_w, 3), dtype=np.float32)
    for idx, img_name in enumerate(images_list):
        img = Image.open(os.path.join(images_path, img_name)).convert("RGB")
        if img.size != (input_w, input_h):
            img = img.resize((input_w, input_h), Image.BILINEAR)
        calib_dataset[idx, :, :, :] = np.array(img).astype(calib_dataset.dtype)

    print(f"Built calibration dataset: shape={calib_dataset.shape}, dtype={calib_dataset.dtype}")

    dirname = os.path.abspath(os.path.dirname(onnx_path))  # -> /absolute/path/to/Model/Classification
    
    runner.load_model_script(model_script)
    runner.optimize(calib_dataset)
    runner.save_har(f"{dirname}/{output_name}.har")

    hef = runner.compile()
    file_name = f"{dirname}/{output_name}.hef"

    with open(file_name, "wb") as f:
        f.write(hef)

    print(f"Wrote compiled hef to: {file_name}")


if __name__ == '__main__':
    s = time.time()
    main()
    duration = timedelta(time.time() - s)
    print(f"Elapsed time: {duration}")