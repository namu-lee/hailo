#!/usr/bin/env python3
"""
Simple ONNX inference runner for image classification.

Usage examples:
  python run_infer.py --model /path/to/model.onnx --map Dataset/Classification/Evaluation_Dataset/val_map_40.txt --images_dir Dataset/Classification/Evaluation_Dataset/40_Residual_Set

The map file should contain lines like:
  <relative_or_absolute_image_path> <label>

This script uses onnxruntime to run inference. It expects the model to accept an input
tensor with shape (N, C, H, W) and float values in range [0,1] (common for many ONNX models).
If your model uses different preprocessing, adjust the preprocessing function below.
"""

import argparse
import os
import sys
import math
import time
from typing import List, Tuple, Optional

try:
	import numpy as np
	from PIL import Image
	import onnxruntime as ort
except Exception as e:
	print("Missing required packages. Install with: pip install onnxruntime pillow numpy")
	raise


def parse_map_file(map_path: str) -> List[Tuple[str, int]]:
	pairs = []
	with open(map_path, 'r') as f:
		for ln in f:
			ln = ln.strip()
			if not ln or ln.startswith('#'):
				continue
			parts = ln.split()
			if len(parts) < 2:
				continue
			img_path = parts[0]
			try:
				label = int(parts[1])
			except ValueError:
				# try last token
				label = int(parts[-1])
			pairs.append((img_path, label))
	return pairs


def load_image(img_path: str, size: Tuple[int, int]) -> np.ndarray:
	img = Image.open(img_path).convert('RGB')
	# Resize directly to target size without center-cropping.
	# Note: this may change the aspect ratio of the image.
	target_w, target_h = size
	# Only resize if the image size differs from the target. This preserves
	# the original pixel values (bit-for-bit) for images that are already
	# the correct size and avoids unnecessary work.
	if img.size != (target_w, target_h):
		img = img.resize((target_w, target_h), Image.BILINEAR)
	# Convert to float32 in 0-255 range, then apply per-channel
	# mean/std normalization commonly used for ImageNet-trained models.
	# normalization1: mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375]
	arr = np.array(img).astype(np.float32)
	# HWC -> CHW
	arr = np.transpose(arr, (2, 0, 1))
	# apply normalization: for each channel c: (val - mean[c]) / std[c]
	mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)[:, None, None]
	std = np.array([58.395, 57.12, 57.375], dtype=np.float32)[:, None, None]
	arr = (arr - mean) / std
	return arr


def preprocess_batch(img_paths: List[str], size: Tuple[int, int]) -> np.ndarray:
	imgs = [load_image(p, size) for p in img_paths]
	return np.stack(imgs, axis=0)


def softmax(x: np.ndarray) -> np.ndarray:
	e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
	return e_x / e_x.sum(axis=1, keepdims=True)


def run_inference(model_path: str,
				  dataset: List[Tuple[str, int]],
				  images_dir: Optional[str],
				  input_size: Tuple[int, int],
				  batch_size: int,
				  device: str):

	providers = None
	if device.lower() in ('cuda', 'gpu'):
		# Let ORT pick CUDA provider if available
		providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
	else:
		providers = ['CPUExecutionProvider']

	sess_options = ort.SessionOptions()
	# reduce verbosity
	sess_options.log_severity_level = 3
	session = ort.InferenceSession(model_path, sess_options, providers=providers)

	input_name = session.get_inputs()[0].name
	# optionally get expected shape
	inp_shape = session.get_inputs()[0].shape
	print(f"Model input: {input_name}, shape={inp_shape}")

	total = 0
	correct = 0
	results = []
	total_inference_time = 0.0
	total_preprocess_time = 0.0
	t_start_total = time.perf_counter()

	# Build absolute paths for images
	samples = []
	for img_path, label in dataset:
		if images_dir and not os.path.isabs(img_path):
			full = os.path.join(images_dir, img_path)
		else:
			full = img_path
		samples.append((full, label))

	# Batch loop
	num_batches = math.ceil(len(samples) / batch_size)
	for b in range(num_batches):
		batch_samples = samples[b * batch_size:(b + 1) * batch_size]
		img_paths = [s[0] for s in batch_samples]
		labels = [s[1] for s in batch_samples]

		t0 = time.perf_counter()
		batch_input = preprocess_batch(img_paths, input_size)
		t1 = time.perf_counter()
		total_preprocess_time += (t1 - t0)

		# If model expects NCHW and batch_input already is (N,C,H,W). Cast to float32
		if batch_input.dtype != np.float32:
			batch_input = batch_input.astype(np.float32)

		# If model expects different input order/scale you should change preprocessing
		ort_inputs = {input_name: batch_input}
		t_inf0 = time.perf_counter()
		outs = session.run(None, ort_inputs)
		t_inf1 = time.perf_counter()
		total_inference_time += (t_inf1 - t_inf0)
		logits = outs[0]
		if logits.ndim == 1:
			logits = logits[np.newaxis, :]
		probs = softmax(logits)
		preds = np.argmax(probs, axis=1)

		for p, gt, prob in zip(preds, labels, probs):
			total += 1
			if int(p) == int(gt):
				correct += 1
			results.append((img_paths[len(results) - (total - 1) + (total - 1) - (total - 1) if False else 0], int(p), int(gt), float(prob[int(p)])))
			# (the above index expression is a no-op; kept simple below when printing)

	accuracy = correct / total if total > 0 else 0.0
	accuracy_pct = accuracy * 100.0
	print(f"Total: {total}, Correct: {correct}, Accuracy: {accuracy_pct:.3f}%")

	t_end_total = time.perf_counter()
	total_time = t_end_total - t_start_total
	fps_inference = (total / total_inference_time) if total_inference_time > 0 else 0.0
	fps_overall = (total / total_time) if total_time > 0 else 0.0
	print(f"\nTiming summary:\n  Total time: {total_time:.3f}s\n  Preprocessing: {total_preprocess_time:.3f}s\n  Inference: {total_inference_time:.3f}s")
	print(f"FPS (inference-only): {fps_inference:.2f} img/s, FPS (end-to-end): {fps_overall:.2f} img/s")

	# Print per-sample predictions (first 20)
	print('\nSample predictions (first 20):')
	for i, (img_path, label) in enumerate(samples[:20]):
		# re-run single prediction to get readable value: this is cheap for small set
		try:
			arr = load_image(img_path, input_size)
		except Exception as e:
			print(f"Failed to load {img_path}: {e}")
			continue
		out = session.run(None, {input_name: arr[np.newaxis, ...]})[0]
		prob = softmax(out)[0]
		pred = int(np.argmax(prob))
		print(f"{os.path.basename(img_path)} -> pred={pred} (score={float(prob[pred]):.4f}), gt={label}")


def main():
	parser = argparse.ArgumentParser(description='Run ONNX model inference on image dataset')
	parser.add_argument('--model', required=True, help='Path to ONNX model')
	parser.add_argument('--map', dest='map_file', help='Map file listing image paths and labels')
	parser.add_argument('--images_dir', help='Base images directory to prepend to map paths')
	parser.add_argument('--input_size', type=int, nargs=2, default=(224, 224), help='Input width and height (W H). Default: 224 224')
	parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
	parser.add_argument('--device', type=str, default='cpu', help='Device to use: cpu or cuda')

	args = parser.parse_args()

	if not os.path.exists(args.model):
		print(f"Model file not found: {args.model}")
		sys.exit(2)

	if not args.map_file:
		print("Please provide --map with a map file listing image paths and labels.")
		sys.exit(2)

	if not os.path.exists(args.map_file):
		print(f"Map file not found: {args.map_file}")
		sys.exit(2)

	dataset = parse_map_file(args.map_file)
	if len(dataset) == 0:
		print("No samples found in map file.")
		sys.exit(2)

	# Resolve images_dir
	images_dir = args.images_dir
	if images_dir and not os.path.isdir(images_dir):
		print(f"Warning: images_dir not a directory: {images_dir}")

	run_inference(args.model, dataset, images_dir, tuple(args.input_size), args.batch_size, args.device)


if __name__ == '__main__':
	main()

