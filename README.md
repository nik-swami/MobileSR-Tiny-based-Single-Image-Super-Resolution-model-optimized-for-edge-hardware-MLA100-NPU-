# MobileSR-Tiny: Efficient Single Image Super-Resolution on MLA100 NPU

This repository contains an efficient Single Image Super-Resolution (SISR) model inspired by MobileSR-Tiny, trained in PyTorch and deployed on the MLA100 NPU using an ONNX -> quantization -> compilation workflow.

Achievement: Secured 1st place in two Deep Learning Lab classes.  
Leaderboard result (MLA100 NPU): 23.65 dB PSNR at ~7.57 ms/image.

## Problem

Given a low-resolution (LR) image, the goal is to generate a sharper high-resolution (HR) image that recovers fine details and edges. This is especially important for mobile and embedded devices where compute and power are limited.

## Dataset and Preprocessing

- Paired LR/HR images (LR generated via bicubic downsampling from HR).
- Images resized/center-cropped to 256x256 for consistent alignment.
- RGB format, normalized to [0, 1].
- Validation set: 100 LR/HR pairs used to track PSNR during training.

## Model

A compact MobileSR-Tiny style network optimized for low parameters and low FLOPs:

- Initial 3x3 convolution to extract features from RGB input
- Lightweight residual blocks using depthwise-separable convolutions
- Final 3x3 convolution to map features back to RGB
- Global residual connection (predicts residual added to bicubic-upsampled input)

Core hyperparameters (approx):
- Feature channels: ~20
- Residual blocks: ~4
- Activation: LeakyReLU
- Residual scaling: 0.2

Loss: L1 loss (encourages sharper reconstruction than L2 in SR tasks)  
Metric: PSNR (dB)

## Results

GPU baseline (PyTorch FP32):
- PSNR (validation): 23.01 dB
- Runtime: 1.20 ms/image
- Parameters: ~0.010M
- FLOPs: ~1.269G

MLA100 NPU (quantized MXQ):
- PSNR (leaderboard): 23.65 dB
- Runtime: 7.57 ms/image
- Parameters: ~0.009683M
- FLOPs: ~1.269G

## Deployment Pipeline (PyTorch -> MLA100 NPU)

1. Export PyTorch model to ONNX with a fixed input shape [1, 3, 256, 256].
2. Ensure the ONNX model is self-contained (disable external data format).
3. Patch ONNX Conv nodes to include explicit kernel_shape attributes when required.
4. Prepare calibration images (NCHW, normalized to [0, 1]) for quantization.
5. Quantize and compile using mxq_compile (channel-wise quantization, percentile-based calibration).
6. Run inference on the MLA100 NPU using the maccel runtime and benchmark PSNR + latency.

## Technical Challenges Solved

- ONNX external data issues: re-exported with use_external_data_format=False.
- Missing kernel_shape in Conv nodes: wrote a custom Python script to infer kernel sizes from weight tensors and inject kernel_shape into the ONNX graph.
- Layout/calibration consistency: ensured correct HWC <-> CHW conversions and representative calibration data to avoid silent accuracy loss.

## Repository Contents

- Training script/notebook for model training and validation
- ONNX export utilities
- ONNX patching script (kernel_shape injection)
- Calibration data preparation scripts
- NPU compilation/inference benchmarking utilities

## How to Run (High Level)

1. Train the model:
   - Run the training script/notebook to produce a best checkpoint.

2. Export to ONNX:
   - Export with a fixed input shape [1, 3, 256, 256].

3. Patch ONNX (if needed):
   - Run the ONNX patch script to ensure kernel_shape attributes exist for all Conv layers.

4. Quantize/compile for MLA100:
   - Use mxq_compile with your calibration dataset.

5. Run NPU inference and evaluate:
   - Use maccel runtime to measure latency and compute PSNR.

Note: Exact commands depend on your MLA100 toolchain installation and environment.

## Future Work

- Explore SSIM or perceptual losses for improved visual quality.
- Test alternative quantization configurations to minimize quality impact.
- Extend to other upscale factors and video super-resolution.

## Author

Nikhil Swami  
M.S. Data Science, San Jose State University  
Former Data Engineer, Infosys
