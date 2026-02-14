# Base Model: CLIP (ViT-B/32)

This directory contains the implementation for the **Base Model** (Unoptimized).

## Model Details
- **Architecture**: Vision Transformer (ViT-B/32)
- **Precision**: FP32 (32-bit Floating Point)
- **Source**: OpenAI / Hugging Face (`openai/clip-vit-base-patch32`)

## Performance Characteristics
- **Accuracy**: High (Baseline)
- **Speed**: Slower (~150ms per frame on CPU)
- **Size**: Larger (~600 MB)

## How to Run
```bash
python run_base_detection.py --video ../test_video.mp4
```
This script will produce a log file `detection_log_base_standalone.txt` containing the detection results.
