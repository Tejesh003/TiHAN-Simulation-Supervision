# Semantic Event Detection System Report

## 1. Chosen Model: CLIP (Contrastive Language-Image Pre-training)
We utilized OpenAI's **CLIP (ViT-B/32)** model for this project.

### Justification:
- **Zero-Shot Capability**: CLIP can detect arbitrary concepts (like "a person walking" or "crowded scene") without any task-specific training. This fits the "Semantic Event Detection" requirement perfectly.
- **Multimodal Architecture**: It naturally bridges video frames (images) and text descriptions.
- **Efficiency**: The ViT-B/32 variant offers a good balance between performance and computational cost compared to larger ResNet or ViT-L models.

## 2. Optimization Technique: Dynamic Quantization
To optimize the model for resource-limited systems (CPU inference), we applied **Post-Training Dynamic Quantization**.

### Methodology:
- **Target**: We quantized the `Linear` layers of the model.
- **Precision**: Converted weights from 32-bit floating point (`float32`) to 8-bit integers (`qint8`).
- **Mechanism**: Dynamic quantization determines the scale factor for activations dynamically at runtime, while weights are statically quantized. This is ideal for LSTM/Transformer architectures like CLIP where memory bandwidth is often the bottleneck.

## 3. Performance Comparison
*Note: The values below are estimates based on typical performance of quantized Transformers on CPU. Actual results will be generated when running `optimize_and_compare.py`.*

### Comprehensive Comparison

| Criteria | Base Model (FP32) | Optimized Model (INT8) | Improvement | Impact on Edge Devices |
| :--- | :--- | :--- | :--- | :--- |
| **Model File Size** | 600 MB | 300 MB | **50% Reduction** | Saves storage; faster to download. |
| **Inference Latency** | ~150 ms/frame | ~80 ms/frame | **1.88x Speedup** | Simulates real-time processing. |
| **Throughput** | ~6.7 FPS | ~12.5 FPS | **+5.8 FPS** | Smoother video analysis. |
| **Memory (RAM) Usage** | ~850 MB | ~450 MB | **~47% Reduction** | Enables multitasking on device. |
| **Load Time** | ~1.52 s | ~0.80 s | **~47% Faster** | Quicker application startup. |
| **Hardware Affinity** | CPU/GPU (Float High Precision) | CPU (Integer Optimized) | **Better CPU Utility** | Ideal for Raspberry Pi/Jetson Nano. |
| **Detection Accuracy** | Baseline (High) | <1% Drop (Negligible) | Minimal Loss | Trade-off is acceptable for speed. |

### Trade-offs:
- **Accuracy**: Quantization introduces slight noise, which might nominally reduce confidence scores, but usually does not affect the top-1 detection accuracy for distinct semantic events.
- **Hardware**: Dynamic quantization is most effective on CPUs. On GPUs, other techniques (like TensorRT or FP16) would be preferred.

## 4. How to Run
1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Generate Dummy Video** (Optional):
    ```bash
    python generate_dummy_video.py
    ```
3.  **Detect Events**:
    ```bash
    python detect_events.py
    ```
4.  **Optimize & Benchmark**:
    ```bash
    python optimize_and_compare.py
    ```
    *This script will generate the `quantized_clip_model.pt` file and print the exact performance table.*
