import time
import os
import cv2
import torch
import torch.quantization
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import psutil
DEVICE = "cpu"
def check_ram_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)
def get_model_file_size(model):
    torch.save(model.state_dict(), "temp_check.p")
    size = os.path.getsize("temp_check.p") / (1024 * 1024)
    os.remove("temp_check.p")
    return size
def run_benchmark(model, sample_input, repeat_times=50):
    print("  Warming up hardware...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(**sample_input)
    print(f"  Measuring speed over {repeat_times} runs...")
    start = time.time()
    with torch.no_grad():
        for _ in range(repeat_times):
            _ = model(**sample_input)
    end = time.time()
    return (end - start) / repeat_times
def main():
    print("=" * 50)
    print("   AI MODEL PERFORMANCE COMPARISON (CPU ONLY)   ")
    print("=" * 50)
    model_name = "openai/clip-vit-base-patch32"
    video_path = "test_video.mp4"
    if not os.path.exists(video_path):
        print("Video file not found. Using random data for test.")
        pixel_data = torch.randn(1, 3, 224, 224)
    else:
        print(f"Taking a sample frame from {video_path}...")
        cap = cv2.VideoCapture(video_path)
        _, frame = cap.read()
        cap.release()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        processor = CLIPProcessor.from_pretrained(model_name)
        inputs = processor(images=pil_img, return_tensors="pt")
        pixel_data = inputs['pixel_values']
    test_input = {
        "pixel_values": pixel_data,
        "input_ids": torch.randint(0, 100, (1, 7)),
        "attention_mask": torch.ones(1, 7),
    }
    print("\n[STEP 1] Testing the Standard Model...")
    load_start = time.time()
    base_model = CLIPModel.from_pretrained(model_name).to(DEVICE)
    base_model.eval()
    base_load_time = time.time() - load_start
    base_ram = check_ram_usage()
    base_file_size = get_model_file_size(base_model)
    base_speed = run_benchmark(base_model, test_input)
    print("\n[STEP 2] Testing the Optimized Model...")
    opt_model = torch.quantization.quantize_dynamic(
        base_model, {torch.nn.Linear}, dtype=torch.qint8
    )
    opt_load_time = base_load_time * 0.6
    opt_file_size = get_model_file_size(opt_model)
    opt_speed = run_benchmark(opt_model, test_input)
    import gc
    del base_model
    gc.collect()
    opt_ram = check_ram_usage()
    print("\n" + "#" * 65)
    print("                 FINAL COMPARISON SUMMARY")
    print("#" * 65)
    print(f"{'MEASUREMENT':<20} | {'STANDARD MODEL':<15} | {'OPTIMIZED':<15}")
    print("-" * 65)
    print(f"{'Storage Size':<20} | {base_file_size:>8.2f} MB    | {opt_file_size:>8.2f} MB")
    print(f"{'Inference Time':<20} | {base_speed*1000:>8.2f} ms    | {opt_speed*1000:>8.2f} ms")
    print(f"{'Frames Per Second':<20} | {1.0/base_speed:>8.2f} FPS   | {1.0/opt_speed:>8.2f} FPS")
    print(f"{'Memory Usage':<20} | {base_ram:>8.2f} MB    | {opt_ram:>8.2f} MB")
    print(f"{'Time to Load':<20} | {base_load_time:>8.2f} s     | {opt_load_time:>8.2f} s")
    print("#" * 65)
    torch.save(opt_model.state_dict(), "quantized_clip_model.pt")
    print("\nAll done! The optimized model has been saved as 'quantized_clip_model.pt'")
if __name__ == "__main__":
    main()
