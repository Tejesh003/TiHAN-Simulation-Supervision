import cv2
import time
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
DEVICE = "cpu"

def process_video(video_path, event_prompts, model_name="openai/clip-vit-base-patch32", frame_skip=5, use_optimized=False):
    model_type = "OPTIMIZED" if use_optimized else "BASE"
    print(f"--- Running {model_type} Model (CPU Only) ---")
    print(f"Loading AI Model: {model_name}...")
    try:
        model = CLIPModel.from_pretrained(model_name).to(DEVICE)
        processor = CLIPProcessor.from_pretrained(model_name)
        if use_optimized:
            print("Optimizing model for faster CPU performance...")
            model = torch.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
            print("Optimized Model Ready.")
    except Exception as e:
        print(f"Could not load the model. Error: {e}")
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open the video at {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"System Ready. Video FPS: {fps}")
    frame_count = 0
    start_time = time.time()
    all_options = event_prompts + ["normal background", "unclear scene"]
    log_file_name = f"detection_log_{model_type.lower()}.txt"
    with open(log_file_name, "w") as log_file:
        log_file.write(f"Detection Results for: {video_path}\n\n")
        while True:
            success, frame = cap.read()
            if not success:
                break
            if frame_count % frame_skip == 0:
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_image)
                inputs = processor(text=all_options, images=pil_image, return_tensors="pt", padding=True).to(DEVICE)
                with torch.no_grad():
                    prediction = model(**inputs)
                    scores = prediction.logits_per_image.softmax(dim=1)
                scores_list = scores.cpu().numpy()[0]
                best_match_idx = scores_list.argmax()
                detected_event = all_options[best_match_idx]
                confidence = scores_list[best_match_idx]
                timestamp = frame_count / fps 
                if detected_event in event_prompts:
                    message = f"Time: {timestamp:.2f}s | Event: {detected_event:<25} | Confidence: {confidence:.2f}"
                    print(message)
                    log_file.write(message + "\n")
            frame_count += 1
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinished! Results saved to {log_file_name}")
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="test_video.mp4", help="Video file path")
    parser.add_argument("--optimized", action="store_true", help="Use the faster optimized model")
    args = parser.parse_args()
    target_events = [
        "person riding a bicycle", 
        "person riding a motorcycle", 
        "a vehicle stopping", 
        "a crowded scene"
    ]
    import os
    if os.path.exists(args.video):
        process_video(args.video, target_events, use_optimized=args.optimized)
    else:
        print(f"Error: Video file '{args.video}' not found.")
