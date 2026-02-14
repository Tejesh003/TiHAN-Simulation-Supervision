import cv2
import time
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
DEVICE = "cpu"
def run_base_detection(video_path, event_prompts, model_name="openai/clip-vit-base-patch32", frame_skip=5):
    print(f"--- Running BASE Model Detection (CPU Only) ---")
    print(f"Loading Model: {model_name}...")
    try:
        model = CLIPModel.from_pretrained(model_name).to(DEVICE)
        processor = CLIPProcessor.from_pretrained(model_name)
        model.eval() 
    except Exception as e:
        print(f"Error: Could not load the model. {e}")
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video opened. FPS: {fps}")
    frame_count = 0
    start_time = time.time()
    all_options = event_prompts + ["normal background", "unclear scene"]
    log_file = "detection_log_base_standalone.txt"
    with open(log_file, "w") as f:
        f.write(f"BASE Model Event Detection Results for {video_path}\n\n")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_skip == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                inputs = processor(text=all_options, images=img, return_tensors="pt", padding=True).to(DEVICE)
                with torch.no_grad():
                    out = model(**inputs)
                    probs = out.logits_per_image.softmax(dim=1)
                scores = probs.cpu().numpy()[0]
                idx = scores.argmax()
                event = all_options[idx]
                conf = scores[idx]
                timestamp = frame_count / fps
                if event in event_prompts:
                    msg = f"Time: {timestamp:.2f}s | Event: {event:<25} | Conf: {conf:.2f}"
                    print(msg)
                    f.write(msg + "\n")
            frame_count += 1
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nProcessing finished. Saved to {log_file}")
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="../test_video.mp4", help="Video path")
    args = parser.parse_args()
    events = ["person riding a bicycle", "person riding a motorcycle", "a vehicle stopping", "a crowded scene"]
    import os
    if os.path.exists(args.video):
        run_base_detection(args.video, events)
    else:
        if os.path.exists("test_video.mp4"):
            run_base_detection("test_video.mp4", events)
        else:
            print(f"Error: Could not find video file.")
