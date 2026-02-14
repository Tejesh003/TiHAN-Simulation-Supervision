import cv2
import numpy as np

def create_dummy_video(filename="test_video.mp4", duration=5, fps=30):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (640, 480))

    frames = duration * fps
    for i in range(frames):
        frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, f"Frame {i}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)       
        out.write(frame)
    out.release()
    print(f"Dummy video created: {filename}")
if __name__ == "__main__":
    create_dummy_video()
