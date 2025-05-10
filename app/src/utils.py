import tempfile
import cv2
from PIL import Image

def get_video_thumbnail(video_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmpfile:
        tmpfile.write(video_bytes)
        tmpfile.flush()
        cap = cv2.VideoCapture(tmpfile.name)
        success, frame = cap.read()
        cap.release()
        if success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame)
    return None