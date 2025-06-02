import os
import torch
import cv2
import numpy as np
from PIL import Image
from mediapipe.python.solutions.face_detection import FaceDetection
from torchvision.transforms import functional as F
from torchvision.transforms import v2
from tqdm import tqdm

TARGET_FPS = 4
FRAME_SIZE = (64,64)
face_detector = FaceDetection(min_detection_confidence=0.5)


def _extract_faces_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    extraction_interval = int(frame_rate / TARGET_FPS) if TARGET_FPS > 0 else 1
    frame_number = 0
    face_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_number % extraction_interval == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_detector.process(rgb_frame)
            if results.detections:
                for detection in results.detections:
                    bboxC = detection.location_data.relative_bounding_box
                    ih, iw, _ = rgb_frame.shape
                    x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)

                    margin_percent = 0.1
                    margin_x, margin_y = int(w * margin_percent), int(h * margin_percent)
                    start_x, start_y = max(0, x - margin_x), max(0, y - margin_y)
                    end_x, end_y = min(iw, x + w + margin_x), min(ih, y + h + margin_y)

                    cropped_face = Image.fromarray(rgb_frame[start_y:end_y, start_x:end_x])
                    resized_face = cropped_face.resize(FRAME_SIZE)
                    face_frames.append(resized_face)

        frame_number += 1
    cap.release()
    return face_frames

def tensor_to_gif(tensor, path, duration=120):
    frames = [F.to_pil_image(tensor[t]) for t in range(tensor.shape[0])]
    if frames:
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=False
        )

if __name__ == '__main__':
    dir = '../../datasets/klamczuch'
    for sub_dir in ['train', 'test', 'valid']:
        data_dir = os.path.join(dir, sub_dir)
        files = os.listdir(data_dir)

        for filename in tqdm(files):
            video_path = os.path.join(data_dir, filename)
            face_frames = _extract_faces_from_video(video_path)
            file_name = filename.split('.')[0]
            gif_path = os.path.join(data_dir, file_name + '.gif')
            if face_frames:
                face_video = torch.cat([v2.Compose([
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True)
                ])(frame).unsqueeze(0) for frame in face_frames])
                tensor_to_gif(face_video, gif_path)
