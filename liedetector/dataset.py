import os
import torch
import torch.utils.data as data
import torchvision.transforms as T
from PIL import Image, ImageDraw
import cv2
import numpy as np
import librosa
import random
import moviepy.editor as mp
from torch.utils.data import DataLoader, Dataset

PROTOTXT_PATH = "deploy.prototxt.txt"
MODEL_PATH = "res10_300x300_ssd_iter_140000_fp16.caffemodel"

LABELS = {
    "truth": 0,
    "deception": 1,
}

def extract_frames(video_path, frame_rate):
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Nie można otworzyć wideo: {video_path}")

        frames = []
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = frame_rate # Zapobiegaj dzieleniu przez zero, gdy FPS nie jest dostępne
        frame_interval = int(round(fps / frame_rate))
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_interval == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame)
                transform = T.ToTensor()
                frames.append(transform(frame))
            frame_count += 1
        cap.release()
        return torch.stack(frames) if frames else torch.empty(0, 3, 224, 224)
    except ImportError:
        print("Biblioteka OpenCV (cv2) nie jest zainstalowana.")
        return torch.empty(0, 3, 224, 224)

def extract_audio_features(video_path, sample_rate=22050, duration=None):
    try:
        video = mp.VideoFileClip(video_path)
        audio = video.audio
        if audio is None:
            print(f"Wideo nie zawiera ścieżki audio: {video_path}")
            return torch.zeros(1, 128, 87)

        audio_array = audio.to_soundarray(fps=sample_rate)
        if duration is not None:
            audio_array = audio_array[:int(duration * sample_rate)]

        if audio_array.ndim > 1:
            audio_mono = np.mean(audio_array, axis=1)
        else:
            audio_mono = audio_array

        mel_spectrogram = librosa.feature.melspectrogram(y=audio_mono, sr=sample_rate, n_fft=2048, hop_length=512, n_mels=128)
        mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
        mel_spectrogram = np.expand_dims(mel_spectrogram, axis=0)
        return torch.tensor(mel_spectrogram, dtype=torch.float32)

    except ImportError:
        print("Biblioteka MoviePy nie jest zainstalowana. Nie można wyodrębnić dźwięku.")
        return torch.zeros(1, 128, 87)
    except Exception as e:
        print(f"Wystąpił błąd podczas wyodrębniania dźwięku z {video_path}: {e}")
        return torch.zeros(1, 128, 87)

class CombinedDataset(data.Dataset):
    def __init__(self, video_folder, label_mapping=LABELS, frames_per_second=10, frame_transform=None, audio_duration=5):
        self.video_folder = video_folder
        self.label_mapping = label_mapping
        self.frames_per_second = frames_per_second
        self.frame_transform = frame_transform
        self.audio_duration = audio_duration
        self.video_files = self._load_video_files()

    def _load_video_files(self):
        video_files = []
        for filename in os.listdir(self.video_folder):
            if filename.endswith(".mp4"):
                label = None
                for key, value in self.label_mapping.items():
                    if key in filename.lower():
                        label = value
                        break
                if label is not None:
                    video_files.append((os.path.join(self.video_folder, filename), label))
        return video_files

    def __len__(self):
        return len(self.video_files)

    def __getitem__(self, idx):
        video_path, label = self.video_files[idx]
        frames = extract_frames(video_path, frame_rate=self.frames_per_second)
        audio_features = extract_audio_features(video_path, duration=self.audio_duration)

        # Oblicz oczekiwaną liczbę klatek na podstawie czasu trwania audio i fps
        expected_frames = int(self.audio_duration * self.frames_per_second)

        if len(frames) < expected_frames:
            # Dopełnij ostatnią klatką, jeśli brakuje
            if len(frames) > 0:
                padding_needed = expected_frames - len(frames)
                last_frame = frames[-1]
                padding = [last_frame.unsqueeze(0)] * padding_needed
                frames = torch.cat([frames, *padding])
            else:
                # Jeśli nie ma żadnych klatek, stwórz zero tensor o oczekiwanym kształcie
                frames = torch.zeros(expected_frames, 3, 224, 224)
        elif len(frames) > expected_frames:
            # Wybierz losowo 'expected_frames' klatek, jeśli jest ich za dużo
            start_index = random.randint(0, len(frames) - expected_frames)
            frames = frames[start_index : start_index + expected_frames]

        if self.frame_transform:
            frames = self.frame_transform(frames)

        return (frames, audio_features), label

