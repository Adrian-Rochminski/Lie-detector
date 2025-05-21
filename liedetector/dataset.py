import torch
import numpy as np
import librosa
import librosa.display
import os
import cv2
from PIL import Image
from librosa.feature import melspectrogram
from moviepy.video.io.VideoFileClip import VideoFileClip
from torch.utils.data import Dataset
import mediapipe as mp
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import torchvision
from torchvision.transforms import functional as F

def tensor_to_gif(tensor, path, duration=120, loop=1):
    tensor = tensor.cpu()
    
    frames = []
    for t in range(tensor.shape[0]):
        frame = tensor[t]
        pil_img = F.to_pil_image(frame)
        frames.append(pil_img)
    
    if frames:
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=loop
        )

def extract_audio_features(video_path, sample_rate=22050, duration=None):
    """Wyciąga mel-spektrogram z pliku wideo."""
    try:
        video = VideoFileClip(video_path)
        audio = video.audio
        if audio is None:
            print(f"Wideo nie zawiera ścieżki audio: {video_path}")
            return torch.zeros(1, 128, 87)

        audio_array = audio.to_soundarray(fps=sample_rate)
        if duration is not None:
            audio_array = audio_array[:int(duration * sample_rate)]

        if audio_array.ndim > 1:
            audio_mono = np.mean(audio_array, axis=1, keepdims=False)
        else:
            audio_mono = audio_array

        mel_spectrogram = librosa.feature.melspectrogram(y=audio_mono, sr=sample_rate, n_fft=2048, hop_length=512, n_mels=128)
        mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
        mel_spectrogram = np.expand_dims(mel_spectrogram, axis=0)
        video.close()
        return torch.tensor(mel_spectrogram, dtype=torch.float32)

    except ImportError:
        print("Biblioteka MoviePy nie jest zainstalowana. Nie można wyodrębnić dźwięku.")
        return torch.zeros(1, 128, 87)
    except Exception as e:
        print(f"Wystąpił błąd podczas wyodrębniania dźwięku z {video_path}: {e}")
        return torch.zeros(1, 128, 87)

def load_video_data(video_folder, load_frames=True, load_spectrograms=True, load_faces=True, target_fps=4, sample_rate=22050, duration=None, min_face_size=20, device='cpu', limit=None):
    """Wczytuje dane z plików wideo i zwraca je w postaci słownika."""
    video_files = [f for f in os.listdir(video_folder) if f.endswith(('.mp4', '.avi', '.mov'))]
    frames_data, spectrograms_data, faces_data = [], [], []
    
    # Initialize MediaPipe Face Detection
    mp_face_detection = mp.solutions.face_detection
    face_detector = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

    for i, video_file in enumerate(tqdm(video_files)):
        if limit is not None and i > limit:
            break

        video_path = os.path.join(video_folder, video_file)
        label = 1 if "truth" in os.path.basename(video_path) else 0
        face_frames = []

        if load_frames:
            cap = cv2.VideoCapture(video_path)
            frame_rate = cap.get(cv2.CAP_PROP_FPS)
            extraction_interval = int(frame_rate / target_fps) if target_fps > 0 else 1
            frame_number = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_number % extraction_interval == 0:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    resized_frame = cv2.resize(frame, (224, 224))
                    frames_data.append((resized_frame, label))
                frame_number += 1
            cap.release()

        if load_spectrograms:
            spectrogram = extract_audio_features(video_path, sample_rate, duration)
            if spectrogram is not None and spectrogram.shape[2] > 1:
                spectrograms_data.append((spectrogram, label))

        if load_faces:
            cap = cv2.VideoCapture(video_path)
            frame_rate = cap.get(cv2.CAP_PROP_FPS)
            extraction_interval = int(frame_rate / target_fps) if target_fps > 0 else 1
            frame_number = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_number % extraction_interval == 0:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # MediaPipe face detection
                    results = face_detector.process(rgb_frame)
                    if results.detections:
                        for detection in results.detections:
                            bboxC = detection.location_data.relative_bounding_box
                            ih, iw, _ = rgb_frame.shape
                            x = int(bboxC.xmin * iw)
                            y = int(bboxC.ymin * ih)
                            w = int(bboxC.width * iw)
                            h = int(bboxC.height * ih)
                            
                            # Add margin
                            margin_percent = 0.1
                            margin_x = int(w * margin_percent)
                            margin_y = int(h * margin_percent)
                            start_x = max(0, x - margin_x)
                            start_y = max(0, y - margin_y)
                            end_x = min(rgb_frame.shape[1], x + w + margin_x)
                            end_y = min(rgb_frame.shape[0], y + h + margin_y)
                            
                            cropped_face = Image.fromarray(rgb_frame[start_y:end_y, start_x:end_x])
                            target_size = (128, 128)
                            resized_face = cropped_face.resize(target_size)
                            face_frames.append(resized_face)
                        
                frame_number += 1
            cap.release()
            
            if face_frames:
                face_video = torch.cat([torchvision.transforms.ToTensor()(frame).unsqueeze(0) for frame in face_frames])
                faces_data.append((face_video, label, len(face_frames)))

    return {
        'frames': frames_data if load_frames else [],
        'spectrograms': spectrograms_data if load_spectrograms else [],
        'faces': faces_data if load_faces else []
    }


class VideoSpectrogramDataset(Dataset):
    def __init__(self, video_folder=None, data=None, transform=None, sample_rate=22050, duration=None):
        """
        Args:
            video_folder (string): Ścieżka do folderu zawierającego pliki wideo.
            transform (callable, optional): Opcjonalne transformacje do zastosowania na spektrogramach.
            sample_rate (int): Częstotliwość próbkowania dźwięku.
            duration (float, optional): Maksymalny czas trwania dźwięku do wyciągnięcia (w sekundach).
        """
        self.duration = duration
        self.sample_rate = sample_rate
        if data:
            self.data = data['frames']
        else:
            self.video_folder = video_folder
            self.video_files = [f for f in os.listdir(video_folder) if f.endswith(('.mp4', '.avi', '.mov'))]
            self.data = self._load_data()
        self.transform = transform
        self._calculate_statistics()
        self._show_sample_spectrograms(5)

    def _load_data(self):
        """Ładuje dane (spektrogramy i labele) z wszystkich filmów w folderze."""
        dataset = []
        print('Ładowanie video i tworzenie spektrogramów ')
        for video_file in tqdm(self.video_files):
            video_path = os.path.join(self.video_folder, video_file)
            spectrogram = extract_audio_features(video_path, self.sample_rate, self.duration)
            if spectrogram is not None and spectrogram.shape[2] > 1: # Sprawdź, czy spektrogram nie jest zerowy i ma sensowny kształt
                label = 1 if "truth" in os.path.basename(video_path) else 0
                dataset.append((spectrogram, label))
        return dataset

    def _calculate_statistics(self):
        self.total_spectrograms = len(self.data)
        self.label_counts = {0: 0, 1: 0}
        self.spectrogram_shapes = set()
        for spec, label in self.data:
            self.label_counts[label] += 1
            self.spectrogram_shapes.add(spec.shape)
        print(f"Wygenerowano łącznie {self.total_spectrograms} spektrogramów.")
        print(f"Liczba spektrogramów z labelką 'deception' (0): {self.label_counts[0]}")
        print(f"Liczba spektrogramów z labelką 'truth' (1): {self.label_counts[1]}")
        print(f"Różne kształty spektrogramów w datasetcie: {self.spectrogram_shapes}")

    def _show_sample_spectrograms(self, num_samples=5):
        """Wyświetla kilka przykładowych spektrogramów z datasetu."""
        if not self.data:
            return

        sample_indices = random.sample(range(len(self.data)), min(num_samples, len(self.data)))
        sample_data = [self.data[i] for i in sample_indices]

        print(f"\nPrzykładowe {len(sample_data)} spektrogramów:")
        fig, axes = plt.subplots(1, len(sample_data), figsize=(15, 3))
        for i, (spectrogram, label) in enumerate(sample_data):
            librosa.display.specshow(spectrogram[0], sr=self.sample_rate, hop_length=512, x_axis='time',
                                     y_axis='mel', ax=axes[i])
            axes[i].axis('off')
        plt.tight_layout()
        plt.show()

    def __len__(self):
        """Zwraca rozmiar datasetu."""
        return len(self.data)

    def __getitem__(self, idx):
        """Pobiera próbkę z datasetu na danym indeksie."""
        spectrogram, label = self.data[idx]
        if self.transform:
            spectrogram = self.transform(spectrogram)
        return spectrogram, label

class VideoFrameDataset(Dataset):
    def __init__(self, video_folder=None, data=None, target_fps=1, transform=None, target_resolution=(224, 224)):
        """
        Args:
            video_folder (string): Ścieżka do folderu zawierającego pliki wideo.
            target_fps (int): Liczba klatek na sekundę do wyciągnięcia z każdego filmu.
            transform (callable, optional): Opcjonalne transformacje do zastosowania na obrazach.
            target_resolution (tuple): Docelowa rozdzielczość obrazów (wysokość, szerokość).
        """
        self.target_fps = target_fps
        self.target_resolution = target_resolution
        if data:
            self.data = data['frames']
        else:
            self.video_folder = video_folder
            self.video_files = [f for f in os.listdir(video_folder) if f.endswith(('.mp4', '.avi', '.mov'))]
            self.data = self._load_data()
        self.transform = transform
        self._calculate_statistics()
        self._show_sample_images(5)

    def _extract_frames_from_video(self, video_path):
        """Wyciąga klatki z filmu z zadaną liczbą klatek na sekundę i zmienia ich rozmiar."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], None

        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        extraction_interval = int(frame_rate / self.target_fps) if self.target_fps > 0 else 1
        frames = []
        frame_number = 0
        label = 1 if "truth" in os.path.basename(video_path) else 0  # 1 dla truth, 0 dla deception

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_number % extraction_interval == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Konwersja do RGB
                resized_frame = cv2.resize(frame, self.target_resolution) # Zmiana rozmiaru
                frames.append(resized_frame)
            frame_number += 1

        cap.release()
        return frames, label

    def _load_data(self):
        """Ładuje dane z wszystkich filmów w folderze."""
        dataset = []
        print('Ładowanie wideo ')
        for video_file in tqdm(self.video_files):
            video_path = os.path.join(self.video_folder, video_file)
            frames, label = self._extract_frames_from_video(video_path)
            for frame in frames:
                dataset.append((frame, label))
        return dataset

    def _calculate_statistics(self):
        self.total_frames_extracted = len(self.data)
        self.label_counts = {0: 0, 1: 0}
        for _, label in self.data:
            self.label_counts[label] += 1
        print(f"Wyciągnięto łącznie {self.total_frames_extracted} obrazów.")
        print(f"Liczba obrazów z labelką 'deception' (0): {self.label_counts[0]}")
        print(f"Liczba obrazów z labelką 'truth' (1): {self.label_counts[1]}")

    # def _calculate_statistics(self):
    #     """Oblicza statystyki datasetu."""
    #     self.clip_count = len(self.video_files)
    #     self.total_frames_extracted = len(self.data)
    #     self.label_counts = {0: 0, 1: 0}
    #     self.frames_per_clip = []
    #
    #     clip_frame_counts = {}
    #     for video_file in self.video_files:
    #         video_path = os.path.join(self.video_folder, video_file)
    #         cap = cv2.VideoCapture(video_path)
    #         if cap.isOpened():
    #             frame_rate = cap.get(cv2.CAP_PROP_FPS)
    #             total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    #             extraction_interval = int(frame_rate / self.target_fps) if self.target_fps > 0 else 1
    #             num_extracted_frames = (total_frames // extraction_interval) + (1 if total_frames % extraction_interval != 0 else 0) if extraction_interval > 0 else total_frames
    #             self.frames_per_clip.append(num_extracted_frames)
    #             label = 1 if "truth" in os.path.basename(video_path) else 0
    #             self.label_counts[label] += num_extracted_frames
    #             cap.release()
    #
    #     self.avg_frames_per_clip = sum(self.frames_per_clip) / len(self.frames_per_clip) if self.frames_per_clip else 0
    #
    #     print(f"Przetworzono {self.clip_count} klipów wideo.")
    #     print(f"Wyciągnięto łącznie {self.total_frames_extracted} obrazów.")
    #     print(f"Liczba obrazów z labelką 'deception' (0): {self.label_counts[0]}")
    #     print(f"Liczba obrazów z labelką 'truth' (1): {self.label_counts[1]}")
    #     print(f"Średnia liczba klatek na klip: {self.avg_frames_per_clip:.2f}")

    def _show_sample_images(self, num_samples=5):
        """Wyświetla kilka przykładowych zdjęć z datasetu."""
        if not self.data:
            return

        sample_indices = random.sample(range(len(self.data)), min(num_samples, len(self.data)))
        sample_data = [self.data[i] for i in sample_indices]

        print(f"\nPrzykładowe {len(sample_data)} zdjęć:")
        fig, axes = plt.subplots(1, len(sample_data), figsize=(15, 3))
        for i, (img, label) in enumerate(sample_data):
            axes[i].imshow(img)
            axes[i].set_title(f"Label: {label}")
            axes[i].axis('off')
        plt.show()

    def __len__(self):
        """Zwraca rozmiar datasetu."""
        return len(self.data)

    def __getitem__(self, idx):
        """Pobiera próbkę z datasetu na danym indeksie."""
        image, label = self.data[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

class VideoFaceDetectionDataset(Dataset):
    def __init__(self, video_folder=None, data=None, target_fps=1, transform=None, min_face_size=20, device='cpu'):
        """
        Args:
            video_folder (string): Ścieżka do folderu zawierającego pliki wideo.
            target_fps (int): Liczba klatek na sekundę do wyciągnięcia z każdego filmu.
            transform (callable, optional): Opcjonalne transformacje do zastosowania na wyciętych twarzach.
            min_face_size (int): Minimalny rozmiar wykrywanej twarzy w pikselach.
            device (string): Urządzenie, na którym ma działać model MTCNN ('cpu' lub 'cuda').
        """
        self.target_fps = target_fps
        self.min_face_size = min_face_size
        if data:
            self.data = data['faces']
        else:
            self.video_folder = video_folder
            self.device = device
            self.video_files = [f for f in os.listdir(video_folder) if f.endswith(('.mp4', '.avi', '.mov'))]
            self.data = self._load_data()
        self.transform = transform
        self._show_sample_faces(5)

    def _extract_frames_and_detect_faces(self, video_path):
        # Initialize MediaPipe Face Detection
        mp_face_detection = mp.solutions.face_detection
        face_detection = mp_face_detection.FaceDetection(
            model_selection=1,  # 0 for short-range, 1 for full-range detection
            min_detection_confidence=0.5
        )
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        extraction_interval = int(frame_rate / self.target_fps) if self.target_fps > 0 else 1
        frames_with_faces = []
        frame_number = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_number % extraction_interval == 0:
                # Convert BGR to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process the image with MediaPipe
                results = face_detection.process(rgb_frame)
                
                # Check if any faces were detected
                if results.detections:
                    for detection in results.detections:
                        # Get bounding box coordinates
                        bboxC = detection.location_data.relative_bounding_box
                        ih, iw, _ = rgb_frame.shape
                        
                        # Convert relative coordinates to absolute
                        x = int(bboxC.xmin * iw)
                        y = int(bboxC.ymin * ih)
                        w = int(bboxC.width * iw)
                        h = int(bboxC.height * ih)
                        
                        # Add margin
                        margin_percent = 0.1
                        margin_x = int(w * margin_percent)
                        margin_y = int(h * margin_percent)
                        start_x = max(0, x - margin_x)
                        start_y = max(0, y - margin_y)
                        end_x = min(rgb_frame.shape[1], x + w + margin_x)
                        end_y = min(rgb_frame.shape[0], y + h + margin_y)
                        
                        # Crop, convert to PIL Image, and resize
                        cropped_face = Image.fromarray(rgb_frame[start_y:end_y, start_x:end_x])
                        target_size = (224, 224)
                        resized_face = cropped_face.resize(target_size)
                        frames_with_faces.append(resized_face)

            frame_number += 1

        cap.release()
        
        return frames_with_faces

    def _load_data(self):
        """Ładuje dane z wszystkich filmów w folderze, wyciąga klatki i wykrywa twarze."""
        dataset = []
        print('Ładowanie wideo i wykrywanie twarzy ')
        for video_file in tqdm(self.video_files):
            video_path = os.path.join(self.video_folder, video_file)
            detected_faces = self._extract_frames_and_detect_faces(video_path)
            for face in detected_faces:
                dataset.append((face, 1)) # Etykieta 1 oznacza, że wykryto twarz
        return dataset

    def _show_sample_faces(self, num_samples=5):
        """Wyświetla kilka przykładowych wykrytych twarzy z datasetu."""
        if not self.data:
            return

        sample_indices = random.sample(range(len(self.data)), min(num_samples, len(self.data)))
        sample_data = [self.data[i] for i in sample_indices]

        print(f"\nPrzykładowe {len(sample_data)} wykryte twarze z wideo:")
        fig, axes = plt.subplots(1, len(sample_data), figsize=(15, 3))
        for i, (face_video, label, _) in enumerate(sample_data):
            face_img = face_video[0].permute(1, 2, 0).numpy()[..., :3]
            axes[i].imshow(face_img)
            axes[i].set_title(f"Wykryto: {label}")
            axes[i].axis('off')
        plt.show()

    def __len__(self):
        """Zwraca rozmiar datasetu (liczbę wykrytych twarzy)."""
        return len(self.data)

    def __getitem__(self, idx):
        """Pobiera próbkę z datasetu na danym indeksie."""
        face_video, label, seq_len = self.data[idx]
        if self.transform:
            face_video = self.transform(face_video)
        return face_video, label, seq_len