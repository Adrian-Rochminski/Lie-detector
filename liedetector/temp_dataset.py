import os
import torch
from matplotlib import pyplot as plt
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from abc import ABC, abstractmethod
import torchaudio
import librosa
import cv2
import numpy as np
import mediapipe as mp
from typing import List, Optional, Tuple
from PIL import Image
from torchvision.transforms import functional as F
import audiomentations
from torchvision.transforms import v2

LABELS = {
    "truth": 0,
    "lie": 1,
}

class OneModalDataset(Dataset, ABC):
    """Abstract base class for modality-specific datasets."""
    def __init__(self, data_dir: str, augmentations: audiomentations.Compose|None):
        self.data_dir = data_dir
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.mp4')]
        self.augment = augmentations

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, idx):
        pass

    def _load_audio(self, idx):
        video_path = os.path.join(self.data_dir, self.file_list[idx])
        waveform, sample_rate = torchaudio.load(video_path)

        if self.augment:
            waveform = self.augment(waveform, sample_rate)
        return waveform, sample_rate

    # def _get_lengths(self):
    #     lengths = []
    #     for file in self.file_list:
    #         video_path = os.path.join(self.data_dir, file)
    #         waveform, sample_rate = torchaudio.load(video_path)
    #         # TODO find better method
    #         spectrogram = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate)(waveform)
    #         lengths.append(spectrogram.shape[2])
    #     return lengths

class SpectrogramDataset(OneModalDataset):
    """Dataset for loading spectrograms from video files."""
    def __init__(self, data_dir: str, augmentations: audiomentations.Compose|None=None):
        super().__init__(data_dir, augmentations)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        waveform, sample_rate = self._load_audio(idx)
        spectrogram = torch.nn.Sequential(
            torchaudio.transforms.Spectrogram(),
            torchaudio.transforms.AmplitudeToDB(),
        )(waveform)
        return spectrogram

class MelSpectrogramDataset(OneModalDataset):
    """Dataset for loading melspectrograms from video files."""
    def __init__(self, data_dir: str, augmentations: audiomentations.Compose|None=None):
        super().__init__(data_dir, augmentations)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        waveform, sample_rate = self._load_audio(idx)
        spectrogram = torch.nn.Sequential(
            torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_mels=32),
            torchaudio.transforms.AmplitudeToDB(),
        )(waveform)
        return spectrogram

class AudioDataset(OneModalDataset):
    """Dataset for loading raw audio signals from video files."""
    def __init__(self, data_dir: str, augmentations: audiomentations.Compose|None=None):
        super().__init__(data_dir, augmentations)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        waveform, sample_rate = self._load_audio(idx)
        return waveform#, sample_rate

class ImagesDataset(OneModalDataset):
    """Dataset for loading images from video files."""
    def __init__(self, data_dir: str, augmentations: audiomentations.Compose|None=None):
        super().__init__(data_dir, augmentations)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        video_path = os.path.join(self.data_dir, self.file_list[idx])
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cap.release()
        frame = v2.Compose([
            v2.ToImage(),
            v2.Grayscale(),
            v2.ToDtype(torch.float32),
        ])(frame)
        return frame

class FaceDataset(OneModalDataset):
    """Dataset for loading sequences of faces from video files."""
    def __init__(self, data_dir: str, target_fps: int = 1):
        super().__init__(data_dir, None)
        self.target_fps = target_fps

        self.mp_face_detection = mp.solutions.face_detection
        self.face_detector = self.mp_face_detection.FaceDetection(min_detection_confidence=0.5)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        video_path = os.path.join(self.data_dir, self.file_list[idx])
        face_frames = self._extract_faces_from_video(video_path)
        if face_frames:
            face_video = torch.cat([v2.Compose([
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True)
            ])(frame).unsqueeze(0) for frame in face_frames])
            return face_video
        else:
            return torch.tensor([])

    def _extract_faces_from_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        extraction_interval = int(frame_rate / self.target_fps) if self.target_fps > 0 else 1
        frame_number = 0
        face_frames = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_number % extraction_interval == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_detector.process(rgb_frame)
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
        return face_frames

class MultiModalDataset(Dataset):
    """Dataset that combines multiple modalities."""
    def __init__(self, labels, *datasets: [OneModalDataset]):
        self.datasets = datasets
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        label = self.labels[idx]
        items = [dataset[idx] for dataset in self.datasets]
        return label, *items

def load_labels(data_dir: str):
    filename = os.path.join(data_dir, 'labels.txt')
    with open(filename, 'r') as f:
        data = f.read().splitlines()

    labels = [LABELS[label] for label in data]
    return torch.FloatTensor(labels)


def custom_collate(batch):
    labels = torch.stack([item[0] for item in batch])
    data = []
    n_modal = len(batch[0])
    for i in range(1, n_modal):
        data.append([item[i] for item in batch])
    return labels, data


class MultiModalDataModule(pl.LightningDataModule):
    """DataModule for handling multimodal datasets."""
    def __init__(self, data_dir: str, datasets: List[type[OneModalDataset]],
                 batch_size: int = 32, num_workers: int = 0,
                 augment: audiomentations.Compose = None):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.datasets = datasets
        self.augment = augment
        self.train_dir = os.path.join(data_dir, 'train')
        self.valid_dir = os.path.join(data_dir, 'valid')
        self.test_dir = os.path.join(data_dir, 'test')
        self.train_labels = load_labels(self.train_dir)
        self.valid_labels = load_labels(self.valid_dir)
        self.test_labels = load_labels(self.test_dir)

    def setup(self, stage: Optional[str] = None):
        if stage == 'fit' or stage is None:
            self.train_dataset = MultiModalDataset(self.train_labels, *[d(self.train_dir, augmentations=self.augment) for d in self.datasets])
            self.valid_dataset = MultiModalDataset(self.valid_labels, *[d(self.valid_dir, augmentations=None) for d in self.datasets])

        if stage == 'test' or stage is None:
            self.test_dataset = MultiModalDataset(self.test_labels, *[d(self.test_dir, augmentations=None) for d in self.datasets])


    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, collate_fn=custom_collate)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size,
                          num_workers=self.num_workers, collate_fn=custom_collate)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size,
                          num_workers=self.num_workers, collate_fn=custom_collate)



def plot_waveform(waveform, sr, title="Waveform", ax=None):
    waveform = waveform.numpy()

    num_channels, num_frames = waveform.shape
    time_axis = torch.arange(0, num_frames) / sr

    if ax is None:
        _, ax = plt.subplots(num_channels, 1, figsize=(15, 5))
    if num_channels == 1:
        ax.plot(time_axis, waveform[0], linewidth=1)
    else:
        ax[0].plot(time_axis, waveform[0], linewidth=1)
    ax.grid(True)
    ax.set_xlim([0, time_axis[-1]])
    ax.set_title(title)

def plot_spectrogram(specgram, title=None, ylabel="freq_bin", ax=None):
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(15, 5))
    if title is not None:
        ax.set_title(title)
    ax.set_ylabel(ylabel)
    specgram = specgram.numpy()
    specgram = librosa.power_to_db(np.abs(specgram))
    ax.imshow(specgram, origin="lower", aspect="auto", interpolation="nearest")

def plot_samples(dataset, num_samples=3):
    """Plot samples from the dataset."""
    fig, axes = plt.subplots(num_samples, 1, figsize=(15, 10))
    for i in range(num_samples):
        sample = dataset[i]
        if isinstance(sample, torch.Tensor):
            if sample.dim() == 3:  # Spectrogram
                plot_spectrogram(sample[0], title=f"Sample {i+1}", ax=axes[i])
            elif sample.dim() == 2:  # Audio waveform
                waveform, sr = sample[0]
                plot_waveform(waveform, sr, title=f"Sample {i+1}", ax=axes[i])
        elif isinstance(sample, np.ndarray):  # Image
            axes[i].imshow(sample)
            axes[i].axis('off')
    plt.tight_layout()
    plt.show()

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


# if __name__ == "__main__":
    # data_module = MultiModalDataModule(data_dir='../datasets/dolos', batch_size=32,
    #                                    datasets=[SpectrogramDataset, AudioDataset, ImagesDataset, FaceDataset])
    # data_module.setup()
    #
    # y, X = data_module.train_dataset[0]
    # print([x.shape for x in X])

    # ds = FaceDataset('../datasets/dolos/train')
    # tensor_to_gif(ds[0], 'face.gif')

    # ds = MelSpectrogramDataset('../datasets/dolos/train')
    # plot_samples(ds)
