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
from typing import List, Optional, Tuple

from torchvision.transforms import v2

LABELS = {
    "truth": 0,
    "lie": 1,
}

class OneModalDataset(Dataset, ABC):
    """Abstract base class for modality-specific datasets."""
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.mp4')]

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, idx):
        pass

class SpectrogramDataset(OneModalDataset):
    """Dataset for loading spectrograms from video files."""
    def __init__(self, data_dir: str):
        super().__init__(data_dir)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        video_path = os.path.join(self.data_dir, self.file_list[idx])
        waveform, sample_rate = torchaudio.load(video_path)
        spectrogram = torchaudio.transforms.Spectrogram()(waveform)
        return spectrogram

class MelSpectrogramDataset(OneModalDataset):
    """Dataset for loading melspectrograms from video files."""
    def __init__(self, data_dir: str):
        super().__init__(data_dir)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        video_path = os.path.join(self.data_dir, self.file_list[idx])
        waveform, sample_rate = torchaudio.load(video_path)
        spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,

        )(waveform)
        return spectrogram

class AudioDataset(OneModalDataset):
    """Dataset for loading raw audio signals from video files."""
    def __init__(self, data_dir: str):
        super().__init__(data_dir)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        video_path = os.path.join(self.data_dir, self.file_list[idx])
        waveform, sample_rate = torchaudio.load(video_path)
        return waveform#, sample_rate

class ImagesDataset(OneModalDataset):
    """Dataset for loading images from video files."""
    def __init__(self, data_dir: str):
        super().__init__(data_dir)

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

class MultiModalDataset(Dataset):
    """Dataset that combines multiple modalities."""
    def __init__(self, labels, *datasets):
        self.datasets = datasets
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.labels[idx], tuple(dataset[idx] for dataset in self.datasets)

def load_labels(data_dir: str):
    filename = os.path.join(data_dir, 'labels.txt')
    with open(filename, 'r') as f:
        data = f.read().splitlines()

    labels = [LABELS[label] for label in data]
    return torch.FloatTensor(labels)

class MultiModalDataModule(pl.LightningDataModule):
    """DataModule for handling multimodal datasets."""
    def __init__(self, data_dir: str, datasets: List[type[OneModalDataset]], batch_size: int = 32):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.datasets = datasets
        self.train_dir = os.path.join(data_dir, 'train')
        self.valid_dir = os.path.join(data_dir, 'valid')
        self.test_dir = os.path.join(data_dir, 'test')
        self.train_labels = load_labels(self.train_dir)
        self.valid_labels = load_labels(self.valid_dir)
        self.test_labels = load_labels(self.test_dir)

    def setup(self, stage: Optional[str] = None):
        if stage == 'fit' or stage is None:
            self.train_dataset = MultiModalDataset(self.train_labels, *[d(self.train_dir) for d in self.datasets])
            self.valid_dataset = MultiModalDataset(self.valid_labels, *[d(self.valid_dir) for d in self.datasets])

        if stage == 'test' or stage is None:
            self.test_dataset = MultiModalDataset(self.test_labels, *[d(self.test_dir) for d in self.datasets])


    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)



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


if __name__ == "__main__":
    data_module = MultiModalDataModule(data_dir='../datasets/dolos', batch_size=32,
                                       datasets=[SpectrogramDataset, AudioDataset, ImagesDataset])
    data_module.setup()

    y, X = data_module.train_dataset[0]
    print([x.shape for x in X])
