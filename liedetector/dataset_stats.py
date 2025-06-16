import os

import librosa
import torch
from temp_dataset import *
import matplotlib.pyplot as plt
import numpy as np

def plot_combined_label_distribution(train_labels, valid_labels, test_labels):
    unique = np.unique(np.concatenate([train_labels, valid_labels, test_labels]))

    plt.bar(unique - 0.25, np.array([np.sum(train_labels == u) for u in unique]), width=0.25, label='Train')
    plt.bar(unique, np.array([np.sum(valid_labels == u) for u in unique]), width=0.25, label='Valid')
    plt.bar(unique + 0.25, np.array([np.sum(test_labels == u) for u in unique]), width=0.25, label='Test')

    plt.title('Combined Label Distribution')
    plt.xlabel('Label')
    plt.ylabel('Count')
    plt.legend()
    plt.show()

def plot_waveform(waveform, sample_rate, title="Waveform", axes=None):
    waveform = waveform.numpy()
    num_channels, num_frames = waveform.shape
    time_axis = torch.arange(0, num_frames) / sample_rate
    if axes is None:
        _, axes = plt.subplots(num_channels, 1)
    if num_channels == 1:
        axes = [axes]
    for c in range(num_channels):
        axes[c].plot(time_axis, waveform[c], linewidth=1)
        axes[c].grid(True)
        if num_channels > 1:
            axes[c].set_ylabel(f"Channel {c+1}")

def plot_spectrogram(specgram, title="Spectrogram", ylabel="freq_bin", ax=None):
    if ax is None:
        _, ax = plt.subplots(1, 1)
    if title is not None:
        ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.imshow(specgram)

def plot_faces(faces, title="Faces", ax=None, n_faces=5):
    faces = faces.permute(1, 2, 3, 0)
    faces = faces[:n_faces]

    if ax is None:
        _, ax = plt.subplots(1, n_faces)
    # if title is not None:
    #     ax.set_title(title)
    for a, face in zip(ax, faces):
        a.imshow(face)
        a.axis('off')

def plot_samples_from_datasets(sd, ad, fd, index):
    # Plot Spectrogram
    specgram, _ = sd[index]
    plot_spectrogram(specgram, title=f"Spectrogram Sample {index+1}")

    # Plot Waveform
    waveform, sample_rate = ad[index]
    plot_waveform(waveform, sample_rate, title=f"Waveform Sample {index+1}")

    # Plot Faces
    faces = fd[index]
    plot_faces(faces)
    plt.show()

if __name__ == '__main__':
    dataset_dir = '../datasets/dolos'

    for dir in ['test', 'train', 'valid']:
        data_dir = f'{dataset_dir}/{dir}'

        sd = SpectrogramDataset(data_dir=data_dir)
        ad = AudioDataset(data_dir=data_dir)
        fd = FaceDataset(data_dir=data_dir)

        # train_labels = load_labels(os.path.join(data_dir, 'train'))
        # valid_labels = load_labels(os.path.join(data_dir, 'valid'))
        # test_labels = load_labels(os.path.join(data_dir, 'test'))
        #
        # # Plot combined label distributions
        # plot_combined_label_distribution(train_labels, valid_labels, test_labels)

        # Plot some samples
        for i in range(3):
            plot_samples_from_datasets(sd, ad, fd, i)