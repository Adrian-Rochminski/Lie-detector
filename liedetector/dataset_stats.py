from temp_dataset import *
import matplotlib.pyplot as plt
import numpy as np
import torch

def plot_label_distribution(labels, title, ax=None):
    unique, counts = np.unique(labels, return_counts=True)
    if ax is None:
        fig, ax = plt.subplots()
    ax.bar(unique, counts)
    ax.set_title(title)
    ax.set_xlabel('Label')
    ax.set_ylabel('Frequency')


def plot_combined_label_distribution(train_labels, valid_labels, test_labels):
    fig, axes = plt.subplots(1, 3)

    plot_label_distribution(train_labels, "Train Label Distribution", axes[0])
    plot_label_distribution(valid_labels, "Validation Label Distribution", axes[1])
    plot_label_distribution(test_labels, "Test Label Distribution", axes[2])

    plt.tight_layout()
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
    for a, face in zip(ax, faces):
        a.imshow(face)
        a.axis('off')

def plot_samples_from_datasets(sd, ad, fd, index):
    fig, axes = plt.subplots(2, 1)

    # Plot Waveform
    waveform, sample_rate = ad[index]
    plot_waveform(waveform, sample_rate, title=f"Waveform Sample {index+1}", axes=axes[0])

    # Plot Spectrogram
    specgram, _ = sd[index]
    plot_spectrogram(specgram, title=f"Spectrogram Sample {index+1}", ax=axes[1])

    # Plot Faces
    faces = fd[index]
    plot_faces(faces, ax=None)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    dataset_dir = '../datasets/dolos'

    train_labels = load_labels(os.path.join(dataset_dir, 'train'))
    valid_labels = load_labels(os.path.join(dataset_dir, 'valid'))
    test_labels = load_labels(os.path.join(dataset_dir, 'test'))

    plot_combined_label_distribution(train_labels, valid_labels, test_labels)

    for dir in ['test', 'train', 'valid']:
        data_dir = f'{dataset_dir}/{dir}'

        sd = SpectrogramDataset(data_dir=data_dir)
        ad = AudioDataset(data_dir=data_dir, force_mono=True)
        fd = FaceDataset(data_dir=data_dir)

        for i in range(3):
            plot_samples_from_datasets(sd, ad, fd, i)
