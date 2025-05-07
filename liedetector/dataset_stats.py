import os
import torch
from sklearn.model_selection import train_test_split
from torchvision.transforms import v2
from dataset import VideoFrameDataset, VideoSpectrogramDataset, VideoFaceDetectionDataset, load_video_data
import matplotlib.pyplot as plt
import numpy as np

def plot_label_distribution(labels, title):
    unique, counts = np.unique(labels, return_counts=True)
    plt.bar(unique, counts)
    plt.title(title)
    plt.xlabel('Label')
    plt.ylabel('Count')
    plt.show()

def plot_sample_images(dataset, indices, title, num_samples=5):
    plt.figure(figsize=(10, 6))
    plt.suptitle(title)
    for i, idx in enumerate(indices[:num_samples]):
        image, _ = dataset[idx]
        plt.subplot(1, num_samples, i+1)
        plt.imshow(image.permute(1, 2, 0))
        plt.axis('off')
    plt.show()


if __name__ == '__main__':
    video_folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets/dolos")
    target_fps = 2
    target_resolution = (224, 224)
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(dtype=torch.float32, scale=True)
    ])

    data = load_video_data(video_folder, load_frames=False, load_spectrograms=True, load_faces=True, limit=None)

    # Split indices once
    indices = np.arange(len(data['spectrograms']))
    train_val_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42)
    train_indices, val_indices = train_test_split(train_val_indices, test_size=0.25, random_state=42)

    # Create datasets
    face_dataset = VideoFaceDetectionDataset(data=data['faces'], transform=transform, min_face_size=80, device='cpu')
    spectrogram_dataset = VideoSpectrogramDataset(data=data['spectrograms'], transform=transform)

    # Extract labels for visualization
    all_labels = [label for _, label in spectrogram_dataset]
    train_labels = [all_labels[i] for i in train_indices]
    val_labels = [all_labels[i] for i in val_indices]
    test_labels = [all_labels[i] for i in test_indices]

    # Plot label distributions
    plot_label_distribution(all_labels, 'Label Distribution - Whole Dataset')
    plot_label_distribution(train_labels, 'Label Distribution - Train Set')
    plot_label_distribution(val_labels, 'Label Distribution - Validation Set')
    plot_label_distribution(test_labels, 'Label Distribution - Test Set')

    # Plot sample images
    plot_sample_images(spectrogram_dataset, train_indices, 'Sample Images - Train Set')
    plot_sample_images(spectrogram_dataset, val_indices, 'Sample Images - Validation Set')
    plot_sample_images(spectrogram_dataset, test_indices, 'Sample Images - Test Set')
