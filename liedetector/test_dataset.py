import os
from torchvision import transforms
from dataset import VideoFrameDataset, VideoSpectrogramDataset, VideoFaceDetectionDataset

if __name__ == '__main__':
    video_folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"datasets/dolos")
    target_fps = 2
    target_resolution = (224, 224)
    transform = transforms.Compose([
    ])

    from torch.utils.data import DataLoader

    video_dataset = VideoFrameDataset(video_folder, target_fps, transform, target_resolution)

    dataloader = DataLoader(video_dataset, batch_size=4, shuffle=True)

    for batch_idx, (data, target) in enumerate(dataloader):
        print(f"Batch {batch_idx}: Data shape = {data.shape}, Target shape = {target.shape}")
        if batch_idx == 0:
            break

    face_dataset = VideoFaceDetectionDataset(video_folder, transform=transform, min_face_size=80, device='cpu')
    print(f"Liczba wykrytych twarzy w datasecie: {len(face_dataset)}")

    dataloader = DataLoader(face_dataset, batch_size=4, shuffle=True)

    for batch_idx, (data, target) in enumerate(dataloader):
        print(f"Batch {batch_idx}: Data shape = {data.shape}, Target shape = {target.shape}")
        if batch_idx == 0:
            break

    spectrogram_dataset = VideoSpectrogramDataset(video_folder, transform=transform)

    dataloader = DataLoader(spectrogram_dataset, batch_size=4, shuffle=True)

