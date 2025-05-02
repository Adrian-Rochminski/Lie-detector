import os
import random

import cv2
import numpy as np
import pytorch_lightning as L
import torch
from liedetector.models import VideoClassificationNN, DataModule
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CometLogger
from liedetector.dataset import CombinedDataset, extract_frames, FaceAudioDataset
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageDraw

DEFAULT_OUTPUT_FOLDER =  os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"datasets/dolos")
LABELS = {"truth": 0, "deception": 1}

def visualize_face_detections(dataset, num_examples=5):
    for i in range(min(num_examples, len(dataset))):
        (original_frames, audio_features, face_patches), label = dataset[i]
        video_path, _ = dataset.video_files[i]
        frames_np_original = extract_frames(video_path, frame_rate=dataset.frames_per_second)
        expected_frames = int(dataset.audio_duration * dataset.frames_per_second)

        if len(frames_np_original) > expected_frames:
            frames_np_original = frames_np_original[:expected_frames]
        elif len(frames_np_original) < expected_frames and frames_np_original:
            last_frame = frames_np_original[-1]
            padding = [last_frame] * (expected_frames - len(frames_np_original))
            frames_np_original = frames_np_original + padding
        elif not frames_np_original:
            frames_np_original = [np.zeros((224, 224, 3), dtype=np.uint8)] * expected_frames

        print(f"\nPrzykład {i + 1}, Etykieta: {label} ({list(LABELS.keys())[list(LABELS.values()).index(label)]})")
        num_faces_extracted = face_patches.shape[0]
        print(f"  Liczba wyciągniętych sekwencji twarzy: {num_faces_extracted}")

        if len(frames_np_original) > 0:
            # Wybierz losowy indeks klatki do wizualizacji
            frame_index = random.randint(0, len(frames_np_original) - 1)
            frame_np = frames_np_original[frame_index].permute(1, 2, 0).numpy().astype(np.uint8)
            frame_pil = Image.fromarray(frame_np)
            draw = ImageDraw.Draw(frame_pil)

            # Wykryj twarze na oryginalnej klatce
            face_detector = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
            h, w = frame_np.shape[:2]
            blob = cv2.dnn.blobFromImage(frame_np, 1.0, (300, 300), (104.0, 177.0, 123.0))
            face_detector.setInput(blob)
            detections = face_detector.forward()
            for i_det in range(detections.shape[2]):
                confidence = detections[0, 0, i_det, 2]
                if confidence > 0.5:
                    box = detections[0, 0, i_det, 3:7] * np.array([w, h, w, h])
                    (startX, startY, endX, endY) = box.astype("int")
                    draw.rectangle(((startX, startY), (endX, endY)), outline=(0, 255, 0), width=2)

            frame_pil.show(title=f"Przykład {i + 1} - Oryginalna Klatka z Wykrytymi Twarzami")

            if num_faces_extracted > 0:
                face_tensor = face_patches[frame_index].cpu().permute(1, 2, 0)
                face_pil = T.ToPILImage()(face_tensor)
                face_pil.show(title=f"Przykład {i + 1} - Wycięta Twarz (Klatka {frame_index})")
            else:
                print("  Nie wykryto twarzy w tej sekwencji.")
        else:
            print("  Brak klatek do wizualizacji.")

if __name__ == '__main__':
    data_module = DataModule(video_folder=DEFAULT_OUTPUT_FOLDER, batch_size=16, audio_duration=5)
    data_module.setup()

    frame_transform = T.Compose([
        T.Resize((224, 224)),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    #
    # full_dataset = CombinedDataset(
    #     video_folder=DEFAULT_OUTPUT_FOLDER,
    #     label_mapping=LABELS,
    #     frames_per_second=16,
    #     frame_transform=frame_transform,
    #     audio_duration=5
    # )
    #
    # num_videos_loaded = len(full_dataset)
    # total_frames_extracted = 0
    # total_audio_features_extracted = 0
    # videos_with_audio = 0
    # videos_without_audio = 0
    #
    # print(f"Ładowanie statystyk z {num_videos_loaded} filmów...")
    #
    # for i in range(len(full_dataset)):
    #     (frames, audio_features), label = full_dataset[i]
    #     total_frames_extracted += frames.shape[0]
    #     if audio_features.ndim == 3 and audio_features.shape[1] > 0 and audio_features.shape[2] > 0:
    #         total_audio_features_extracted += 1  # Liczymy jako jeden zestaw cech na film
    #         videos_with_audio += 1
    #     else:
    #         videos_without_audio += 1
    #
    # print("\n--- Statystyki Datasetu ---")
    # print(f"Liczba wczytanych filmów: {num_videos_loaded}")
    # print(f"Łączna liczba wyciągniętych klatek: {total_frames_extracted}")
    # print(f"Liczba filmów z wyciągniętymi cechami audio: {videos_with_audio}")
    # print(f"Liczba filmów bez ścieżki audio lub z problemami: {videos_without_audio}")
    #
    # if num_videos_loaded > 0:
    #     average_frames_per_video = total_frames_extracted / num_videos_loaded
    #     print(f"Średnia liczba klatek na film: {average_frames_per_video:.2f}")
    #
    #     if videos_with_audio > 0:
    #         average_audio_per_video = videos_with_audio / num_videos_loaded
    #         print(f"Procent filmów z wyciągniętymi cechami audio: {average_audio_per_video * 100:.2f}%")
    #     else:
    #         print("Nie wyciągnięto cech audio z żadnego filmu.")
    # else:
    #     print("Nie wczytano żadnych filmów.")

    face_audio_dataset = FaceAudioDataset(
        video_folder=DEFAULT_OUTPUT_FOLDER,
        label_mapping=LABELS,
        frames_per_second=16,
        frame_transform=frame_transform,
        audio_duration=5
    )
    print(f"\nLiczba próbek w FaceAudioDataset: {len(face_audio_dataset)}")

    total_frames_extracted_face = 0
    total_audio_features_extracted_face = 0
    total_face_patches_extracted = 0
    videos_with_audio_face = 0
    videos_without_audio_face = 0
    num_videos_face = len(face_audio_dataset)

    print(f"\nŁadowanie statystyk z FaceAudioDataset ({num_videos_face} filmów)...")

    for i in range(num_videos_face):
        (frames, audio_features, face_patches), label = face_audio_dataset[i]
        total_frames_extracted_face += frames.shape[0]
        total_face_patches_extracted += face_patches.shape[0]
        if audio_features.ndim == 3 and audio_features.shape[1] > 0 and audio_features.shape[2] > 0:
            total_audio_features_extracted_face += 1
            videos_with_audio_face += 1
        else:
            videos_without_audio_face += 1

    print("\n--- Statystyki FaceAudioDataset ---")
    print(f"Liczba wczytanych filmów: {num_videos_face}")
    print(f"Łączna liczba wyciągniętych klatek: {total_frames_extracted_face}")
    print(f"Łączna liczba wyciągniętych sekwencji twarzy: {total_face_patches_extracted}")
    print(f"Liczba filmów z wyciągniętymi cechami audio: {videos_with_audio_face}")
    print(f"Liczba filmów bez ścieżki audio lub z problemami: {videos_without_audio_face}")

    model = VideoClassificationNN(learning_rate=1e-4, num_classes=2, frames_per_clip=16)
    #
    # logger = CometLogger(
    #     api_key="lliw2sljNWoBqtmqb9KztyYsG",
    #     project="lie-detection"
    # )
    #
    # early_stopping_callback = EarlyStopping(monitor='val_loss', patience=10)
    # model_checkpoint_callback = ModelCheckpoint(
    #     monitor='val_loss',
    #     dirpath='video_checkpoints',
    #     filename='video-{epoch:02d}-{val_loss:.2f}',
    #     save_top_k=1,
    #     mode='min',
    #     save_last=True,
    # )
    #
    # trainer = L.Trainer(
    #     max_epochs=100,
    #     accelerator="auto",
    #     devices=1 if torch.cuda.is_available() else 1,
    #     callbacks=[early_stopping_callback, model_checkpoint_callback],
    #     logger=logger,
    # )
    #
    # trainer.fit(model,
    #             train_dataloaders=data_module.train_dataloader(),
    #             val_dataloaders=data_module.val_dataloader())
    #
    # trainer.test(dataloaders=data_module.test_dataloader())
