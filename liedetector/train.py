import os
import pytorch_lightning as L
import torch
from liedetector.models import VideoClassificationNN, DataModule
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CometLogger
from liedetector.dataset import CombinedDataset, FaceDetectionDataset
import torchvision.transforms as T
from torch.utils.data import DataLoader

DEFAULT_OUTPUT_FOLDER =  os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"datasets/dolos")
LABELS = {"truth": 0, "deception": 1}

if __name__ == '__main__':

    if __name__ == '__main__':
        data_module = DataModule(video_folder=DEFAULT_OUTPUT_FOLDER, batch_size=16, audio_duration=5)
        data_module.setup()

        frame_transform = T.Compose([
            T.Resize((224, 224)),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        full_dataset = CombinedDataset(
            video_folder=DEFAULT_OUTPUT_FOLDER,
            label_mapping=LABELS,
            frames_per_second=16,
            frame_transform=frame_transform,
            audio_duration=5
        )

        num_videos_loaded = len(full_dataset)
        total_frames_extracted = 0
        total_audio_features_extracted = 0
        videos_with_audio = 0
        videos_without_audio = 0

        print(f"Ładowanie statystyk z {num_videos_loaded} filmów...")

        for i in range(len(full_dataset)):
            (frames, audio_features), label = full_dataset[i]
            total_frames_extracted += frames.shape[0]
            if audio_features.ndim == 3 and audio_features.shape[1] > 0 and audio_features.shape[2] > 0:
                total_audio_features_extracted += 1  # Liczymy jako jeden zestaw cech na film
                videos_with_audio += 1
            else:
                videos_without_audio += 1

        print("\n--- Statystyki Datasetu ---")
        print(f"Liczba wczytanych filmów: {num_videos_loaded}")
        print(f"Łączna liczba wyciągniętych klatek: {total_frames_extracted}")
        print(f"Liczba filmów z wyciągniętymi cechami audio: {videos_with_audio}")
        print(f"Liczba filmów bez ścieżki audio lub z problemami: {videos_without_audio}")

        if num_videos_loaded > 0:
            average_frames_per_video = total_frames_extracted / num_videos_loaded
            print(f"Średnia liczba klatek na film: {average_frames_per_video:.2f}")

            if videos_with_audio > 0:
                average_audio_per_video = videos_with_audio / num_videos_loaded
                print(f"Procent filmów z wyciągniętymi cechami audio: {average_audio_per_video * 100:.2f}%")
            else:
                print("Nie wyciągnięto cech audio z żadnego filmu.")
        else:
            print("Nie wczytano żadnych filmów.")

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
