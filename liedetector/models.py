import torch
import torch.utils.data as data
import pytorch_lightning as L
import torchvision.transforms as T
import torch.nn as nn
import torch.optim as optim
import torchmetrics
from liedetector.dataset import CombinedDataset
import torch.nn.functional as F

LABELS = ["truth", "deception"]


class VideoClassificationNN(L.LightningModule):
    def __init__(self, learning_rate=1e-3, num_classes=2, frames_per_clip=16):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.frames_per_clip = frames_per_clip

        # Strumień Wideo (uproszczony 3D CNN)
        self.video_conv1 = nn.Conv3d(3, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.video_bn1 = nn.BatchNorm3d(32)
        self.video_pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.video_conv2 = nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.video_bn2 = nn.BatchNorm3d(64)
        self.video_pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.video_adaptive_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.video_fc = nn.Linear(64, 128)

        # Strumień Audio (uproszczony 2D CNN)
        self.audio_conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1))
        self.audio_bn1 = nn.BatchNorm2d(32)
        self.audio_pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))
        self.audio_conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1))
        self.audio_bn2 = nn.BatchNorm2d(64)
        self.audio_pool2 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))
        self.audio_adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.audio_fc = nn.Linear(64, 128)

        # Fuzja i Klasyfikacja
        self.fc1 = nn.Linear(128 + 128, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

        self.criterion = nn.CrossEntropyLoss()
        self.train_acc = torchmetrics.Accuracy(task='binary')
        self.val_acc = torchmetrics.Accuracy(task='binary')
        self.test_acc = torchmetrics.Accuracy(task='binary')
        self.test_predictions = []
        self.test_labels = []

    def forward(self, inputs):
        frames, audio_features = inputs

        # Przetwarzanie Wideo
        x_video = F.leaky_relu(self.video_bn1(self.video_conv1(frames)))
        x_video = self.video_pool1(x_video)
        x_video = F.leaky_relu(self.video_bn2(self.video_conv2(x_video)))
        x_video = self.video_pool2(x_video)
        x_video = self.video_adaptive_pool(x_video)
        x_video = x_video.flatten(1)
        x_video = F.leaky_relu(self.video_fc(x_video))

        # Przetwarzanie Audio
        x_audio = F.leaky_relu(self.audio_bn1(self.audio_conv1(audio_features)))
        x_audio = self.audio_pool1(x_audio)
        x_audio = F.leaky_relu(self.audio_bn2(self.audio_conv2(x_audio)))
        x_audio = self.audio_pool2(x_audio)
        x_audio = self.audio_adaptive_pool(x_audio)
        x_audio = x_audio.flatten(1)
        x_audio = F.leaky_relu(self.audio_fc(x_audio))

        # Fuzja
        combined = torch.cat((x_video, x_audio), dim=1)

        # Klasyfikacja
        x = F.leaky_relu(self.fc1(combined))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def training_step(self, batch, batch_idx):
        inputs, y = batch
        preds = self(inputs)
        loss = self.criterion(preds, y)
        acc = self.train_acc(preds, y)
        self.log('train_acc', acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

        # Implement validation_step, test_step, on_test_epoch_end, configure_optimizers podobnie jak w VideoClassificationNN

    def validation_step(self, batch, batch_idx):
        inputs, y = batch
        preds = self(inputs)
        loss = self.criterion(preds, y)
        acc = self.val_acc(preds, y)
        self.log('val_acc', acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        inputs, y = batch
        preds = self(inputs)
        loss = self.criterion(preds, y)
        acc = self.test_acc(preds, y)
        self.log('test_acc', acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('test_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.test_predictions.append(preds.argmax(dim=1).cpu())
        self.test_labels.append(y.cpu())
        return preds

    def on_test_epoch_end(self):
        all_preds = torch.cat(self.test_predictions)
        all_labels = torch.cat(self.test_labels)

        self.logger.experiment.log_confusion_matrix(
            y_true=all_labels,
            y_predicted=all_preds,
            labels=list(LABELS.keys()),
        )
        self.test_predictions = []
        self.test_labels = []

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.hparams.learning_rate)


class DataModule(L.LightningDataModule):
    def __init__(self, video_folder, batch_size=32, frames_per_clip=16, audio_duration=5):
        super().__init__()
        self.video_folder = video_folder
        self.batch_size = batch_size
        self.frames_per_clip = frames_per_clip
        self.audio_duration = audio_duration
        self.frame_transform = T.Compose([
            T.Resize((224, 224)),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def prepare_data(self):
        pass

    def setup(self, stage=None):
        full_dataset = CombinedDataset(
            self.video_folder,
            frames_per_second=self.frames_per_clip,
            frame_transform=self.frame_transform,
            audio_duration=self.audio_duration
        )
        train_size = int(0.8 * len(full_dataset))
        val_size = int(0.1 * len(full_dataset))
        test_size = len(full_dataset) - train_size - val_size
        self.train_dataset, self.val_dataset, self.test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42)
        )

    def train_dataloader(self):
        return data.DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4)

    def val_dataloader(self):
        return data.DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=4)

    def test_dataloader(self):
        return data.DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=4)
