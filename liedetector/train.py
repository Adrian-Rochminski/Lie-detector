import comet_ml
import os
import torch
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score, BinaryPrecision, BinaryRecall
from torchvision import transforms, models
import pytorch_lightning as pl
from pytorch_lightning.loggers import CometLogger
from torchvision.transforms import v2

from models import ImageFeatureExtractor, SpectrogramFeatureExtractor, FaceFeatureExtractor
from dataset import VideoFrameDataset, VideoSpectrogramDataset, VideoFaceDetectionDataset, load_video_data
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

load_dotenv()
# Konfiguracja Comet ML
COMET_API_KEY = os.getenv("COMET_API_KEY")  # Stwórz plik .env
COMET_PROJECT_NAME = "lie-detection"  # Zastąp nazwą swojego projektu

# Hiperparametry
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 10
TARGET_FPS = 2
TARGET_RESOLUTION = (224, 224)
MIN_FACE_SIZE = 80
SPECTROGRAM_DURATION = 5
SAMPLE_RATE = 22050

LABELS = {
    "truth": 0,
    "deception": 1,
}

# Ścieżki do folderów z danymi
video_folder_images_spec = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets/dolos")
video_folder_faces_spec = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets/dolos")

# Transformacje
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class LieDetectionModel(pl.LightningModule):
    def __init__(self, model_type, learning_rate):
        super().__init__()
        self.learning_rate = learning_rate
        self.model_type = model_type

        if model_type == "image_spectrogram":
            self.image_extractor = ImageFeatureExtractor()
            self.spectrogram_extractor = SpectrogramFeatureExtractor()
            self.fusion = torch.nn.Linear(2048 + 128, 256)
            self.classifier = torch.nn.Linear(256, 1)
        elif model_type == "face_spectrogram":
            # self.face_extractor = FaceFeatureExtractor()
            face_model = models.video.r2plus1d_18(weights=models.video.R2Plus1D_18_Weights.DEFAULT)
            face_model = torch.nn.Sequential(*(list(face_model.children())[:-1]))
            self.face_extractor = face_model
            self.spectrogram_extractor = SpectrogramFeatureExtractor()
            self.fusion = torch.nn.Linear(512 + 128, 256)
            self.classifier = torch.nn.Linear(256, 1)
        else:
            raise ValueError(f"Nieznany typ modelu: {model_type}. Wybierz 'image_spectrogram' lub 'face_spectrogram'.")

        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()
        self.criterion = torch.nn.BCELoss()

        metrics = MetricCollection([
            BinaryAccuracy(threshold=0.5),
            BinaryF1Score(threshold=0.5),
            BinaryPrecision(threshold=0.5),
            BinaryRecall(threshold=0.5),
        ])

        self.train_metrics = metrics.clone(prefix='train_')
        self.valid_metrics = metrics.clone(prefix='val_')

        self.test_labels, self.test_preds = [], []
        self.test_logits = []

    def forward(self, x1, x2):
        if self.model_type == "image_spectrogram":
            image_features = self.image_extractor(x1)
            spectrogram_features = self.spectrogram_extractor(x2)
            combined = torch.cat((image_features, spectrogram_features), dim=1)
        elif self.model_type == "face_spectrogram":
            face_features = self.face_extractor(x1).reshape(-1, 512)
            spectrogram_features = self.spectrogram_extractor(x2)
            combined = torch.cat((face_features, spectrogram_features), dim=1)
        else:
            raise ValueError("Błąd w forward pass: nieznany typ modelu.")

        fused = self.relu(self.fusion(combined))
        return self.sigmoid(self.classifier(fused))

    def training_step(self, batch, batch_idx):
        x1, x2, y = batch
        y = y.float().unsqueeze(1)
        logits = self(x1, x2)
        loss = self.criterion(logits, y)
        self.log('train_loss', loss)
        output = self.train_metrics(logits, y)
        self.log_dict(output)
        return loss

    def validation_step(self, batch, batch_idx):
        x1, x2, y = batch
        y = y.float().unsqueeze(1)
        logits = self(x1, x2)
        loss = self.criterion(logits, y)
        self.valid_metrics.update(logits, y)
        self.log('val_loss', loss)
        return loss

    def on_validation_epoch_end(self):
        output = self.valid_metrics.compute()
        self.log_dict(output)
        self.valid_metrics.reset()

    def test_step(self, batch, batch_idx):
        x1, x2, y = batch
        y = y.float().unsqueeze(1)
        logits = self(x1, x2)
        loss = self.criterion(logits, y)
        preds = (logits > 0.5).float()
        acc = (preds == y).float().mean()
        self.log('test_loss', loss)
        self.log('test_acc', acc)
        self.test_preds.append(preds)
        self.test_labels.append(y)
        self.test_logits.append(logits)
        return loss, acc

    def on_test_epoch_end(self):
        self.test_labels = torch.cat(self.test_labels).cpu().numpy()
        self.test_preds = torch.cat(self.test_preds).cpu().numpy()
        self.logger.experiment.log_confusion_matrix(y_true=self.test_labels, y_predicted=self.test_preds)
        self.test_logits = torch.cat(self.test_logits).cpu().numpy()
        self.logger.experiment.log_other('test_logits', self.test_logits)
        self.logger.experiment.log_other('test_labels', self.test_labels)
        self.test_labels, self.test_preds, self.test_logits = [], [], []

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer

def create_dataloaders(video_folder, model_type, batch_size, transform, target_fps, target_resolution, min_face_size, spectrogram_duration, sample_rate, limit):
    if model_type == "image_spectrogram":
        data = load_video_data(video_folder, load_frames=True, load_spectrograms=True, load_faces=False, limit=limit)

        image_dataset = VideoFrameDataset(data=data, target_fps=target_fps, transform=transform, target_resolution=target_resolution)
        spectrogram_dataset = VideoSpectrogramDataset(data=data, transform=transform, duration=spectrogram_duration, sample_rate=sample_rate)

        # Zakładamy, że liczba próbek w obu datasetach jest porównywalna i odpowiadają sobie
        # Jeśli nie, będziesz musiał zaimplementować bardziej zaawansowane łączenie
        combined_data = []
        min_len = min(len(image_dataset), len(spectrogram_dataset))
        for i in range(min_len):
            img, label_img = image_dataset[i]
            spec, label_spec = spectrogram_dataset[i]
            # Zakładamy, że labelki są takie same
            combined_data.append(((img), (spec), label_img))

        # Podział na train, val, test
        train_val_data, test_data = train_test_split(combined_data, test_size=0.2, random_state=42)
        train_data, val_data = train_test_split(train_val_data, test_size=0.25, random_state=42) # 0.25 z 0.8 daje 0.2

        def collate_fn(batch):
            images = torch.stack([item[0] for item in batch])
            spectrograms = torch.stack([item[1] for item in batch])
            labels = torch.tensor([item[2] for item in batch])
            return images, spectrograms, labels

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_data, batch_size=batch_size, collate_fn=collate_fn)
        test_loader = DataLoader(test_data, batch_size=batch_size, collate_fn=collate_fn)

        return train_loader, val_loader, test_loader

    elif model_type == "face_spectrogram":
        data = load_video_data(video_folder, load_frames=True, load_spectrograms=False, load_faces=True, limit=limit)

        face_dataset = VideoFaceDetectionDataset(data=data, target_fps=target_fps, transform=transform, min_face_size=min_face_size, device='gpu')
        spectrogram_dataset = VideoSpectrogramDataset(data=data, transform=transform, duration=spectrogram_duration, sample_rate=sample_rate)

        # Ponownie, zakładamy synchronizację i podobną liczbę próbek
        combined_data = []
        min_len = min(len(face_dataset), len(spectrogram_dataset))
        for i in range(min_len):
            face, label_face = face_dataset[i]
            spec, label_spec = spectrogram_dataset[i]
            combined_data.append(((face), (spec), label_face))

        train_val_data, test_data = train_test_split(combined_data, test_size=0.2, random_state=42)
        train_data, val_data = train_test_split(train_val_data, test_size=0.25, random_state=42)

        def collate_fn(batch):
            videos, images, labels = zip(*batch)
        
            # Get original lengths
            lengths = [video.shape[1] for video in videos]
            max_len = max(lengths)
            
            # Pad videos
            padded_videos = []
            
            for video, length in zip(videos, lengths):
                c, t, h, w = video.shape
                padding = torch.zeros(c, max_len - t, h, w, dtype=video.dtype)
                padded_video = torch.cat([video, padding], dim=1)
                padded_videos.append(padded_video)
                
                # Create mask (1 for real data, 0 for padding)
                mask = torch.zeros(max_len, dtype=torch.bool)
                mask[:length] = 1
            
                videos_batch = torch.stack(padded_videos)
                images_batch = torch.stack(images)
                labels_batch = torch.tensor(labels)
                
            return videos_batch, images_batch, labels_batch
        
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_data, batch_size=batch_size, collate_fn=collate_fn)
        test_loader = DataLoader(test_data, batch_size=batch_size, collate_fn=collate_fn)

        return train_loader, val_loader, test_loader

    else:
        raise ValueError(f"Nieznany typ modelu: {model_type}")

if __name__ == '__main__':
    model_type = "face_spectrogram" # Wybierz "image_spectrogram" lub "face_spectrogram"

    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(dtype=torch.float32, scale=True)
    ])

    # Inicjalizacja Comet Logger
    comet_logger = CometLogger(
        api_key=COMET_API_KEY,
        project=COMET_PROJECT_NAME,
        name=f"lie-detection-{model_type}"
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        video_folder=video_folder_faces_spec if model_type == "face_spectrogram" else video_folder_images_spec,
        model_type=model_type,
        batch_size=BATCH_SIZE,
        transform=transform,
        target_fps=TARGET_FPS,
        target_resolution=TARGET_RESOLUTION,
        min_face_size=MIN_FACE_SIZE,
        spectrogram_duration=SPECTROGRAM_DURATION,
        sample_rate=SAMPLE_RATE,
        limit=None
    )

    model = LieDetectionModel(model_type=model_type, learning_rate=LEARNING_RATE)

    trainer = pl.Trainer(max_epochs=EPOCHS, logger=comet_logger)

    trainer.fit(model, train_loader, val_loader)

    results = trainer.test(model, test_loader)
    print(f"Wyniki testu dla modelu {model_type}: {results}")

    comet_logger.experiment.end()