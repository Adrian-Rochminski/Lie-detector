import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from abc import ABC, abstractmethod
from typing import List, Tuple
import pytorch_lightning as L
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score, BinaryRecall, BinaryPrecision


class OneModalModel(nn.Module, ABC):
    """Abstract base class for modality-specific submodels."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.model = None

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

class AudioModel(OneModalModel):
    """Placeholder for an audio model."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__(input_dim, output_dim)
        self.model = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        batch_outputs = []
        for x in x_list:
            x = self.model(x)
            x = x.squeeze()
            x = self.fc(x)
            batch_outputs.append(x)
        return torch.stack(batch_outputs)

class SpectrogramModel(OneModalModel):
    """Placeholder for a spectrogram model."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__(input_dim, output_dim)
        self.model = nn.Sequential(
            nn.Conv2d(input_dim, 64, kernel_size=3),
            nn.AdaptiveAvgPool2d((1,1)),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        batch_outputs = []
        for x in x_list:
            x = self.model(x)
            x = x.squeeze()
            x = self.fc(x)
            batch_outputs.append(x)
        return torch.stack(batch_outputs)

class ImageModel(OneModalModel):
    """Placeholder for an image model."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__(input_dim, output_dim)
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

class MultimodalModel(L.LightningModule):
    """Multimodal model handling different modalities."""

    def __init__(self, models: List[OneModalModel], hidden_dim: int, num_classes: int, learning_rate: float = 1e-3):
        super(MultimodalModel, self).__init__()
        self.save_hyperparameters()

        self.models = nn.ModuleList(models)
        self.fusion = nn.Linear(sum(m.output_dim for m in models), hidden_dim)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

        self.criterion = nn.BCEWithLogitsLoss()
        metrics = torchmetrics.MetricCollection([
            BinaryAccuracy(threshold=0.5),
            BinaryF1Score(threshold=0.5),
            BinaryPrecision(threshold=0.5),
            BinaryRecall(threshold=0.5),
        ])
        self.train_metrics = metrics.clone(prefix='train_')
        self.valid_metrics = metrics.clone(prefix='val_')
        self.test_metrics = metrics.clone(prefix='test_')
        self.test_preds, self.test_labels, self.test_logits = [], [], []

    def forward(self, X: List[torch.Tensor]) -> torch.Tensor:
        outs = [model(x) for x, model in zip(X, self.models)]
        combined_features = torch.cat(outs, dim=1)
        fused_features = self.fusion(combined_features)
        output = self.classifier(fused_features)
        return output

    def training_step(self, batch):
        y, X = batch
        y_onehot = F.one_hot(y.long(), num_classes=2).float()
        logits = self(X)
        loss = self.criterion(logits, y_onehot)
        self.log('train_loss', loss, batch_size=len(y))
        output = self.train_metrics(logits, y_onehot)
        self.log_dict(output)
        return loss

    def validation_step(self, batch):
        y, X = batch
        y_onehot = F.one_hot(y.long(), num_classes=2).float()
        logits = self(X)
        loss = self.criterion(logits, y_onehot)
        self.log('val_loss', loss, batch_size=len(y))
        output = self.valid_metrics(logits, y_onehot)
        self.log_dict(output)
        return loss

    def test_step(self, batch):
        y, X = batch
        y_onehot = F.one_hot(y.long(), num_classes=2).float()
        logits = self(X)
        loss = self.criterion(logits, y_onehot)
        self.log('test_loss', loss, batch_size=len(y))
        output = self.test_metrics(logits, y_onehot)
        self.log_dict(output)

        self.test_preds.append(torch.argmax(logits, dim=1))
        self.test_labels.append(y.int())
        return loss

    def on_test_epoch_end(self):
        test_labels = torch.cat(self.test_labels).cpu().numpy()
        test_preds = torch.cat(self.test_preds).cpu().numpy()

        self.logger.experiment.log_confusion_matrix(y_true=test_labels, y_predicted=test_preds)
        self.test_labels, self.test_preds, self.test_logits = [], [], []

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
        self.logger.experiment.log_parameter("learning_rate", self.hparams.learning_rate)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "frequency": 1
            }
        }



if __name__ == "__main__":
    audio_model = AudioModel(input_dim=100, output_dim=32)
    spectrogram_model = SpectrogramModel(input_dim=100, output_dim=32)
    image_model = ImageModel(input_dim=100, output_dim=32)

    models = [audio_model, spectrogram_model, image_model]
    multimodal_model = MultimodalModel(models, hidden_dim=64, num_classes=2)

    audio_input = torch.randn(1, 100)
    spectrogram_input = torch.randn(1, 100)
    image_input = torch.randn(1, 100)

    output = multimodal_model([audio_input, spectrogram_input, image_input])
    print(output)
