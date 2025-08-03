import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from torchvision import models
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
    """Model extracting features from audio."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__(input_dim, output_dim)
        self.model = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, output_dim)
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
    """Model extracting features from single images."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__(input_dim, output_dim)
        self.model = nn.Sequential(
            nn.Conv2d(input_dim, 32, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, output_dim)
        )

    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        # Funny loop things because of changing length of sequences.
        batch_outputs = []
        for x in x_list:
            x = self.model(x)
            x = x.squeeze()
            x = self.fc(x)
            batch_outputs.append(x)
        return torch.stack(batch_outputs)

class ImageSequenceModel(OneModalModel):
    """Model extracting features from sequence of images."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__(input_dim, output_dim)
        self.cnn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.cnn = torch.nn.Sequential(*list(self.cnn.children())[:-1])
        for param in self.cnn:
            param.requires_grad = False
        # self.cnn = nn.Sequential(
        #     nn.Conv2d(3, 32, 3, padding=1),
        #     nn.MaxPool2d(2),
        #     nn.ReLU(),
        #     nn.Conv2d(32, 64, 3, padding=1),
        #     nn.MaxPool2d(2),
        #     nn.ReLU(),
        #     nn.Conv2d(64, 128, 3, padding=1),
        #     nn.MaxPool2d(2),
        #     nn.ReLU(),
        #     nn.Flatten()
        # )

        self.lstm = nn.LSTM(
            input_size=2048,
            hidden_size=512,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=False
        )

    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        seq_lengths = torch.tensor([x.shape[0] for x in x_list], dtype=torch.int64)
        
        all_frames = torch.cat(x_list, dim=0)
        
        cnn_features = self.cnn(all_frames).squeeze(-1).squeeze(-1)
        
        split_features = torch.split(cnn_features, seq_lengths.tolist())

        padded_features = nn.utils.rnn.pad_sequence(split_features, batch_first=True, padding_value=0.0)
        
        packed_features = nn.utils.rnn.pack_padded_sequence(
            padded_features, 
            seq_lengths.cpu(),
            batch_first=True, 
            enforce_sorted=False
        )
        
        lstm_out, (hidden, cell) = self.lstm(packed_features)
        
        # unpacked_output, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)

        return hidden[-1]


class ClassificationModel(L.LightningModule):
    """Binary classification model."""

    def __init__(self):
        super().__init__()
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

    def training_step(self, batch):
        y, X = batch
        y_onehot = F.one_hot(y, num_classes=2).float()
        logits = self(X)
        loss = self.criterion(logits, y_onehot)
        self.log('train_loss', loss, batch_size=len(y))
        output = self.train_metrics(logits, y_onehot)
        self.log_dict(output)
        return loss

    def validation_step(self, batch):
        y, X = batch
        y_onehot = F.one_hot(y, num_classes=2).float()
        logits = self(X)
        loss = self.criterion(logits, y_onehot)
        self.log('val_loss', loss, batch_size=len(y))
        output = self.valid_metrics(logits, y_onehot)
        self.log_dict(output)
        return loss

    def test_step(self, batch):
        y, X = batch
        y_onehot = F.one_hot(y, num_classes=2).float()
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


class MultimodalFusionModel(ClassificationModel):
    """Model handling different modalities using linear fusion."""

    def __init__(self, models: List[OneModalModel], num_classes: int,
                 hidden_dim: int, learning_rate: float = 1e-3):
        super(MultimodalFusionModel, self).__init__()
        self.save_hyperparameters()
        self.models = nn.ModuleList(models)
        self.fusion = nn.Linear(sum(m.output_dim for m in models), hidden_dim)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_classes)
        )

    def forward(self, X: List[torch.Tensor]) -> torch.Tensor:
        outs = [model(x) for x, model in zip(X, self.models)]
        combined_features = torch.cat(outs, dim=1)
        fused_features = self.fusion(combined_features)
        output = self.classifier(fused_features)
        return output


class CrossModalAttentionLayer(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, modality1, modality2):
        attn_output1, _ = self.cross_attention(modality1, modality2, modality2)
        attn_output2, _ = self.cross_attention(modality2, modality1, modality1)
        return attn_output1, attn_output2

class MultimodalAttentionModel(ClassificationModel):
    """Model handling different modalities using attention blocks."""

    def __init__(self, models: List[OneModalModel], num_classes: int,
                 n_attention: int, learning_rate: float = 1e-3):
        super(MultimodalAttentionModel, self).__init__()
        self.save_hyperparameters()

        self.models = nn.ModuleList(models)

        embed_dim = models[0].output_dim
        self.joint_attention = nn.ModuleList([
            CrossModalAttentionLayer(embed_dim=embed_dim, num_heads=4)
            for _ in range(n_attention)
        ])

        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, num_classes)
        )

    def forward(self, X: List[torch.Tensor]) -> torch.Tensor:
        outs1, outs2 = [extractor(x) for x, extractor in zip(X, self.models)]

        for layer in self.joint_attention:
            outs1, outs2 = layer(outs1, outs2)

        combined_features = torch.cat((outs1, outs2), dim=1)
        output = self.classifier(combined_features)
        return output

if __name__ == "__main__":
    from torchinfo import summary
    summary(ImageSequenceModel(3, 64), input_size=(1, 3, 64, 64))