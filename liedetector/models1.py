import torch
import torch.nn as nn
import torchvision.models as models

class ImageFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super(ImageFeatureExtractor, self).__init__()
        self.resnet = models.resnet50(pretrained=pretrained)
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1]) # Usuń ostatnią warstwę klasyfikacyjną

    def forward(self, img):
        features = self.resnet(img)
        features = torch.flatten(features, 1)
        return features

class SpectrogramFeatureExtractor(nn.Module):
    def __init__(self, input_channels=3, cnn_out_channels=64, rnn_hidden_size=128, num_layers=2):
        super(SpectrogramFeatureExtractor, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=(5, 5)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(16, 32, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(32, cnn_out_channels, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Flatten(1, 2) # Spłaszcz wymiary częstotliwości i kanałów
        )
        # Określ rozmiar wejścia do RNN po CNN
        self.rnn = nn.LSTM(input_size=cnn_out_channels * 26, # Dostosuj na podstawie wyjścia CNN
                           hidden_size=rnn_hidden_size, num_layers=num_layers, batch_first=True)

    def forward(self, spec):
        # spec shape: (batch, channels, freq, time)
        cnn_features = self.cnn(spec) # shape: (batch, cnn_out_channels, time, flattened_freq) -> (batch, cnn_out_channels * flattened_freq, time) po transpozycji
        cnn_features = cnn_features.transpose(1, 2) # shape: (batch, time, cnn_out_channels * flattened_freq)
        print(cnn_features.shape)
        rnn_out, _ = self.rnn(cnn_features) # shape: (batch, time, hidden_size)
        # Możesz wybrać ostatnie wyjście sekwencji lub zastosować pooling
        return rnn_out[:, -1, :] # Bierzemy tylko ostatnie wyjście

class MultimodalModelImageSpec(nn.Module):
    def __init__(self, image_feature_dim, spectrogram_feature_dim, hidden_dim, num_classes):
        super(MultimodalModelImageSpec, self).__init__()
        self.image_extractor = ImageFeatureExtractor()
        self.spectrogram_extractor = SpectrogramFeatureExtractor()
        self.fusion = nn.Linear(image_feature_dim + spectrogram_feature_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, img, spec):
        image_features = self.image_extractor(img)
        spectrogram_features = self.spectrogram_extractor(spec)
        combined_features = torch.cat((image_features, spectrogram_features), dim=1)
        fused_features = self.relu(self.fusion(combined_features))
        output = self.sigmoid(self.classifier(fused_features))
        return output

# Inicjalizacja modelu
image_feature_dim = 2048 # Wyjście z ResNet-50 po usunięciu FC
spectrogram_feature_dim = 128 # Wyjście z SpectrogramFeatureExtractor (ostatni hidden state LSTM)
hidden_dim = 256
num_classes = 1 # Prawda/Kłamstwo
model_image_spec = MultimodalModelImageSpec(image_feature_dim, spectrogram_feature_dim, hidden_dim, num_classes)


class FaceFeatureExtractor(nn.Module):
    def __init__(self, input_channels=3, feature_dim=128):
        super(FaceFeatureExtractor, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten()
        )
        self.fc = nn.Linear(64 * 32 * 32, feature_dim)
        self.relu = nn.ReLU()

    def forward(self, face_img):
        features = self.cnn(face_img)
        features = self.relu(self.fc(features))
        return features

class MultimodalModelFaceSpec(nn.Module):
    def __init__(self, face_feature_dim, spectrogram_feature_dim, hidden_dim, num_classes):
        super(MultimodalModelFaceSpec, self).__init__()
        self.face_extractor = FaceFeatureExtractor()
        self.spectrogram_extractor = SpectrogramFeatureExtractor()
        self.fusion = nn.Linear(face_feature_dim + spectrogram_feature_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, face, spec):
        face_features = self.face_extractor(face)
        spectrogram_features = self.spectrogram_extractor(spec)
        combined_features = torch.cat((face_features, spectrogram_features), dim=1)
        fused_features = self.relu(self.fusion(combined_features))
        output = self.sigmoid(self.classifier(fused_features))
        return output

face_feature_dim = 128
spectrogram_feature_dim = 128
hidden_dim = 256
num_classes = 1
model_face_spec = MultimodalModelFaceSpec(face_feature_dim, spectrogram_feature_dim, hidden_dim, num_classes)
