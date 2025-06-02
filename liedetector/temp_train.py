import audiomentations
import comet_ml
import os
import pytorch_lightning as pl
from pytorch_lightning.loggers import CometLogger
from dotenv import load_dotenv

from liedetector.temp_dataset import MelSpectrogramDataset, FaceDataset
from temp_dataset import SpectrogramDataset, AudioDataset, ImagesDataset, MultiModalDataModule
from temp_models import *

load_dotenv()

COMET_API_KEY = os.getenv("COMET_API_KEY")
COMET_PROJECT_NAME = "lie-detection"
MAX_EPOCHS = 100
MIN_EPOCHS = 20
LABELS = {
    "truth": 0,
    "lie": 1,
}

comet_logger = CometLogger(
    api_key=COMET_API_KEY,
    project=COMET_PROJECT_NAME,
)

augment = audiomentations.Compose([
    audiomentations.AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
    # audiomentations.AddShortNoises(
    #             sounds_path="ESC-50/audio/",
    #             noise_rms="absolute",
    #             min_absolute_noise_rms_db=-50.0,
    #             max_absolute_noise_rms_db=-20.0,
    #             min_time_between_sounds=2.0,
    #             max_time_between_sounds=8.0,
    #             noise_transform=audiomentations.PolarityInversion(),
    #             p=0.9
    #         )
])

datasets = [MelSpectrogramDataset, FaceDataset]
data_module = MultiModalDataModule(data_dir='../datasets/dolos', batch_size=32, num_workers=11, datasets=datasets, augment=augment)
data_module.setup()

models = [
    ImageModel(input_dim=2, output_dim=512),
    ImageSequenceModel(input_dim=3, output_dim=512),
]
# multimodal_model = MultimodalFusionModel(models, hidden_dim=1024, num_classes=2, learning_rate=1e-3)
multimodal_model = MultimodalAttentionModel(models, n_attention=6, num_classes=2, learning_rate=1e-3)


trainer = L.Trainer(
    max_epochs=MAX_EPOCHS,
    min_epochs=MIN_EPOCHS,
    accelerator="auto",
    callbacks=[
        L.callbacks.EarlyStopping('val_loss', patience=10, mode='min'),
        L.callbacks.LearningRateMonitor(logging_interval='epoch'),
        L.callbacks.ModelCheckpoint(
                monitor='val_loss',
                dirpath='checkpoints',
                filename='{source}-{epoch:02d}-{val_loss:.2f}',
                save_top_k=1,
                mode='min',
                save_last=True,
            )
    ],
    logger=comet_logger,
    # fast_dev_run=True
)

trainer.fit(multimodal_model, datamodule=data_module)

results = trainer.test(multimodal_model, datamodule=data_module)
