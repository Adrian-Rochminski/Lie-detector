import comet_ml
import audiomentations
import os
from pytorch_lightning.loggers import CometLogger
from dotenv import load_dotenv

from temp_dataset import MelSpectrogramDataset, FaceDataset, MultiModalDataModule, ChromagramDataset, AudioDataset
from temp_models import *

torch.set_float32_matmul_precision('high')
load_dotenv()

COMET_API_KEY = os.getenv("COMET_API_KEY")
COMET_PROJECT_NAME = "lie-detection"
MAX_EPOCHS = 100
MIN_EPOCHS = 20
LABELS = {
    "truth": 0,
    "lie": 1,
}


augment = audiomentations.Compose([
    audiomentations.AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
])

all_datasets = [
    [AudioDataset, FaceDataset],
    [MelSpectrogramDataset, FaceDataset],
    [MelSpectrogramDataset, AudioDataset],
]

embedding_dim = 512
all_models = [
    [AudioModel(input_dim=2, output_dim=embedding_dim), ImageSequenceModel(input_dim=1, output_dim=embedding_dim)],
    [ImageModel(input_dim=1, output_dim=embedding_dim), ImageSequenceModel(input_dim=1, output_dim=embedding_dim)],
    [ImageModel(input_dim=1, output_dim=embedding_dim), AudioModel(input_dim=2, output_dim=embedding_dim)]
]


def train_multiple_models():
    comet_logger = CometLogger(
        api_key=COMET_API_KEY,
        project=COMET_PROJECT_NAME,
    )
    # comet_logger.experiment.log_code(folder="../liedetector/")

    for datasets, models in zip(all_datasets, all_models):
        data_module = MultiModalDataModule(data_dir='../datasets/dolos', batch_size=4, num_workers=11, datasets=datasets, augment=augment)
        data_module.setup()

        # hidden_dim = embedding_dim * 2
        # multimodal_model = MultimodalFusionModel(models=models, hidden_dim=hidden_dim, num_classes=2, learning_rate=1e-4)
        multimodal_model = MultimodalAttentionModel(models, n_attention=3, num_classes=2, learning_rate=1e-4)

        trainer = L.Trainer(
            max_epochs=MAX_EPOCHS,
            min_epochs=MIN_EPOCHS,
            accelerator="auto",
            callbacks=[
                L.callbacks.EarlyStopping('val_loss', patience=15, mode='min'),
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
