import comet_ml
import os
import pytorch_lightning as pl
from pytorch_lightning.loggers import CometLogger
from dotenv import load_dotenv

from temp_dataset import SpectrogramDataset, AudioDataset, ImagesDataset, MultiModalDataModule
from temp_models import *

load_dotenv()

COMET_API_KEY = os.getenv("COMET_API_KEY")
COMET_PROJECT_NAME = "lie-detection"
EPOCHS = 10
LABELS = {
    "truth": 0,
    "lie": 1,
}

comet_logger = CometLogger(
    api_key=COMET_API_KEY,
    project=COMET_PROJECT_NAME,
)

datasets = [SpectrogramDataset, SpectrogramDataset, ImagesDataset, AudioDataset]
models = [
    SpectrogramModel(input_dim=201 * 1547, output_dim=32),
    SpectrogramModel(input_dim=201 * 1547, output_dim=32),
    ImageModel(input_dim=272 * 482, output_dim=32),
    AudioModel(input_dim=309248, output_dim=32),
]

multimodal_model = MultimodalModel(models, hidden_dim=64, num_classes=2, learning_rate=1e-3)

data_module = MultiModalDataModule(data_dir='../datasets/dolos', batch_size=32, datasets=datasets)
data_module.setup()

trainer = pl.Trainer(max_epochs=EPOCHS, logger=comet_logger)

trainer.fit(multimodal_model, datamodule=data_module)

results = trainer.test(multimodal_model, datamodule=data_module)
