import os
import pytorch_lightning as L
import torch
from liedetector.models import VideoClassificationNN, DataModule
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CometLogger

DEFAULT_OUTPUT_FOLDER =  os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"datasets/dolos")


if __name__ == '__main__':
    data_module = DataModule(video_folder=DEFAULT_OUTPUT_FOLDER, batch_size=16, frames_per_clip=16, audio_duration=5)
    data_module.setup()

    model = VideoClassificationNN(learning_rate=1e-4, num_classes=2, frames_per_clip=16)

    logger = CometLogger(
        api_key="lliw2sljNWoBqtmqb9KztyYsG",
        project="lie-detection"
    )

    early_stopping_callback = EarlyStopping(monitor='val_loss', patience=10)
    model_checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        dirpath='video_checkpoints',
        filename='video-{epoch:02d}-{val_loss:.2f}',
        save_top_k=1,
        mode='min',
        save_last=True,
    )

    trainer = L.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=1 if torch.cuda.is_available() else 1,
        callbacks=[early_stopping_callback, model_checkpoint_callback],
        logger=logger,
    )

    trainer.fit(model,
                train_dataloaders=data_module.train_dataloader(),
                val_dataloaders=data_module.val_dataloader())

    trainer.test(dataloaders=data_module.test_dataloader())