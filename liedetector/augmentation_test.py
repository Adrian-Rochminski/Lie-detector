import audiomentations
import torchaudio
from temp_dataset import AudioDataset


def save_augmented_sample(data_dir, idx, output_path, augmentations):
    dataset = AudioDataset(data_dir, augmentations, force_mono=True)
    waveform, sample_rate = dataset[idx]
    torchaudio.save(output_path, waveform, sample_rate)


data_dir = '../datasets/klamczuch'
idx = 0

output_path = 'original_sample.wav'
save_augmented_sample(data_dir, idx, output_path, None)

gauss = audiomentations.Compose([
    audiomentations.AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
])

output_path = 'gaussed_sample.wav'
save_augmented_sample(data_dir, idx, output_path, gauss)

noise = audiomentations.Compose([
    audiomentations.AddShortNoises(
        sounds_path="/home/aneta/Documents/ESC-50/audio",
        noise_rms="absolute",
        min_absolute_noise_rms_db=-50.0,
        max_absolute_noise_rms_db=-20.0,
        min_time_between_sounds=2.0,
        max_time_between_sounds=8.0,
        noise_transform=audiomentations.PolarityInversion(),
        p=1.0
    )
])

output_path = 'noised_sample.wav'
save_augmented_sample(data_dir, idx, output_path, noise)
