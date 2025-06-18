import os
import shutil
from sklearn.model_selection import train_test_split

# Paths
target_base = '../../datasets/klamczuch'  # Now the head folder is 'klamczuch'
source_dir = target_base  # Source is also 'klamczuch'

# Create head folder and subfolders
for split in ['train', 'test', 'valid']:
    split_path = os.path.join(target_base, split)
    os.makedirs(split_path, exist_ok=True)

# List all video files
video_files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]

# Split: 70% train, 20% test, 10% valid
train_files, temp_files = train_test_split(
    video_files,
    train_size=0.7,
    random_state=42,
    shuffle=True
)
valid_files, test_files = train_test_split(
    temp_files,
    test_size=2/3,  # 2/3 of 30% = 20% test, 1/3 = 10% valid
    random_state=1111,    # original DOLOD seed
    shuffle=True
)

# Copy files
for f in train_files:
    shutil.copy2(os.path.join(source_dir, f), os.path.join(target_base, 'train', f))
for f in test_files:
    shutil.copy2(os.path.join(source_dir, f), os.path.join(target_base, 'test', f))
for f in valid_files:
    shutil.copy2(os.path.join(source_dir, f), os.path.join(target_base, 'valid', f))

def count_labels(file_list):
    truth = sum(1 for f in file_list if 'truth' in f.lower())
    deception = sum(1 for f in file_list if 'deception' in f.lower())
    return truth, deception

train_truth, train_deception = count_labels(train_files)
test_truth, test_deception = count_labels(test_files)
valid_truth, valid_deception = count_labels(valid_files)

print(
    f"Split {len(video_files)} files into: "
    f"{len(train_files)} train (truth: {train_truth}, deception: {train_deception}), "
    f"{len(test_files)} test (truth: {test_truth}, deception: {test_deception}), "
    f"{len(valid_files)} valid (truth: {valid_truth}, deception: {valid_deception})."
)
