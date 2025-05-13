import os

dir = '../../datasets/dolos'
for sub_dir in ['train', 'test', 'valid']:
    data_dir = os.path.join(dir, sub_dir)
    files = os.listdir(data_dir)
    labels = []
    for filename in files:
        filename = filename.split('.')
        if filename[1] == 'mp4':
            filename = filename[0].split('_')[3]    # 3 dla dolosa, 1 dla klamczucha
            label = ''.join(filter(str.isalpha, filename))
            labels.append(label)
    labels_filename = os.path.join(data_dir, 'labels.txt')
    with open(labels_filename, 'w') as output:
        for label in labels:
            output.write(label + '\n')
        print(f'Saved labels to {labels_filename}')