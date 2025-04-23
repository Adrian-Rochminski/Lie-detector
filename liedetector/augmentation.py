import random
import numpy as np
import torch
import torch.utils.data as data
import os
import librosa
from PIL import Image
import torchvision.transforms as T
import cv2
LABELS = {
    "truth": 0,
    "deception": 1,
}