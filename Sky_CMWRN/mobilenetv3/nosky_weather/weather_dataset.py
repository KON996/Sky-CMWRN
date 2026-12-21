from pathlib import Path

import pandas as pd
import sys
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import resolve_dataset_csv, resolve_image_root


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
DATA_CSV = resolve_dataset_csv("nosky_tendency_labels.csv")
IMAGE_DIR = resolve_image_root("nosky")
BATCH_SIZE = 32
NUM_WORKERS = 4
RANDOM_STATE = 42


class WeatherDataset(Dataset):
    def __init__(self, df, base_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.base_dir = Path(base_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image_name = str(self.df.iloc[idx, 0])
        image_path = self.base_dir / image_name
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(int(self.df.iloc[idx, 1]), dtype=torch.long)
        return image, label


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, test_transform


def _split_by_class(df, label_column, test_size=150, val_size=100):
    test_dfs = []
    val_dfs = []
    train_dfs = []

    for _, group in df.groupby(label_column):
        test_class = group.sample(n=min(test_size, len(group)), random_state=RANDOM_STATE)
        remaining = group.drop(test_class.index)
        val_class = remaining.sample(n=min(val_size, len(remaining)), random_state=RANDOM_STATE)
        train_class = remaining.drop(val_class.index)

        test_dfs.append(test_class)
        val_dfs.append(val_class)
        train_dfs.append(train_class)

    train_df = pd.concat(train_dfs)
    val_df = pd.concat(val_dfs)
    test_df = pd.concat(test_dfs)
    return train_df, val_df, test_df


def get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    df = pd.read_csv(DATA_CSV).sample(frac=1, random_state=RANDOM_STATE)
    label_column = df.columns[1]

    train_df, val_df, test_df = _split_by_class(df, label_column)
    train_transform, test_transform = get_transforms()

    train_dataset = WeatherDataset(train_df, IMAGE_DIR, train_transform)
    val_dataset = WeatherDataset(val_df, IMAGE_DIR, test_transform)
    test_dataset = WeatherDataset(test_df, IMAGE_DIR, test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
