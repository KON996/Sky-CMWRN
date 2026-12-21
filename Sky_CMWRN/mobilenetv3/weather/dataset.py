from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import Config


RANDOM_STATE = 42


class WeatherDataset(Dataset):
    def __init__(self, df, base_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.base_dir = Path(base_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        relative_path = str(self.df.iloc[idx, 0])
        image_path = self.base_dir / relative_path
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        sunny_degree = torch.tensor(float(self.df.iloc[idx, 1]), dtype=torch.float32)
        rain_class = torch.tensor(int(self.df.iloc[idx, 2]), dtype=torch.long)
        return image, sunny_degree, rain_class


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(Config.NORMALIZE_MEAN, Config.NORMALIZE_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(Config.NORMALIZE_MEAN, Config.NORMALIZE_STD),
    ])

    return train_transform, val_transform


def _split_by_class(df, label_column="Rainfall", test_size=130, val_size=100):
    test_dfs = []
    val_dfs = []
    train_dfs = []

    for _, group in df.groupby(label_column):
        test_n = min(test_size, len(group))
        test_class = group.sample(n=test_n, random_state=RANDOM_STATE)
        remaining = group.drop(test_class.index)

        val_n = min(val_size, len(remaining))
        val_class = remaining.sample(n=val_n, random_state=RANDOM_STATE)
        train_class = remaining.drop(val_class.index)

        test_dfs.append(test_class)
        val_dfs.append(val_class)
        train_dfs.append(train_class)

    train_df = pd.concat(train_dfs)
    val_df = pd.concat(val_dfs)
    test_df = pd.concat(test_dfs)
    return train_df, val_df, test_df


def get_dataloaders():
    df = pd.read_csv(Config.DATA_CSV).sample(frac=1, random_state=RANDOM_STATE)
    train_df, val_df, test_df = _split_by_class(df)
    train_transform, val_transform = get_transforms()

    train_dataset = WeatherDataset(train_df, base_dir=Config.IMAGE_DIR, transform=train_transform)
    val_dataset = WeatherDataset(val_df, base_dir=Config.IMAGE_DIR, transform=val_transform)
    test_dataset = WeatherDataset(test_df, base_dir=Config.IMAGE_DIR, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )

    return train_loader, val_loader, test_loader


def transform_image(image):
    transform = transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(Config.NORMALIZE_MEAN, Config.NORMALIZE_STD),
    ])
    return transform(image)
