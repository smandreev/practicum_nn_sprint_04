import os
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# Выделение ID из имени файла 'ingr_0000000508;ingr_0000000122;...'
def parse_ingredient_ids(ingr_str):
    return [int(re.search(r"\d+", x).group()) for x in ingr_str.split(";") if x.strip()]


# Чтение ingredients.csv, возвращаем мэппинг {id: name} количество ингредиентов
def build_ingredient_vocab(ingredients_csv_path):
    df = pd.read_csv(ingredients_csv_path)
    vocab = dict(zip(df["id"], df["ingr"]))
    num_ingredients = df["id"].max() + 1
    return vocab, num_ingredients


def get_train_transforms(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


class CalorieDataset(Dataset):
    def __init__(self, df, images_dir, num_ingredients, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.num_ingredients = num_ingredients
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Картинка
        img_path = os.path.join(self.images_dir, row["dish_id"], "rgb.png")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Ингредиенты — multi-hot vector
        ingr_ids = parse_ingredient_ids(row["ingredients"])
        ingr_vec = torch.zeros(self.num_ingredients, dtype=torch.float32)
        for i in ingr_ids:
            if i < self.num_ingredients:
                ingr_vec[i] = 1.0

        # Масса
        mass = torch.tensor([row["total_mass"]], dtype=torch.float32)

        # Target калории
        calories = torch.tensor([row["total_calories"]], dtype=torch.float32)

        return image, ingr_vec, mass, calories
