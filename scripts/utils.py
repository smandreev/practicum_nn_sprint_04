import random
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd

from dataset import (
    CalorieDataset,
    build_ingredient_vocab,
    get_train_transforms,
    get_val_transforms,
)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class CalorieModel(nn.Module):
    def __init__(self, config, num_ingredients):
        super().__init__()

        # Image encoder
        self.image_encoder = timm.create_model(
            config.IMAGE_MODEL_NAME, pretrained=True, num_classes=0
        )
        image_feat_dim = self.image_encoder.num_features

        # Freeze image encoder
        for param in self.image_encoder.parameters():
            param.requires_grad = False

        # Unfreeze specified layers
        if config.IMAGE_MODEL_UNFREEZE:
            for name, param in self.image_encoder.named_parameters():
                for pattern in config.IMAGE_MODEL_UNFREEZE.split("|"):
                    if pattern and pattern in name:
                        param.requires_grad = True
                        break

        # Ingredient encoder
        self.ingr_encoder = nn.Sequential(
            nn.Linear(num_ingredients, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
        )

        # Mass encoder
        self.mass_encoder = nn.Sequential(
            nn.Linear(1, config.HIDDEN_DIM // 4),
            nn.ReLU(),
        )

        # Classifier (regressor)
        fusion_dim = image_feat_dim + config.HIDDEN_DIM + config.HIDDEN_DIM // 4
        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM // 2, 1),
        )

    def forward(self, image, ingr_vec, mass):
        img_feat = self.image_encoder(image)
        ingr_feat = self.ingr_encoder(ingr_vec)
        mass_feat = self.mass_encoder(mass)
        fused = torch.cat([img_feat, ingr_feat, mass_feat], dim=1)
        return self.regressor(fused)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_mae = 0
    n = 0
    for images, ingr_vecs, masses, targets in loader:
        images = images.to(device)
        ingr_vecs = ingr_vecs.to(device)
        masses = masses.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        preds = model(images, ingr_vecs, masses)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(targets)
        total_mae += torch.abs(preds - targets).sum().item()
        n += len(targets)

    return total_loss / n, total_mae / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_mae = 0
    n = 0
    for images, ingr_vecs, masses, targets in loader:
        images = images.to(device)
        ingr_vecs = ingr_vecs.to(device)
        masses = masses.to(device)
        targets = targets.to(device)

        preds = model(images, ingr_vecs, masses)
        loss = criterion(preds, targets)

        total_loss += loss.item() * len(targets)
        total_mae += torch.abs(preds - targets).sum().item()
        n += len(targets)

    return total_loss / n, total_mae / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_preds = []
    all_targets = []
    for images, ingr_vecs, masses, targets in loader:
        images = images.to(device)
        ingr_vecs = ingr_vecs.to(device)
        masses = masses.to(device)

        preds = model(images, ingr_vecs, masses)
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    return torch.cat(all_preds).squeeze(), torch.cat(all_targets).squeeze()


def train(config, device):
    set_seed(config.SEED)

    # Load data
    dish_df = pd.read_csv(config.DISH_CSV_PATH)
    _, num_ingredients = build_ingredient_vocab(config.INGREDIENTS_CSV_PATH)

    train_df = dish_df[dish_df["split"] == "train"].copy()
    val_df = dish_df[dish_df["split"] == "test"].copy()

    train_dataset = CalorieDataset(
        train_df, config.IMAGES_DIR, num_ingredients, get_train_transforms()
    )
    val_dataset = CalorieDataset(
        val_df, config.IMAGES_DIR, num_ingredients, get_val_transforms()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Model
    model = CalorieModel(config, num_ingredients).to(device)

    # Optimizer with different LRs
    image_params = [
        p for p in model.image_encoder.parameters() if p.requires_grad
    ]
    other_params = (
        list(model.ingr_encoder.parameters())
        + list(model.mass_encoder.parameters())
        + list(model.regressor.parameters())
    )

    optimizer = torch.optim.Adam([
        {"params": image_params, "lr": config.IMAGE_LR},
        {"params": other_params, "lr": config.LR},
    ])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    criterion = nn.MSELoss()

    best_mae = float("inf")

    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_mae = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_mae = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_mae)

        print(
            f"Epoch {epoch:3d}/{config.EPOCHS} | "
            f"Train Loss: {train_loss:.2f} MAE: {train_mae:.2f} | "
            f"Val Loss: {val_loss:.2f} MAE: {val_mae:.2f}"
        )

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), config.SAVE_PATH)
            print(f"  -> Best model saved (MAE: {best_mae:.2f})")

    print(f"\nTraining finished. Best Val MAE: {best_mae:.2f}")
    return model
