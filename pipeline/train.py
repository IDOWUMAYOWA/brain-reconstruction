import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from pipeline.dataset import MRIInpaintingDataset
from models.unet import UNet
from models.autoencoder import AutoEncoder


def train(model_name):
    # Load config (ONLY for training params)
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)

    # ✅ CORRECT DATASET INITIALIZATION (NO MASK RATIO HERE)
    dataset = MRIInpaintingDataset(
        clean_data_path="data/processed/training_data.npy",
        corrupted_test_path="data/raw/test_set.npy",
        config_path="configs/config.yaml"
    )

    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True
    )

    model = UNet() if model_name == "unet" else AutoEncoder()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )
    criterion = torch.nn.L1Loss()

    for epoch in range(config["training"]["epochs"]):
        epoch_loss = 0.0

        for corrupted, target in loader:
            corrupted = corrupted.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model(corrupted)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{config['training']['epochs']} "
            f"- Loss: {epoch_loss / len(loader):.4f}"
        )

    torch.save(model.state_dict(), f"{model_name}_model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["unet", "autoencoder"],
        required=True
    )
    args = parser.parse_args()

    train(args.model)
