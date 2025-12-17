import argparse
import torch
import numpy as np
from models.unet import UNet
from models.autoencoder import AutoEncoder

def run_inference(model_name, checkpoint, input_path, output_path):
    model = UNet() if model_name == "unet" else AutoEncoder()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    images = np.load(input_path)
    images = torch.tensor(images, dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        output = model(images)

    np.save(output_path, output.squeeze(1).numpy())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["unet", "autoencoder"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()
    run_inference(args.model, args.checkpoint, args.input, args.output)
