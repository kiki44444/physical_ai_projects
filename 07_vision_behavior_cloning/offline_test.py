import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import VisionDataset
from model import VisionPolicy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="vision_demonstrations")
    p.add_argument("--checkpoint", default="vision_policy_best.pt")
    p.add_argument("--episodes", type=int, default=3)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    files = [Path(args.data_dir) / name for name in checkpoint["val_episodes"]]
    dataset = VisionDataset(files)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    model = VisionPolicy(state_dim=12, pretrained=False, freeze_backbone=True).to(device)

    position_scale = checkpoint["position_scale"]

    state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()

    print(f"device: {device}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"episodes: {len(files)}")

    all_true = []
    all_pred = []
    all_grip_true = []
    all_grip_pred = []

    with torch.inference_mode():
        for images, states, actions in loader:
                images = images.to(device)
                states = states.to(device)

                pred_position, pred_gripper = model(images, states)

                predicted_delta = pred_position / position_scale
                gripper_prediction = (torch.sigmoid(pred_gripper) >= 0.5).int()

                all_true.append(actions[:, :3].numpy())
                all_pred.append(predicted_delta.cpu().numpy())

                all_grip_true.append(actions[:, 3:4].numpy())
                all_grip_pred.append(gripper_prediction.cpu().numpy())

    all_true = np.concatenate(all_true, axis=0)
    all_pred = np.concatenate(all_pred, axis=0)
    all_grip_true = np.concatenate(all_grip_true, axis=0)
    all_grip_pred = np.concatenate(all_grip_pred, axis=0)

    mse = np.mean((all_true - all_pred) ** 2)
    mae = np.mean(np.abs(all_true - all_pred))
    gripper_accuracy = np.mean(all_grip_true == all_grip_pred)

    print("OVERALL OFFLINE EVALUATION")
    print(f"Position MSE: {mse:.8f}")
    print(f"Position MAE: {mae:.6f} m")
    print(f"Gripper accuracy: {gripper_accuracy * 100:.2f}%")

if __name__ == "__main__":
    main()
