"""
Train a Vision policy on expert demos

1. the model had trouble predicting gripper state (open/clse)
    sol1. add weight to gripper loss
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import VisionDataset
from model import VisionPolicy

def compute_loss(model, images, states, actions, position_scale, gripper_weight):
    predicted_delta, gripper_logits = model(images, states)

    target_delta = actions[:, :3] * position_scale
    target_gripper = actions[:, 3:4]

    position_loss = F.mse_loss(predicted_delta, target_delta)
    gripper_loss = F.binary_cross_entropy_with_logits(gripper_logits, target_gripper)

    total_loss = position_loss + gripper_weight * gripper_loss
    return total_loss, position_loss, gripper_loss


def run_epoch(model, loader, optimizer, device, position_scale, gripper_weight):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_position = 0.0
    total_gripper = 0.0
    total_samples = 0

    for images, states, actions in loader:
        images = images.to(device)
        states = states.to(device)
        actions = actions.to(device)

        with torch.set_grad_enabled(training):
            loss, position_loss, gripper_loss = compute_loss(
                model,
                images,
                states,
                actions,
                position_scale,
                gripper_weight)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = len(images)

        total_loss += loss.item() * batch_size
        total_position += position_loss.item() * batch_size
        total_gripper += gripper_loss.item() * batch_size
        total_samples += batch_size

    return {
        "total": total_loss / total_samples,
        "position": total_position / total_samples,
        "gripper": total_gripper / total_samples}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="vision_demonstrations")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--position-scale", type=float, default=100.0)
    p.add_argument("--gripper-weight", type=float, default=2.0)
    p.add_argument("--output", type=str, default="vision_policy_best.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    files = sorted(data_dir.glob("episode_*.npz"))

    # train, val split
    from sklearn.model_selection import train_test_split

    # Train, val split at the episode level
    train_files, val_files = train_test_split(files, test_size=args.val_fraction, random_state=args.seed, shuffle=True)
    print(f"Total episodes: {len(files)}")
    print(f"Train episodes: {len(train_files)}")
    print(f"Validation episodes: {len(val_files)}")

    train_dataset = VisionDataset(train_files)
    val_dataset = VisionDataset(val_files)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available())

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"num of frames in Train: {len(train_dataset)}")
    print(f"num of frames in Validation: {len(val_dataset)}")

    model = VisionPolicy(state_dim=12, pretrained=True, freeze_backbone=True).to(device)
    # update model params except pretrained resnet18's parameter
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.position_scale,
            args.gripper_weight)

        val_metrics = run_epoch(
            model,
            val_loader,
            None,
            device,
            args.position_scale,
            args.gripper_weight)

        print(
            f"EPOCH {epoch:03d}/{args.epochs} | "
            f"train={train_metrics['total']:.5f} | "
            f"val={val_metrics['total']:.5f} |"
            f"val_pos={val_metrics['position']:.5f} |"
            f"val_grip={val_metrics['gripper']:.5f}", flush=True)

        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]

            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "state_dim": 12,
                "position_scale": args.position_scale,
                "freeze_backbone": True,
                "pretrained_backbone": True,
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "train_episodes": [p.name for p in train_files],
                "val_episodes": [p.name for p in val_files],
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "gripper_weight": args.gripper_weight}

            torch.save(checkpoint, output_path)
            print(f"SAVE: {output_path} best_val={best_val_loss:.5f}", flush=True)

    print("Training complete.")
    print(f"Validation loss: {best_val_loss:.5f}")
    print(f"MODEL: {args.output}")


if __name__ == "__main__":
    main()