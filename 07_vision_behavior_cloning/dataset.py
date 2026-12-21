import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights

class VisionDataset(Dataset):
    def __init__(self, files):
        self.images = []
        self.states = []
        self.actions = []

        for path in files:
            with np.load(path, allow_pickle=False) as data:
                rgb = data["rgb"].astype(np.uint8)
                joints = data["joint_positions"].astype(np.float32)
                ee = data["ee_position"].astype(np.float32)
                delta = data["action_delta"].astype(np.float32)
                gripper = data["gripper_open"].astype(np.float32).reshape(-1, 1)

                states = np.concatenate([joints, ee], axis=1)
                actions = np.concatenate([delta, gripper], axis=1)

                n = len(rgb)

                if rgb.shape != (n, 224, 224, 3):
                    raise ValueError(f"Unexpected RGB shape in {path}: {rgb.shape}")

                if states.shape != (n, 12):
                    raise ValueError(f"Unexpected state shape in {path}: {states.shape}")

                if actions.shape != (n, 4):
                    raise ValueError(f"Unexpected action shape in {path}: {actions.shape}")

                if not np.isfinite(states).all() or not np.isfinite(actions).all():
                    raise ValueError(f"Non finite values in {path}")

                self.images.append(rgb)
                self.states.append(states)
                self.actions.append(actions)

        self.images = np.concatenate(self.images, axis=0)   # (N, 224, 224, 3)
        self.states = torch.from_numpy(np.concatenate(self.states, axis=0)) # (N, 12)
        self.actions = torch.from_numpy(np.concatenate(self.actions, axis=0))   # (N, 4)

        # for input image transformation
        self.transform = ResNet18_Weights.DEFAULT.transforms()

    def __len__(self):
        return len(self.states)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1)    # (3, 224, 224)
        image = self.transform(image)
        state = self.states[index]
        action = self.actions[index]
        return image, state, action