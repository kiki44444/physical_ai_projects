import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

class RobotDataset(Dataset):
    """
    Extract dataset from demonstration files
    """
    def __init__(self, data_dir):
        observations = []
        actions = []

        files = sorted(Path(data_dir).glob("episode_*.npz"))

        for file in files:
            with np.load(file) as data:
                # number of recorded frames in the episode
                n = len(data["sim_time"])

                # goal position is constant within an episode
                # (3, )) -> (1, 3)
                # repeat it n times along the first axis
                # (1, 3) -> (n, 3)
                goal = np.tile(data["goal_position"].reshape(1, 3), (n, 1))

                # Observation
                # joint_position (n, 9)
                # ee_position (n, 3)
                # cube_position (n, 3)
                # goal (n, 3)
                # obs shape: (n, 18) obs of each frame
                obs = np.concatenate([data["joint_positions"], data["ee_position"], data["cube_position"], goal], axis=1)

                # action: dx, dy, dz, gripper_open
                # action delat: dx, dy, dz (n, 3)
                # gripper_open.reshape(-1, 1): (n, 1)
                # action shape: (n, 4)
                action = np.concatenate([data["action_delta"], data["gripper_open"].reshape(-1, 1)],axis=1)

                observations.append(obs)
                actions.append(action)

        self.observations = torch.tensor(np.concatenate(observations), dtype=torch.float32) # (N, 18)
        self.actions = torch.tensor(np.concatenate(actions), dtype=torch.float32)   # (N, 4)

        print("episodes:", len(files))
        print("observations:", self.observations.shape)
        print("actions:", self.actions.shape)

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        """
        return:
            observation of episode idx (n, 18)
            acions of episode idx (n, 4)

        * n = number of recorded frames
        """
        return (self.observations[idx], self.actions[idx])
