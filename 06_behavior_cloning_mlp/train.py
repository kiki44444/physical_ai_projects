import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from dataset import RobotDataset
from model import MLP

# 1. config
DATA_DIR = "../05_demonstration/demonstrations"
BATCH_SIZE = 128
EPOCHS = 50
LR = 1e-3
POSITION_SCALE = 100.0

# 2. dataset
dataset = RobotDataset(DATA_DIR)

# 3. episode
episode_lengths = []
for path in sorted(Path(DATA_DIR).glob("episode_*.npz")):
    with np.load(path) as data:
        episode_lengths.append(len(data["sim_time"]))

episode_indices = []
start = 0

# generate global frame indices for each episode
for length in episode_lengths:
    episode_indices.append(np.arange(start, start + length))
    start += length

# 4. train, val split
from sklearn.model_selection import train_test_split
train_episodes, val_episodes = train_test_split(np.arange(len(episode_indices)), test_size=0.2, shuffle=True)
train_indices = np.concatenate([episode_indices[i] for i in train_episodes]) # (N_train, )
val_indices = np.concatenate([episode_indices[i] for i in val_episodes])

# 5. downsampling
# downsample stationary frames in training set only.
# Keep all moving frames
# and enough stationary frames for about 30% stationary samples
TARGET_STATIONARY_RATIO = 0.30

train_actions = dataset.actions[train_indices, :3].numpy()  # extract gripper movement
is_stationary = np.all(np.isclose(train_actions, 0.0), axis=1)  # if all three movements are close to 0.0, than True (len(train_indices), )
stationary_indices = train_indices[is_stationary]
moving_indices = train_indices[~is_stationary]  # select only the dynamics (moving frame)

# 0.3 = n_stat / (n_stat + n_movi)
n_stationary = min(len(stationary_indices), int(len(moving_indices) * TARGET_STATIONARY_RATIO / (1.0 - TARGET_STATIONARY_RATIO)))

# random number generator
rng = np.random.default_rng()
# randomly select stationary frames
# replace=False: selecting the same index twice is not allowed
# size: number of frames to select
selected_stationary = rng.choice(stationary_indices, size=n_stationary, replace=False)

train_indices = np.concatenate([moving_indices, selected_stationary])   # (N_train, ) or (N_moving + 0.3 * N_stationary)
rng.shuffle(train_indices)

print("Moving train samples:", len(moving_indices))
print("Stationary train samples:", n_stationary)
print("Total train samples:", len(train_indices))
print("Stationary train ratio:", f"{n_stationary / len(train_indices):.2%}")

# keep val data unchanged
print("Validation samples:", len(val_indices))

train_loader = DataLoader(
    Subset(dataset, train_indices.tolist()),    # extract a subset from dataset
    batch_size=BATCH_SIZE,
    shuffle=True)

val_loader = DataLoader(
    Subset(dataset, val_indices.tolist()),
    batch_size=BATCH_SIZE,
    shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MLP().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

def compute_loss(position, gripper_logits, actions):
    # POSITION_SCALE
    # if the scale is not applied, the MSE(position loss) has the unit of "m"
    # , which leads too small loss value compared to the gripper loss.
    target_position = actions[:, :3] * POSITION_SCALE
    target_gripper = actions[:, 3:4]

    position_loss = F.mse_loss(position, target_position)
    gripper_loss = F.binary_cross_entropy_with_logits(gripper_logits, target_gripper)

    return position_loss + gripper_loss, position_loss, gripper_loss

best_val_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for obs, actions in train_loader:
        obs = obs.to(device)
        actions = actions.to(device)

        optimizer.zero_grad()

        position, gripper_logits = model(obs)
        loss, _, _ = compute_loss(position, gripper_logits, actions)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(obs)

    train_loss /= len(train_indices)    # total avg loss

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for obs, actions in val_loader:
            obs = obs.to(device)
            actions = actions.to(device)

            position, gripper_logits = model(obs)
            loss, _, _ = compute_loss(position, gripper_logits, actions)

            val_loss += loss.item() * len(obs)

    val_loss /= len(val_indices)    # total avg loss

    print(f"Epoch {epoch + 1:03d}/{EPOCHS} | Train: {train_loss:.5f} | Val: {val_loss:.5f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({"model_state_dict": model.state_dict(), "position_scale": POSITION_SCALE, "obs_dim": 18}, "mlp_best.pt")

print("Training complete!")
print("Best validation loss:", best_val_loss)