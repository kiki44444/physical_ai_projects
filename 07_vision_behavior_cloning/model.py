import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

class VisionPolicy(nn.Module):
    """
    Input: vision + robot state
    Output: movement (dx, dy, dz) + gripper state logit (open/close)
    
    1. vision encoder: Resnet18
    2. state encoder: linear + ReLU
    3. fusion network: MLP
    4. head layers: linear
    """
    def __init__(self, state_dim=12, pretrained=True, freeze_backbone=True):
        super().__init__()
        # 1. vision encoder
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.visual_encoder = resnet18(weights=weights)
        # change the last fully connected layer of resnet18
        self.visual_encoder.fc = nn.Identity()  # 512 features (512 -> 512)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for param in self.visual_encoder.parameters():  # fix resnet18
                param.requires_grad_(False)
        
        # 2. state encoder
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU())

        # 3. fusion network: learns vision and state info interaction
        self.policy = nn.Sequential(
            nn.Linear(576, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU())

        # 4. head layers
        self.position_head = nn.Linear(128, 3)
        self.gripper_head = nn.Linear(128, 1)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.visual_encoder.eval()
        return self

    def forward(self, images, robot_states):
        """
        param:
            images (B, 3, 224, 224)
            robot_states (B, 12)
        return:
            predicted postion (B, 3)
            predicted gripper state (B, 1)
        """
        visual_features = self.visual_encoder(images)   # (B, 512)
        state_features = self.state_encoder(robot_states)   # (B, 64)
        fused = torch.cat((visual_features, state_features), dim=1) # (B, 576)
        features = self.policy(fused)   # (B, 128)
        return self.position_head(features), self.gripper_head(features)
