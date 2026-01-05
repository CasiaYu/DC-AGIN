# cross_modal_AGIN.py
# Cross-Modal Attention Graph Isomorphism Network

import torch
import torch.nn as nn
import torch.nn.functional as F
from attentiongin_conv import GINConvWithAttention


class CrossModalAGIN(nn.Module):
    """
    Cross-Modal Attention Graph Isomorphism Network.
    
    Processes EEG (62 channels) and fNIRS (36 channels: 18 HBO + 18 HBR) signals
    using graph attention mechanism for cross-modal feature alignment.
    
    Args:
        num_classes: Number of emotion classes (default: 4)
        proj_dim: Projection dimension for contrastive learning
        dropout: Dropout rate
    """
    def __init__(self, num_classes: int = 4, proj_dim: int = 32, dropout: float = 0.6):
        super().__init__()
        self.dropout = dropout

        # Layer 1: 5 -> 8
        mlp1 = nn.Sequential(nn.Linear(5, 8), nn.ReLU(), nn.Linear(8, 8))
        self.conv1 = GINConvWithAttention(mlp1, in_channels=5, eps=0.0, train_eps=False, dropout=0.0)
        self.res1 = nn.Linear(5, 8)
        
        # Layer 2: 8 -> 8
        mlp2 = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
        self.conv2 = GINConvWithAttention(mlp2, in_channels=8, eps=0.0, train_eps=False, dropout=0.0)
        self.res2 = nn.Identity()

        # Projection layers for cross-modal contrastive learning
        self.eeg_proj = nn.Linear(62 * 8, proj_dim)
        self.fnirs_proj = nn.Linear(36 * 8, proj_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(98 * 8, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )
    
    def encode(self, x, edge_index):
        """Graph convolution encoder."""
        out1 = self.conv1(x, edge_index)
        x1 = F.relu(out1 + self.res1(x))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        
        out2 = self.conv2(x1, edge_index)
        x2 = F.relu(out2 + self.res2(x1))
        return x2

    def forward(self, data):
        """
        Forward pass.
        
        Args:
            data: Data object with attributes:
                - eeg: EEG node features [B*62, 5]
                - fnirs: fNIRS node features [B*36, 5] (HBO + HBR fused)
                - eeg_edge_index: EEG edge index
                - fnirs_edge_index: fNIRS edge index
                - eeg_batch: EEG batch index
        
        Returns:
            logits: Classification logits [B, num_classes]
            eeg_z: EEG projected features [B, proj_dim]
            fnirs_z: fNIRS projected features [B, proj_dim]
        """
        B = int(data.eeg_batch.max().item()) + 1
        
        # Encode EEG and fNIRS separately
        eeg_h = self.encode(data.eeg, data.eeg_edge_index).reshape(B, 62, 8)
        fnirs_h = self.encode(data.fnirs, data.fnirs_edge_index).reshape(B, 36, 8)
        
        # Flatten
        eeg_flat = eeg_h.reshape(B, -1)
        fnirs_flat = fnirs_h.reshape(B, -1)
        
        # Project to contrastive learning space
        eeg_z = F.normalize(self.eeg_proj(eeg_flat), dim=-1)
        fnirs_z = F.normalize(self.fnirs_proj(fnirs_flat), dim=-1)
        
        # Classification
        all_flat = torch.cat([eeg_flat, fnirs_flat], dim=-1)
        logits = self.classifier(all_flat)
        
        return logits, eeg_z, fnirs_z


class CrossModalContrastiveLoss(nn.Module):
    """
    Cross-modal contrastive loss.
    
    Aligns EEG and fNIRS feature representations by treating
    corresponding samples as positive pairs.
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, eeg_z, fnirs_z):
        B = eeg_z.size(0)
        if B < 2:
            return torch.tensor(0.0, device=eeg_z.device, requires_grad=True)
        logits = torch.matmul(eeg_z, fnirs_z.t()) / self.temperature
        labels = torch.arange(B, device=eeg_z.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


class CrossSubjectSupConLoss(nn.Module):
    """
    Cross-subject supervised contrastive loss.
    
    Encourages samples with the same label but from different subjects
    to be closer in the feature space, improving cross-subject generalization.
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels, sids):
        B = features.size(0)
        if B < 2:
            return torch.tensor(0.0, device=features.device, requires_grad=True)
        
        features = F.normalize(features, dim=-1)
        sim = torch.matmul(features, features.t()) / self.temperature
        
        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        sid_ne = sids.unsqueeze(0) != sids.unsqueeze(1)
        pos_mask = (label_eq & sid_ne).float()
        mask = ~torch.eye(B, dtype=torch.bool, device=features.device)
        pos_counts = pos_mask.sum(dim=1)
        
        if (pos_counts == 0).all():
            return torch.tensor(0.0, device=features.device, requires_grad=True)
        
        exp_sim = torch.exp(sim) * mask.float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))
        mean_log_pos = (log_prob * pos_mask).sum(dim=1) / (pos_counts + 1e-8)
        loss = -mean_log_pos[pos_counts > 0].mean()
        
        return loss if not torch.isnan(loss) else torch.tensor(0.0, device=features.device, requires_grad=True)
