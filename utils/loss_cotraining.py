import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.gatedcrf import ModelLossSemsegGatedCRF


class CoTrainingLoss(nn.Module):
    """
    Co-training loss with reliability-weighted CE
    and gated CRF regularization.

    This loss is designed for noisy-label semantic segmentation
    and should be used in addition to standard segmentation losses
    (e.g., CE / Dice).
    """

    def __init__(self, scale=2, alpha=0.8, eps=1e-6):
        super().__init__()
        self.scale = scale
        self.alpha = alpha
        self.eps = eps

        # gated CRF module (created once)
        self.gatedcrf = ModelLossSemsegGatedCRF()

    def forward(self, logits, target, gate, image):
        """
        Args:
            logits : model predictions (N, C, H, W)
            target : ground-truth labels (N, H, W)
            gate   : reliability mask (N, 1, H, W), higher = more reliable
            image  : input image (N, 3, H, W)

        Returns:
            scalar loss
        """

        # ----------------------------------
        # 1. reliability-weighted CE
        # ----------------------------------
        loss_map = F.cross_entropy(logits, target, reduction="none")

        loss_ce = loss_map.mean()
        
        ce_gate = gate.squeeze(1)
        loss_masked = (loss_map * ce_gate).sum() / (ce_gate.sum() + self.eps)

        loss = (1 - self.alpha) * loss_ce + self.alpha * loss_masked

        # ----------------------------------
        # 2. gated CRF regularization
        # ----------------------------------
        image_ds = F.avg_pool2d(
            image, kernel_size=self.scale, stride=self.scale
        )
        logits_ds = F.avg_pool2d(
            logits, kernel_size=self.scale, stride=self.scale
        )
        gate_ds = F.avg_pool2d(
            gate, kernel_size=self.scale, stride=self.scale
        )

        # stop gradient in reliable regions
        logits_masked = logits_ds.detach() * gate_ds + logits_ds * (1 - gate_ds)

        prob = logits_masked.softmax(dim=1)

        loss_crf = self.gatedcrf(prob, image_ds)

        return loss + loss_crf

