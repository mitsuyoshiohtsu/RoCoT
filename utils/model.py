import torch
import torch.nn as nn
import torch.nn.functional as F

import segmentation_models_pytorch as smp

def make_deeplabv3plus(num_classes, encoder_name, encoder_weights, n_channels=3):
        model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            classes=num_classes,
            activation=None
        )
        # store metadata expected by other utilities
        model.n_channels = n_channels
        model.n_classes = num_classes
        model.bilinear = None
        return model

class Filter_gate(nn.Module):
    def __init__(self, num_classes, ndf=8, scale=2, loss_accumulation_steps=1):
        super().__init__()

        self.scale = scale
        self.loss_accumulation_steps = loss_accumulation_steps

        self.conv1 = nn.Conv2d(
            num_classes, num_classes,
            kernel_size=5, stride=scale, padding=2, bias=True
        )
        self.conv2 = nn.Conv2d(1, ndf, kernel_size=3, padding=1, bias=True)
        self.conv3 = nn.Conv2d(ndf, 1, kernel_size=3, padding=1, bias=True)

        self.up = nn.Upsample(
            scale_factor=scale, mode="bilinear", align_corners=False
        )

        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2, y, l_tot):
        """
        x1 : reference logits (N, C, H, W)
        x2 : student logits   (N, C, H, W)
        y  : one-hot labels   (N, C, H, W)
        l_tot : rolling loss buffer [K, 1, h, w]
        """

        # ----------------------------------
        # 1. CE loss map (downsampled)
        # ----------------------------------
        y_l = torch.argmax(y, dim=1)
        l_ce = F.cross_entropy(x2, y_l, reduction="none").unsqueeze(1)
        l_ce = F.avg_pool2d(
            l_ce, kernel_size=self.scale, stride=self.scale
        ).detach()  # no gradient needed

        # ----------------------------------
        # 2. update rolling buffer (FIXED SIZE)
        # ----------------------------------
        if l_tot.numel() == 0:
            l_tot = l_ce
        else:
            l_tot = torch.cat([l_tot, l_ce], dim=0)
            if l_tot.shape[0] > self.loss_accumulation_steps:
                l_tot = l_tot[-self.loss_accumulation_steps :]

        # ----------------------------------
        # 3. loss statistics
        # ----------------------------------
        std, mean = torch.std_mean(l_tot)
        m = (l_ce < (mean + 2 * std)).float()
        # m = torch.sigmoid(-(l_ce - mean) / (std + 1e-6))

        # ----------------------------------
        # 4. class-aware spatial gate
        # ----------------------------------
        z = self.tanh(self.conv1(x1))

        y_ds = F.interpolate(
            y,
            size=(z.shape[-2], z.shape[-1]),
            mode="nearest",
        )
        z = (z * y_ds).sum(dim=1, keepdim=True)

        z = self.conv2(z)
        z = self.conv3(z)
        g = self.sigmoid(z)

        # ----------------------------------
        # 5. gate supervision
        # ----------------------------------
        loss_gate = F.binary_cross_entropy(g, m)

        g = self.up(g)

        return loss_gate, g, l_tot