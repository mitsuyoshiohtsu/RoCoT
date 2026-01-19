from typing import List, Dict, Optional
import torch
import torch.nn.functional as F


class ModelLossSemsegGatedCRF(torch.nn.Module):
    def forward(
        self,
        y_hat_softmax: torch.Tensor,
        sample: torch.Tensor,
        kernels_desc: List[Dict] = [{"weight": 0.04, "xy": 6, "rgb": 0.1}],
        kernels_radius: int = 5,
        mask_src: Optional[torch.Tensor] = None,
        mask_dst: Optional[torch.Tensor] = None,
        compatibility: Optional[torch.Tensor] = None,
        custom_modality_downsamplers: Optional[dict] = None,
        include_kernel_sum: bool = False,
    ):
        assert y_hat_softmax.dim() == 4, "Prediction must be a NCHW batch"
        N, C, height_pred, width_pred = y_hat_softmax.shape
        device = y_hat_softmax.device

        # Create kernels according to descriptor
        kernels = self._create_kernels(
            kernels_desc,
            kernels_radius,
            sample,
            N,
            height_pred,
            width_pred,
            device,
            custom_modality_downsamplers,
        )

        denom = N * height_pred * width_pred

        def resize_fix_mask(mask: torch.Tensor, name: str):
            assert mask.dim() == 4 and mask.shape[:2] == (N, 1) and mask.dtype == torch.float32, (
                f"{name} mask must be a NCHW batch with C=1 and dtype float32"
            )
            if mask.shape[2:] != (height_pred, width_pred):
                mask = ModelLossSemsegGatedCRF._downsample(
                    mask, "mask", height_pred, width_pred, custom_modality_downsamplers
                )
            mask = mask.clone()
            mask[mask != mask] = 0.0  # handle NaN
            mask[mask < 1.0] = 0.0  # handle edges of mask after interpolation
            return mask

        if mask_src is not None:
            mask_src = resize_fix_mask(mask_src, "Source")
            denom = mask_src.sum().clamp(min=1.0)
            mask_src = self._unfold(mask_src, kernels_radius)
            kernels = kernels * mask_src

        if mask_dst is not None:
            mask_dst = resize_fix_mask(mask_dst, "Destination")
            denom = mask_dst.sum().clamp(min=1.0)
            mask_dst = mask_dst.view(N, 1, 1, 1, height_pred, width_pred)
            kernels = kernels * mask_dst

        y_hat_unfolded = self._unfold(y_hat_softmax, kernels_radius)

        product_kernel_x_y_hat = (kernels * y_hat_unfolded).view(
            N, C, (kernels_radius * 2 + 1) ** 2, height_pred, width_pred
        ).sum(dim=2, keepdim=False)

        if compatibility is None:
            # Pott's model shortcut
            loss = -(product_kernel_x_y_hat * y_hat_softmax).sum()
            if include_kernel_sum:
                loss = kernels.sum() + loss
        else:
            # Validate compatibility matrix
            assert compatibility.shape == (C, C), f"Compatibility matrix expected shape [{C}x{C}]"
            if torch.any(compatibility < 0):
                raise ValueError("Compatibility matrix must not have negative values")
            # Ensure diagonal is zero
            diag_sum = torch.diagonal(compatibility).sum()
            if diag_sum.item() != 0:
                raise ValueError("Compatibility matrix diagonal must be 0")

            # Normalize compatibility rows (L1) and scale
            compat = (C - 1) * F.normalize(compatibility.float().to(device), p=1, dim=1)
            y_hat_CxNHW = y_hat_softmax.permute(1, 0, 2, 3).contiguous().view(C, -1)  # C x (N*H*W)
            product_kernel_x_y_hat_NHWxC = product_kernel_x_y_hat.permute(0, 2, 3, 1).contiguous().view(-1, C)  # (N*H*W) x C
            product_CxC = torch.mm(y_hat_CxNHW, product_kernel_x_y_hat_NHWxC)
            loss = (compat * product_CxC).sum()

        return loss / denom

    @staticmethod
    def _downsample(img: torch.Tensor, modality: str, height_dst: int, width_dst: int, custom_modality_downsamplers: Optional[dict]):
        """
        Downsample `img` to the destination size. If a custom downsampler exists for the modality, use it.
        """
        if custom_modality_downsamplers is not None and modality in custom_modality_downsamplers:
            f_down = custom_modality_downsamplers[modality]
        else:
            f_down = F.adaptive_avg_pool2d
        return f_down(img, (height_dst, width_dst))

    @staticmethod
    def _create_kernels(
        kernels_desc,
        kernels_radius,
        sample,
        N,
        height_pred,
        width_pred,
        device,
        custom_modality_downsamplers,
    ):
        """
        Build combined kernels from modality descriptors.
        Each descriptor is a dict with a 'weight' and other modalities specifying sigma values.
        """
        kernels = None
        for desc in kernels_desc:
            weight = desc.get("weight", 1.0)
            features = []
            for modality, sigma in desc.items():
                if modality == "weight":
                    continue
                if sigma == 0:
                    raise ValueError(f"Kernel descriptor sigma for modality '{modality}' must be non-zero")
                if modality == "xy":
                    feature = ModelLossSemsegGatedCRF._get_mesh(N, height_pred, width_pred, device)
                else:
                    # use the provided sample (e.g., RGB image)
                    feature = sample
                    feature = ModelLossSemsegGatedCRF._downsample(
                        feature, modality, height_pred, width_pred, custom_modality_downsamplers
                    )
                # ensure float32 on correct device
                feature = feature.to(device=device, dtype=torch.float32)
                feature = feature / float(sigma)
                features.append(feature)
            # concat along channel dimension
            features = torch.cat(features, dim=1)
            kernel = weight * ModelLossSemsegGatedCRF._create_kernels_from_features(features, kernels_radius)
            kernels = kernel if kernels is None else kernel + kernels
        return kernels

    @staticmethod
    def _create_kernels_from_features(features: torch.Tensor, radius: int):
        """
        Given feature maps N x C x H x W, compute Gaussian kernels for each spatial neighborhood.
        Returns kernels shaped [N, 1, diameter, diameter, H, W]
        """
        assert features.dim() == 4, "Features must be a NCHW batch"
        N, C, H, W = features.shape
        2 * radius + 1
        kernels = ModelLossSemsegGatedCRF._unfold(features, radius)  # N, C, diameter, diameter, H, W
        # subtract center feature vector (broadcasted)
        center = kernels[:, :, radius, radius, :, :].view(N, C, 1, 1, H, W)
        kernels = kernels - center
        # Gaussian on squared distances (sum over feature channels)
        kernels = (-0.5 * kernels ** 2).sum(dim=1, keepdim=True).exp()  # N, 1, diameter, diameter, H, W
        # zero self-contribution
        kernels[:, :, radius, radius, :, :] = 0.0
        return kernels

    @staticmethod
    def _get_mesh(N: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        """
        Return spatial mesh as two channels [x, y] shaped [N, 2, H, W].
        x ranges 0..W-1 across last dim, y ranges 0..H-1 across second-last dim.
        """
        xs = torch.arange(0, W, dtype=torch.float32, device=device).view(1, 1, 1, W).repeat(N, 1, H, 1)
        ys = torch.arange(0, H, dtype=torch.float32, device=device).view(1, 1, H, 1).repeat(N, 1, 1, W)
        return torch.cat((xs, ys), dim=1)

    @staticmethod
    def _unfold(img: torch.Tensor, radius: int) -> torch.Tensor:
        """
        Unfold a NCHW tensor into local neighbourhoods and reshape into
        (N, C, diameter, diameter, H, W).
        """
        assert img.dim() == 4, "Unfolding requires NCHW batch"
        N, C, H, W = img.shape
        diameter = 2 * radius + 1
        # F.unfold -> shape (N, C*diameter*diameter, L) where L = H*W (with padding)
        unfolded = F.unfold(img, kernel_size=diameter, dilation=1, padding=radius, stride=1)
        return unfolded.view(N, C, diameter, diameter, H, W)