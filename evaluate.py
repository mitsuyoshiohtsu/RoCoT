import torch
from tqdm import tqdm
import numpy as np
from torchmetrics.classification import MulticlassConfusionMatrix


@torch.inference_mode()
def evaluate(net, dataloader, device, patch_size=None, ignore_index=None):
    net.eval()
    num_val_batches = len(dataloader)

    # support DataParallel or plain model
    model_obj = net.module if hasattr(net, "module") else net
    num_classes = getattr(model_obj, "n_classes", None)
    if num_classes is None:
        raise AttributeError("Model must define `n_classes`")

    # -------------------------------------------------
    # global confusion matrix (dataset-level)
    # -------------------------------------------------
    cm_metric = MulticlassConfusionMatrix(
        num_classes=num_classes,
        ignore_index=ignore_index,
    ).to(device)
    cm_metric.reset()

    for image, mask_true in tqdm(
        dataloader,
        total=num_val_batches,
        desc="Validation",
        unit="batch",
        leave=False,
    ):
        image = image.to(
            device, dtype=torch.float32, memory_format=torch.channels_last
        )
        mask_true = mask_true.to(device, dtype=torch.long)

        # ----------------------------------
        # tiled inference (optional)
        # ----------------------------------
        if patch_size is not None:
            # safety: tiled inference should be batch_size = 1
            assert image.size(0) == 1, \
                "Tiled inference requires batch_size=1"

            H, W = image.shape[-2:]
            Ny = max(1, int(np.ceil(H / patch_size)))
            Nx = max(1, int(np.ceil(W / patch_size)))

            OLy = int((Ny * patch_size - H) // (Ny - 1)) if Ny > 1 else 0
            OLx = int((Nx * patch_size - W) // (Nx - 1)) if Nx > 1 else 0

            logits = torch.zeros(
                1, num_classes, H, W, device=device
            )
            count_map = torch.zeros(
                1, 1, H, W, device=device
            )

            for ny in range(Ny):
                for nx in range(Nx):
                    y1 = ny * (patch_size - OLy)
                    x1 = nx * (patch_size - OLx)
                    y2 = min(y1 + patch_size, H)
                    x2 = min(x1 + patch_size, W)

                    if y1 >= H or x1 >= W:
                        continue

                    out = net(image[..., y1:y2, x1:x2])
                    if isinstance(out, dict):
                        out = out.get("out", list(out.values())[0])

                    logits[..., y1:y2, x1:x2] += out[..., : y2 - y1, : x2 - x1]
                    count_map[..., y1:y2, x1:x2] += 1

            logits = logits / torch.clamp(count_map, min=1.0)

        else:
            logits = net(image)
            if isinstance(logits, dict):
                logits = logits.get("out", list(logits.values())[0])

        # ----------------------------------
        # update confusion matrix
        # ----------------------------------
        preds = torch.argmax(logits, dim=1)  # (B, H, W)
        cm_metric.update(preds, mask_true)

    # -------------------------------------------------
    # compute metrics from global CM
    # -------------------------------------------------
    cm = cm_metric.compute().cpu()   # (C, C)

    TP = torch.diag(cm)
    FP = cm.sum(0) - TP
    FN = cm.sum(1) - TP

    denom = TP + FP + FN
    iou_per_class = TP / torch.clamp(denom, min=1)

    miou = iou_per_class[:-1].mean()

    return (
        iou_per_class.unsqueeze(0).numpy(),  # shape: (1, C)
        miou.item(),
        cm.numpy(),
    )


