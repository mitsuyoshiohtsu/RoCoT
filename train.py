import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from pathlib import Path
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import csv
import shutil

# local utilities
from utils.loss_cotraining import CoTrainingLoss
from utils.model import make_deeplabv3plus, Filter_gate
from evaluate import evaluate
from utils.data_loading_deepglobe import LandCoverDataset
import segmentation_models_pytorch as smp

def train_model(
        model_1,
        model_2,
        filter_gate,
        device,
        dir_deepglobe,
        dir_checkpoint,
        epochs: int = 5,
        start_epoch: int = 1,
        n_classes: int = 7,
        batch_size: int = 1,
        patch_size: int = 128,
        lr_model: float = 1e-5,
        lr_gate: float = 1e-5,
        save_checkpoint: bool = True,
        weight_decay: float = 0.0,
        gradient_clipping: float = 1.0,
        preprocessing_fn=None,
        accumulation_steps=1,
):

    # DataLoaders (make num_workers configurable if desired)
    train_set = LandCoverDataset(
        dir_deepglobe, preprocessing=preprocessing_fn, patchsize=patch_size
    )
    val_set = LandCoverDataset(
        dir_deepglobe, preprocessing=preprocessing_fn, val=True, patchsize=2448
    )
    test_set = LandCoverDataset(
        dir_deepglobe, preprocessing=preprocessing_fn, test=True, patchsize=2448
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=max(1, os.cpu_count() // 2),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=max(1, os.cpu_count() // 2),
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=max(1, os.cpu_count() // 2),
        pin_memory=torch.cuda.is_available(),
    )
    n_train = len(train_set)

    # Optimizers and schedulers
    optimizer_1 = torch.optim.Adam(
    model_1.parameters(), lr=lr_model, weight_decay=weight_decay
    )
    optimizer_2 = torch.optim.Adam(
        model_2.parameters(), lr=lr_model, weight_decay=weight_decay
    )
    optimizer_gate = torch.optim.Adam(
        filter_gate.parameters(), lr=lr_gate
    )
    
    # Schedulers
    scheduler_1 = optim.lr_scheduler.ExponentialLR(optimizer_1, gamma=0.90)
    scheduler_2 = optim.lr_scheduler.ExponentialLR(optimizer_2, gamma=0.90)
    scheduler_gate = optim.lr_scheduler.ExponentialLR(optimizer_gate, gamma=0.90)


    # Losses
    criterion_cot = CoTrainingLoss(scale=2, alpha=0.8)
    criterion_dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
    
    # Resume-safe scheduler stepping
    if start_epoch > 1:
        for _ in range(start_epoch - 1):
            scheduler_1.step()
            scheduler_2.step()
            scheduler_gate.step()
    
    # Tracking
    max_iou_1 = 0.0
    max_iou_2 = 0.0
    
    # rolling loss buffer (IMPORTANT)
    l_tot = torch.empty(0, 1, 1, 1, device=device)

    for epoch in range(start_epoch, epochs + 1):
        model_1.train()
        model_2.train()
        filter_gate.train()
        batch_loss_1 = 0
        batch_loss_2 = 0
        accumulated_steps = 0

        with tqdm(total=n_train, desc=f'Epoch {epoch}/{epochs}', unit='img') as pbar:
            for i, batch in enumerate(train_loader):
                images, true_masks = batch

                images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                masks_1_pred = model_1(images)
                masks_2_pred = model_2(images)

                # Filter gate forward (detach predictions where appropriate)
                onehot = F.one_hot(true_masks, n_classes).permute(0, 3, 1, 2).float()
                
                loss_gate1, filter_g1, l_tot = filter_gate(
                    masks_1_pred.detach(),
                    masks_2_pred.detach(),
                    onehot,
                    l_tot,
                )
                loss_gate2, filter_g2, l_tot = filter_gate(
                    masks_2_pred.detach(),
                    masks_1_pred.detach(),
                    onehot,
                    l_tot,
                )

                loss_gate = (loss_gate1 + loss_gate2) / 2.0

                # Co-teaching losses
                loss_cot_1 = criterion_cot(
                    logits=masks_1_pred,
                    target=true_masks,
                    gate=filter_g2.detach(),
                    image=images,
                )
                loss_dice_1 = criterion_dice(masks_1_pred, true_masks)
                loss_1 = loss_cot_1 + loss_dice_1
                
                loss_cot_2 = criterion_cot(
                    logits=masks_2_pred,
                    target=true_masks,
                    gate=filter_g1.detach(),
                    image=images,
                )
                loss_dice_2 = criterion_dice(masks_2_pred, true_masks)
                loss_2 = loss_cot_2 + loss_dice_2

                loss = loss_gate + loss_1 + loss_2
                loss = loss / accumulation_steps
                loss.backward()
                
                accumulated_steps += 1
                pbar.update(images.shape[0])
                pbar.set_postfix({'loss_1 (batch)': loss_1.item(), 'loss_2 (batch)': loss_2.item()})

                del filter_g1, filter_g2

                if accumulated_steps % accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(filter_gate.parameters(), 1.0)
                    optimizer_gate.step()
                    optimizer_gate.zero_grad(set_to_none=True)
                    optimizer_1.step()
                    optimizer_1.zero_grad(set_to_none=True)
                    optimizer_2.step()
                    optimizer_2.zero_grad(set_to_none=True)

            # If gradients remain, step once more
            if accumulated_steps % accumulation_steps != 0:
                torch.nn.utils.clip_grad_norm_(filter_gate.parameters(), 1.0)
                optimizer_gate.step()
                optimizer_gate.zero_grad(set_to_none=True)
                optimizer_1.step()
                optimizer_1.zero_grad(set_to_none=True)
                optimizer_2.step()
                optimizer_2.zero_grad(set_to_none=True)

        scheduler_1.step()
        scheduler_2.step()
        scheduler_gate.step()

        # Evaluate on validation set
        val_score_1, val_miou_1, _ = evaluate(
            model_1, val_loader, device, patch_size=patch_size
        )
        val_score_2, val_miou_2, _ = evaluate(
            model_2, val_loader, device, patch_size=patch_size
        )
        print(f"[Epoch {epoch:03d}] Val mIoU 1: {val_miou_1:.4f}")
        print(f"[Epoch {epoch:03d}] Val mIoU 2: {val_miou_2:.4f}")


        Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
        with open(str(Path(dir_checkpoint) / 'latest_score_1.csv'), 'a') as f:
            writer = csv.writer(f)
            writer.writerow([epoch] + val_score_1.flatten().tolist())
        with open(str(Path(dir_checkpoint) / 'latest_score_2.csv'), 'a') as f:
            writer = csv.writer(f)
            writer.writerow([epoch] + val_score_2.flatten().tolist())

        Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
        mean_iou_1 = val_score_1.mean()
        mean_iou_2 = val_score_2.mean()
        
        save_1 = mean_iou_1 > max_iou_1
        save_2 = mean_iou_2 > max_iou_2
        
        if save_1:
            max_iou_1 = mean_iou_1
            state_dict = model_1.state_dict()
            state_dict['mask_values'] = train_set.mask_values
            state_dict['end_epoch'] = epoch
            torch.save(state_dict, str(Path(dir_checkpoint) / 'checkpoint_1.pth'))
        if save_2:
            max_iou_2 = mean_iou_2
            state_dict = model_2.state_dict()
            state_dict['mask_values'] = train_set.mask_values
            state_dict['end_epoch'] = epoch
            torch.save(state_dict, str(Path(dir_checkpoint) / 'checkpoint_2.pth'))

    # Load best checkpoints (robust pop semantics)
    def _load_state_into(model_obj, path):
        st = torch.load(path, map_location=device)
        st.pop('mask_values', None)
        st.pop('end_epoch', None)
        model_obj.load_state_dict(st)

    _load_state_into(model_1, str(Path(dir_checkpoint) / 'checkpoint_1.pth'))
    _load_state_into(model_2, str(Path(dir_checkpoint) / 'checkpoint_2.pth'))

    # Evaluate on test set and store confusion matrices
    _, test_miou_1, cm_1 = evaluate(
        model_1, test_loader, device, patch_size=patch_size
    )
    _, test_miou_2, cm_2 = evaluate(
        model_2, test_loader, device, patch_size=patch_size
    )
    
    print(f"[Last Epoch {epoch:03d}] Test mIoU 1: {test_miou_1:.4f}")
    print(f"[Last Epoch {epoch:03d}] Test mIoU 2: {test_miou_2:.4f}")

    with open(str(Path(dir_checkpoint) / 'latest_cm_1.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerows(cm_1)
    with open(str(Path(dir_checkpoint) / 'latest_cm_2.csv'), 'w') as f:
        writer = csv.writer(f)
        writer.writerows(cm_2)

def get_args():
    parser = argparse.ArgumentParser(description='Train DeepLabV3+ models with co-teaching on DeepGlobe-like dataset')
    parser.add_argument('--data-dir', type=str, default='../deepglobe',
                        help='Path to dataset root')
    parser.add_argument('--checkpoint-dir', type=str, default="checkpoints",
                        help='Directory to save checkpoints')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=80, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=6, help='Batch size')
    parser.add_argument('--patch-size', '-p', dest='patch_size', metavar='P', type=int, default=512, help='Patch size')
    parser.add_argument('--n_channels', '-n', dest='n_channels', metavar='N', type=int, default=3, help='Number of channels')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=8e-5, help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default=False, help='Load model from a .pth file (optional)')
    parser.add_argument('--bilinear', action='store_true', default=False, help='(unused) keep parity with previous flags')
    parser.add_argument('--classes', '-c', type=int, default=7, help='Number of classes')
    parser.add_argument('--accumulation_steps', '-as', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--encoder', type=str, default='resnet50', help='Encoder name for DeepLabV3+ (smp)')
    parser.add_argument('--encoder-weights', type=str, default='imagenet', help='Encoder weights for DeepLabV3+ (smp)')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Resolve directories
    dir_deepglove = args.data_dir
    if dir_deepglove is None:
        raise RuntimeError('Dataset directory not provided. Set --data-dir or SM_CHANNEL_TRAINING env var.')

    dir_checkpoint = args.checkpoint_dir

    # Model creation: DeepLabV3+ (segmentation_models_pytorch)
    ENCODER = args.encoder
    ENCODER_WEIGHTS = args.encoder_weights
    NUM_CLASSES = args.classes

    try:
        preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)
    except Exception:
        # If getting preprocessing fn fails, continue with None
        preprocessing_fn = None

    model_1 = make_deeplabv3plus(NUM_CLASSES, ENCODER, ENCODER_WEIGHTS)
    model_2 = make_deeplabv3plus(NUM_CLASSES, ENCODER, ENCODER_WEIGHTS)

    # move to channels_last memory format (optional)
    model_1 = model_1.to(memory_format=torch.channels_last)
    model_2 = model_2.to(memory_format=torch.channels_last)

    filter_gate = Filter_gate(num_classes=NUM_CLASSES, scale=2)

    model_1.to(device=device)
    model_2.to(device=device)
    filter_gate.to(device=device)

    # adjust batch size by accumulation steps (validate divisibility)
    if args.batch_size < args.accumulation_steps:
        raise ValueError('batch-size must be >= accumulation_steps')
    batch_size = int(args.batch_size // args.accumulation_steps)

    # Launch training
    train_model(
        model_1=model_1,
        model_2=model_2,
        filter_gate=filter_gate,
        device=device,
        dir_deepglobe=args.data_dir,
        dir_checkpoint=args.checkpoint_dir,
        epochs=args.epochs,
        start_epoch=1,
        n_classes=args.classes,
        batch_size=batch_size,
        patch_size=args.patch_size,
        lr_model = args.lr,
        lr_gate = args.lr,
        preprocessing_fn=preprocessing_fn,
        accumulation_steps=args.accumulation_steps,
    )