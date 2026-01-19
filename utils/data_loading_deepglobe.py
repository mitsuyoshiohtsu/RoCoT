from __future__ import annotations

import logging
import numpy as np
import os
import torch
import pandas as pd
# from osgeo import gdal
import rasterio
from rasterio.windows import Window
from typing import Optional
import albumentations as album
import random
import warnings
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings(
    "ignore",
    category=NotGeoreferencedWarning,
)

def get_training_augmentation():
    train_transform = [
        album.HorizontalFlip(p=0.5),
        album.VerticalFlip(p=0.5),
        album.RandomRotate90(p=0.5)
    ]
    return album.Compose(train_transform)

def to_tensor(x, **kwargs):
    return x.transpose(2, 0, 1).astype('float32')

def get_preprocessing(preprocessing_fn=None):
    """Construct preprocessing transform    
    Args:
        preprocessing_fn (callable): data normalization function 
            (can be specific for each pretrained neural network)
    Return:
        transform: albumentations.Compose
    """
    _transform = []
    if preprocessing_fn:
        _transform.append(album.Lambda(image=preprocessing_fn))
    _transform.append(album.Lambda(image=to_tensor, mask=to_tensor))
        
    return album.Compose(_transform)


def one_hot_encode(label, label_values):
    """
    Convert a segmentation image label array to one-hot format
    by replacing each pixel value with a vector of length num_classes
    # Arguments
        label: The 2D array segmentation image label
        label_values
        
    # Returns
        A 2D array with the same width and hieght as the input, but
        with a depth size of num_classes
    """
    semantic_map = []
    for colour in label_values:
        equality = np.equal(label, colour[:, None, None])
        class_map = np.all(equality, axis = 0)
        semantic_map.append(class_map)
    semantic_map = np.stack(semantic_map, axis=0)

    return semantic_map

def reverse_one_hot(image):
    """
    Transform a 2D array in one-hot format (depth is num_classes),
    to a 2D array with only 1 channel, where each pixel value is
    the classified class key.
    # Arguments
        image: The one-hot format image 
        
    # Returns
        A 2D array with the same width and hieght as the input, but
        with a depth size of 1, where each pixel value is the classified 
        class key.
    """
    x = np.argmax(image, axis = 0)
    return x

def select_class_rgb_values(DATA_DIR, select_classes=None):
    """
    Read class_dict.csv and return RGB values for requested classes.

    - DATA_DIR: path to dataset root containing class_dict.csv
    - select_classes: optional list of class names to select (case-insensitive).
      If None, returns all class rgb values (in the order present in class_dict.csv).

    Returns:
      np.ndarray of shape (num_selected_classes, 3)
    """
    class_csv = os.path.join(DATA_DIR, "class_dict.csv")
    if not os.path.exists(class_csv):
        raise FileNotFoundError(f"class_dict.csv not found at {class_csv}")
    class_dict = pd.read_csv(class_csv)
    if select_classes is None:
        # Return all classes' RGB values
        class_rgb_values = class_dict[["r", "g", "b"]].values.astype(int).tolist()
        return np.array(class_rgb_values)
    # Robust lookup: case-insensitive matching with warning for missing classes
    class_names = [str(x).lower() for x in class_dict["name"].tolist()]
    requested = [cls.lower() for cls in select_classes]
    indices = []
    missing = []
    for cls in requested:
        try:
            idx = class_names.index(cls)
            indices.append(idx)
        except ValueError:
            missing.append(cls)
    if missing:
        logging.warning(f"Requested classes not found in class_dict.csv: {missing}. Returning only found classes.")
    if len(indices) == 0:
        raise ValueError("None of the requested classes were found in class_dict.csv")
    class_rgb_values = class_dict[["r", "g", "b"]].values.astype(int)
    return np.array(class_rgb_values[indices])


def make_df(DATA_DIR):
    metadata_df = pd.read_csv(os.path.join(DATA_DIR, 'metadata.csv'))
    metadata_df = metadata_df[metadata_df['split']=='train']
    metadata_df = metadata_df[['image_id', 'sat_image_path', 'mask_path']]
    metadata_df['sat_image_path'] = metadata_df['sat_image_path'].apply(
        lambda img_pth: os.path.join(DATA_DIR, img_pth)
    )
    metadata_df['mask_path'] = metadata_df['mask_path'].apply(
        lambda img_pth: os.path.join(DATA_DIR, img_pth)
    )
    return metadata_df



def load_image(filename, rand=None, cropsize=None):
    """
    Load image using Rasterio and optionally return a random or centered crop.

    Parameters
    ----------
    filename : str or Path
        Path to raster file
    rand : tuple(float, float), optional
        (rx, ry) in [0, 1] for random crop location
    cropsize : int, optional
        Pixel size for square crop. If None, return full image.

    Returns
    -------
    src : np.ndarray
        Image array with shape (C, H, W)
    """

    with rasterio.open(filename) as ds:
        # Rasterio: width = cols, height = rows
        width = ds.width
        height = ds.height

        # ----------------------------------------
        # Case 1: no crop → read full image
        # ----------------------------------------
        if cropsize is None:
            src = ds.read()   # (C, H, W)
            return src

        # ----------------------------------------
        # Case 2: crop larger than image → fallback
        # ----------------------------------------
        if cropsize > width or cropsize > height:
            src = ds.read()
            return src

        # ----------------------------------------
        # Compute crop offset
        # ----------------------------------------
        if rand is not None:
            # random crop
            rx, ry = float(rand[0]), float(rand[1])
            xoff = int((width - cropsize) * rx)
            yoff = int((height - cropsize) * ry)
        else:
            # center crop
            xoff = width // 2 - cropsize // 2
            yoff = height // 2 - cropsize // 2

        # clip to valid range (IMPORTANT)
        xoff = int(np.clip(xoff, 0, width - cropsize))
        yoff = int(np.clip(yoff, 0, height - cropsize))

        # ----------------------------------------
        # Rasterio window read
        # ----------------------------------------
        win = Window(
            col_off=xoff,
            row_off=yoff,
            width=cropsize,
            height=cropsize,
        )

        src = ds.read(window=win)   # (C, cropsize, cropsize)

    return src

class LandCoverDataset(torch.utils.data.Dataset):
    """
    DeepGlobe-style Land Cover dataset.

    Reads images and masks (RGB mask images where each class has a color),
    applies optional augmentation and preprocessing, and returns tensors
    suitable for PyTorch models.

    Notes on data flow:
    - load_image returns a NumPy array in CHW order (channels, H, W) when using GDAL.ReadAsArray
    - one_hot_encode expects a label image in H x W x 3 (RGB) and returns C x H x W
    - We transpose shapes to H x W x C prior to passing to albumentations (which expects HWC)
    - get_preprocessing (albumentations) returns CHW arrays (via album.Lambda with to_tensor)
    - reverse_one_hot takes CHW one-hot and returns H x W integer class indices
    """

    def __init__(
        self,
        DATA_DIR,
        val: bool = False,
        test: bool = False,
        df: "pd.DataFrame | None" = None,
        class_rgb_values: "np.ndarray | None" = None,
        augmentation: "A.Compose | None" = None,
        preprocessing: "A.Compose | None" = None,
        patchsize: int | None = 256,
        select_classes: list[str] | None = None,
    ):
        # Accept either string or Path for DATA_DIR
        DATA_DIR = str(DATA_DIR)

        # Load metadata dataframe (do not filter by split here)
        if df is None:
            df = make_df(DATA_DIR)
        else:
            # copy to avoid modifying caller's df
            df = df.copy()

        # Determine subset
        if val:
            self.subset = "val"
        elif test:
            self.subset = "test"
        else:
            self.subset = "train"

        # Read split filename list
        split_map = {
            "train": "train.txt",
            "val": "crossvali.txt",
            "test": "test.txt",
        }

        file_path = os.path.join("tile_id", split_map[self.subset])
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Split file not found: {file_path}")
        with open(file_path, "r") as f:
            lst = f.read().splitlines()

        # Build a filename column and filter
        df["filename"] = df["sat_image_path"].apply(lambda p: os.path.basename(p))
        filtered_df = df[df["filename"].isin(lst)]
        if filtered_df.empty:
            raise ValueError(
                f"No entries found for split '{self.subset}' using {file_path}. "
                "Check metadata.csv and the split files."
            )

        # store paths as lists
        self.image_paths = filtered_df["sat_image_path"].tolist()
        self.mask_paths = filtered_df["mask_path"].tolist()

        # Class RGB mapping: either provided or read from class_dict.csv
        if class_rgb_values is None:
            # Use select_classes if provided to pick a subset, otherwise default internal selection
            if select_classes is None:
                # default to the original set used by the project
                select_classes = [
                    "urban_land",
                    "agriculture_land",
                    "rangeland",
                    "forest_land",
                    "water",
                    "barren_land",
                    "unknown",
                ]
            try:
                self.class_rgb_values = select_class_rgb_values(DATA_DIR, select_classes=select_classes)
            except Exception:
                # fallback: return all classes if the requested ones aren't available
                logging.warning(
                    "select_class_rgb_values failed for requested classes; falling back to returning all classes."
                )
                self.class_rgb_values = select_class_rgb_values(DATA_DIR, select_classes=None)
        else:
            self.class_rgb_values = np.array(class_rgb_values)

        # Keep a Python list for saving into checkpoints (mask values)
        self.mask_values = self.class_rgb_values.tolist()

        # Augmentation and preprocessing
        if augmentation is None:
            # default training augmentation only for train subset
            self.augmentation = get_training_augmentation() if self.subset == "train" else None
        else:
            self.augmentation = augmentation

        # preprocessing_fn should be an albumentations.Compose created by get_preprocessing
        self.preprocessing = preprocessing if preprocessing is not None else get_preprocessing(None)

        self.patchsize = patchsize

    def get_mask_only(self, idx, rand=None, cropsize=None):
        """
        Lightweight access: return the mask as integer class indices (H x W).
        This method avoids applying augmentations or preprocessing and is useful
        for samplers that need class distributions.
        """
        mask_arr = load_image(self.mask_paths[idx], rand=rand, cropsize=cropsize, scale=None)
        # mask_arr from GDAL is generally CHW (C,H,W) if multi-channel; convert to HWC for one_hot_encode
        if mask_arr.ndim == 3:
            mask_hwc = mask_arr.transpose(1, 2, 0)
        else:
            # single channel mask (unlikely for RGB masks) — expand dims
            mask_hwc = np.expand_dims(mask_arr, axis=-1)
        # one-hot encode using the stored class_rgb_values and convert to class indices
        oh = one_hot_encode(mask_hwc, self.class_rgb_values).astype("float")
        # oh is C x H x W; reverse_one_hot accepts C x H x W
        class_idx = reverse_one_hot(oh)
        return class_idx

    def __getitem__(self, i):
        # Read images and masks; for training use random crop offsets, else center crop
        if self.subset == "train":
            rand = [random.random(), random.random()]
            mask = load_image(self.mask_paths[i], rand=rand, cropsize=self.patchsize)
            image = load_image(self.image_paths[i], rand=rand, cropsize=self.patchsize)
        else:
            mask = load_image(self.mask_paths[i], rand=None, cropsize=self.patchsize)
            image = load_image(self.image_paths[i], rand=None, cropsize=self.patchsize)

        # Validate returned types/shape
        if mask is None:
            raise RuntimeError(f"Failed to load mask at: {self.mask_paths[i]}")
        if image is None:
            raise RuntimeError(f"Failed to load image at: {self.image_paths[i]}")
            
        # Convert mask RGB -> one-hot (C, H, W), then to HWC for albumentations
        mask_oh = one_hot_encode(mask, self.class_rgb_values).astype("float")  # shape C x H x W

        image = image.transpose(1, 2, 0) # H x W x C
        mask_hwc = mask_oh.transpose(1, 2, 0)  # H x W x C

        # Apply augmentation (albumentations expects HWC)
        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask_hwc)
            image, mask_hwc = sample["image"], sample["mask"]

        # Preprocessing: normalize and convert to CHW (to_tensor used inside get_preprocessing)
        if self.preprocessing:
            # Ensure image values are in [0,255] scale before dividing if needed
            image = image.astype("float32") / 255.0
            image = self.preprocessing(image)
        else:
            # fallback transforms: convert to CHW and keep mask as CHW
            image = image.astype("float32") / 255.0

        image = image.transpose(2, 0, 1) # C x H x W
        mask_chw = mask_hwc.transpose(2, 0, 1) # C x H x W
        
        # mask_chw is C x H x W (float); convert back to class indices (H x W)
        mask_idx = reverse_one_hot(mask_chw)

        # Convert to tensors
        image_t = torch.as_tensor(image.copy()).float().contiguous()
        mask_t = torch.as_tensor(mask_idx.copy()).long().contiguous()

        return image_t, mask_t

    def __len__(self):
        return len(self.image_paths)

    def __repr__(self):
        return f"<LandCoverDataset subset={self.subset} n={len(self)} patchsize={self.patchsize}>"