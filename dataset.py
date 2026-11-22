import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from astropy.table import Table
from astropy.io import fits
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------------------------
# Feature Lists & Defaults
# -------------------------------------------------------------------------

TABULAR_FEATURES = [
    'mstar',            # Stellar Mass
    'abs_ug',           # Optical Color u-g
    'abs_gr',           # Optical Color g-r
    'abs_ri',           # Optical Color r-i
    'abs_iz',           # Optical Color i-z
    'abs_W12',          # WISE Color W1-W2
    'abs_W23',          # WISE Color W2-W3
    'absmag_g',         # Absolute mag g
    'absmag_r',         # Absolute mag r
    'absmag_z',         # Absolute mag z
    'absmag_k',         # Absolute mag K
    'absmag_w1',        # Absolute mag W1
    'absmag_nuv',       # Absolute mag NUV
    'LxS',              # Soft X-ray luminosity
    'hard_hm',          # X-ray hardness ratio H-M
    'hard_ms'           # X-ray hardness ratio M-S
]

GZ2_TARGET_COLS = [
    't01_smooth_or_features_a01_smooth_debiased',
    't01_smooth_or_features_a02_features_or_disk_debiased',
    't02_edgeon_a04_yes_debiased',
    't03_bar_a06_bar_debiased',
    't04_spiral_a08_spiral_debiased',
    't05_bulge_prominence_a10_no_bulge_debiased',
    't05_bulge_prominence_a11_just_noticeable_debiased',
    't05_bulge_prominence_a12_obvious_debiased',
    't05_bulge_prominence_a13_dominant_debiased',
    't06_odd_a14_yes_debiased'
]

def get_autoencoder_image_transforms(image_size=128, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180),
            transforms.ToTensor()  # Automatically scales pixels from [0, 255] to [0.0, 1.0]
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()   # Stays strictly within [0.0, 1.0]
        ])


def _crop_galaxy_image(image: Image.Image, petror90: float) -> Image.Image:
    """
    Dynamically crops the image around the center based on the Petrosian 90% radius (PETROR90_R).
    This removes background clutter while scaling based on physical galaxy size.
    """
    width, height = image.size
    center_x, center_y = width / 2.0, height / 2.0

    # If PETROR90_R is valid and available, use it to define crop box size.
    # Typically, 1 arcsec ~ 0.396 pixels in standard SDSS cutouts, or we scale dynamically.
    if pd.isna(petror90) or petror90 <= 0:
        return image  # Fallback to full image if radius is missing

    # Estimate crop radius in pixels (scaling factor can be tweaked based on cutout scale)
    # PETROR90_R is in arcseconds; standard SDSS scale is ~0.396 arcsec/pixel -> pixels = radius / 0.396
    pixel_radius = (petror90 / 0.396) * 1.5  
    pixel_radius = np.clip(pixel_radius, 15, width / 2.0) # Ensure crop isn't too small or larger than image

    left = max(0, center_x - pixel_radius)
    top = max(0, center_y - pixel_radius)
    right = min(width, center_x + pixel_radius)
    bottom = min(height, center_y + pixel_radius)

    return image.crop((left, top, right, bottom))


def _preprocess_tabular_features(df, scaler=None, imputer=None):
    """
    Robustly preprocesses tabular data:
    - Masks FITS fill/sentinel values (e.g., -999, -9999) and infs into NaNs.
    - Applies safe log10 transformations to linear features spanning massive ranges (e.g., mstar, LxS).
    - Performs KNN imputation and standardization in float64.
    - Clips extreme outliers and casts safely to float32.
    """
    tabular_data = df[TABULAR_FEATURES].copy()
    
    # 1. Replace infs and common FITS error/fill sentinel values with NaN
    tabular_data = tabular_data.replace([np.inf, -np.inf], np.nan)
    tabular_data[tabular_data <= -900.0] = np.nan

    # 2. Safe log-transform for multiple linear columns spanning massive ranges
    log_transform_cols = ['mstar', 'LxS']
    for col in log_transform_cols:
        if col in tabular_data.columns:
            vals = tabular_data[col].values
            valid_vals = vals[~np.isnan(vals) & (vals > 0)]
            if len(valid_vals) > 0:
                min_pos = np.min(valid_vals)
                tabular_data[col] = np.log10(np.clip(vals, a_min=min_pos * 1e-3, a_max=None))

    raw_values = tabular_data.values.astype(np.float64)

    # 3. KNN Imputation
    if imputer is not None:
        imputed_values = imputer.transform(raw_values)
        fitted_imputer = imputer
    else:
        fitted_imputer = KNNImputer(n_neighbors=5)
        imputed_values = fitted_imputer.fit_transform(raw_values)

    # 4. Standardization
    if scaler is not None:
        scaled_values = scaler.transform(imputed_values)
        fitted_scaler = scaler
    else:
        fitted_scaler = StandardScaler()
        scaled_values = fitted_scaler.fit_transform(imputed_values)

    scaled_values = np.clip(scaled_values, -1e3, 1e3)
    return scaled_values.astype(np.float32), fitted_scaler, fitted_imputer


# -------------------------------------------------------------------------
# PyTorch Dataset Classes
# -------------------------------------------------------------------------

class UnsupervisedImageDataset(Dataset):
    def __init__(self, fits_path: str, image_dir: str, transform=None):
        with fits.open(fits_path) as hdu:
            self.df = Table(hdu[1].data).to_pandas()

        max_pretrain_samples = 10000  # Cap to speed up pretraining
        if len(self.df) > max_pretrain_samples:
            self.df = self.df.sample(n=max_pretrain_samples, random_state=42).reset_index(drop=True)


        self.image_dir = image_dir
        self.transform = transform if transform else get_autoencoder_image_transforms()
        
        self.gz2_targets = self.df[GZ2_TARGET_COLS].fillna(0.0).values.astype(np.float32)
        self.asset_ids = self.df['asset_id'].values
        
        # Check if PETROR90_R exists for dynamic cropping
        self.petror90_vals = self.df['PETROR90_R'].values if 'PETROR90_R' in self.df.columns else np.full(len(self.df), np.nan)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        asset_id = self.asset_ids[idx]
        img_path = os.path.join(self.image_dir, f"{asset_id}.jpg")

        try:
            image = Image.open(img_path).convert('RGB')
            # Apply dynamic scale-aware cropping based on Petrosian radius
            image = _crop_galaxy_image(image, self.petror90_vals[idx])
        except (FileNotFoundError, OSError):
            image = Image.new('RGB', (128, 128), (0, 0, 0))

        if self.transform:
            image_tensor = self.transform(image)

        targets = torch.tensor(self.gz2_targets[idx], dtype=torch.float32)
        return image_tensor, targets


class FullTabularDataset(Dataset):
    def __init__(self, fits_path: str, scaler=None, imputer=None):
        with fits.open(fits_path) as hdu:
            self.df = Table(hdu[1].data).to_pandas()

        self.tabular_features, self.scaler, self.imputer = _preprocess_tabular_features(
            self.df, scaler=scaler, imputer=imputer
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        features = torch.tensor(self.tabular_features[idx], dtype=torch.float32)
        return features, features  # Autoencoder target is its own input


class GalaxyContrastiveDataset(Dataset):
    def __init__(self, fits_path: str, image_dir: str, transform=None, tabular_scaler=None, tabular_imputer=None):
        with fits.open(fits_path) as hdu:
            self.df = Table(hdu[1].data).to_pandas()

        self.tabular_scaler = tabular_scaler
        self.tabular_imputer = tabular_imputer

        self.image_dir = image_dir
        self.transform = transform if transform else get_autoencoder_image_transforms()

        self.tabular_features, self.scaler, self.imputer = _preprocess_tabular_features(
            self.df, scaler=tabular_scaler, imputer=tabular_imputer
        )

        self.gz2_targets = self.df[GZ2_TARGET_COLS].fillna(0.0).values.astype(np.float32)
        self.asset_ids = self.df['asset_id'].values
        self.petror90_vals = self.df['PETROR90_R'].values if 'PETROR90_R' in self.df.columns else np.full(len(self.df), np.nan)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        asset_id = self.asset_ids[idx]
        img_path = os.path.join(self.image_dir, f"{asset_id}.jpg")

        try:
            image = Image.open(img_path).convert('RGB')
            image = _crop_galaxy_image(image, self.petror90_vals[idx])
        except (FileNotFoundError, OSError):
            image = Image.new('RGB', (128, 128), (0, 0, 0))

        if self.transform:
            image_tensor = self.transform(image)

        tabular_tensor = torch.tensor(self.tabular_features[idx], dtype=torch.float32)
        gz2_targets_tensor = torch.tensor(self.gz2_targets[idx], dtype=torch.float32)

        return image_tensor, tabular_tensor, gz2_targets_tensor