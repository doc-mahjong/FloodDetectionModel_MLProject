!pip uninstall -y numpy pandas
!pip install numpy==1.26.1
!pip install pandas==2.2.0

!pip install kaggle
!pip install timm
# General libraries
import os
import glob
import json
import random
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# PyTorch and related libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# Torchvision and timm for pre-trained models and transforms
import torchvision.transforms as transforms
from torchvision import models
import timm

# Rasterio for reading TIFF images
!pip install rasterio --quiet
import rasterio

# PIL for image processing
from PIL import Image

# Mixed precision training (if desired)
from torch.amp import autocast, GradScaler

# Set device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set random seeds for reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

os.environ['KAGGLE_USERNAME'] = "docmahjong"
os.environ['KAGGLE_KEY'] = "1230a4b361e1486880615834bbbb73b6"

print("Environment set up. Device:", device)

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

dataset = "rhythmroy/sen12flood-flood-detection-dataset"
dest = os.getcwd()  # download to current working directory

api.dataset_download_files(dataset, path=dest, unzip=True)

print(f"Dataset downloaded and extracted to {dest}")

data_dir = "SEN12FLOOD"

# List all TIFF files recursively
tif_files = glob.glob(os.path.join(data_dir, "**/*.tif"), recursive=True)
print(f"Total TIFF files found: {len(tif_files)}")

# Print a sample of file paths to see the diversity (they may include Sentinel-1 and Sentinel-2 files)
print("Sample file paths:")
for f in tif_files[:5]:
    print(f)
    
# Optionally, plot a histogram of folder names to see the sensor or region distribution
folder_names = [os.path.basename(os.path.dirname(file)) for file in tif_files]
folder_counts = Counter(folder_names)

# Convert folder_counts (a Counter) into a DataFrame
df_folder_counts = pd.DataFrame(list(folder_counts.items()), columns=["Folder", "Count"])

# Sort by folder name or count if desired (here we just show the first 10 sorted by folder name)
df_folder_counts = df_folder_counts.sort_values("Folder").head(10)

plt.figure(figsize=(10, 4))
sns.barplot(data=df_folder_counts, x="Folder", y="Count")
plt.title("Sample Folder Distribution")
plt.xlabel("Folder Name")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()

# Load JSON files for metadata (adjust paths if needed)
s1_json_path = os.path.join(data_dir, "S1list.json")
s2_json_path = os.path.join(data_dir, "S2list.json")

with open(s1_json_path, "r") as f:
    s1_data = json.load(f)
with open(s2_json_path, "r") as f:
    s2_data = json.load(f)

# Build label mapping from folder names to flood labels
flood_labels = {}
# Example logic for Sentinel-1 data (adjust based on actual JSON structure)
for folder, details in s1_data.items():
    flood_status = any(
        entry.get("FLOODING", False)
        for key, entry in details.items() 
        if isinstance(entry, dict) and "FLOODING" in entry
    )
    flood_labels[folder] = int(flood_status)

# Update mapping using Sentinel-2 data if applicable
for folder, details in s2_data.items():
    flood_status = any(
        entry.get("FLOODING", False)
        for key, entry in details.items() 
        if isinstance(entry, dict) and "FLOODING" in entry
    )
    flood_labels[folder] = int(flood_status)

# Verify mapping
print("Flood Label Mapping (Sample):")
for folder, label in list(flood_labels.items())[:10]:
    print(f"Folder: {folder}, Flooding: {label}")

# Check overall label distribution in the dataset using folder names from TIFF files
dataset_folder_names = [os.path.basename(os.path.dirname(file)) for file in tif_files]
mapped_labels = [flood_labels.get(folder, 0) for folder in dataset_folder_names]
print("Label Distribution in Dataset:", Counter(mapped_labels))

# Classify each TIFF by sensor type based on its path or filename
sensor_types = []
for path in tif_files:
    fname = os.path.basename(path)
    if "/S1" in path or fname.startswith("S1"):
        sensor_types.append("Sentinel-1")
    elif "/S2" in path or fname.startswith("S2"):
        sensor_types.append("Sentinel-2")
    else:
        sensor_types.append("Other")

# Build a DataFrame and count
df_sensors = pd.DataFrame({"path": tif_files, "sensor": sensor_types})
counts = df_sensors["sensor"].value_counts()

print("Sensor distribution:")
print(counts)

# Bar plot for visual inspection
plt.figure(figsize=(6,4))
sns.barplot(x=counts.index, y=counts.values)
plt.title("Number of TIFFs by Sensor Type")
plt.ylabel("Count")
plt.xlabel("Sensor")
plt.xticks(rotation=30)
plt.show()

import os
import pandas as pd

# We already have `tif_files` and `sensor_types` from before, but let's rebuild succinctly:
sensor_classification = []
for path in tif_files:
    if "/S1" in path or os.path.basename(path).startswith("S1"):
        sensor_classification.append("Sentinel-1")
    elif "/S2" in path or os.path.basename(path).startswith("S2"):
        sensor_classification.append("Sentinel-2")
    else:
        sensor_classification.append("Other")

df_sensors = pd.DataFrame({
    "filepath": tif_files,
    "sensor": sensor_classification
})

# Split into lists
sentinel1_files = df_sensors[df_sensors.sensor == "Sentinel-1"]["filepath"].tolist()
sentinel2_files = df_sensors[df_sensors.sensor == "Sentinel-2"]["filepath"].tolist()
other_files     = df_sensors[df_sensors.sensor == "Other"]["filepath"].tolist()

print(f"Sentinel‑1 count: {len(sentinel1_files)}")
print(f"Sentinel‑2 count: {len(sentinel2_files)}")
print(f"Other count:      {len(other_files)}")

def load_s2_true_color_stretched(prefix: str, band_map=None, pmin=2, pmax=98):
    """
    Given a prefix (folder) for Sentinel-2 single-band TIFFs, read bands 04,03,02,
    then apply a per-channel percentile stretch (default 2–98%) and return an
    8-bit RGB image.

    Parameters
    ----------
    prefix   : str
      The folder name (e.g. '0111') or any key into your s2_folder_groups dict.
    band_map : dict, optional
      Maps 'R','G','B' to band strings (default {'R':'04','G':'03','B':'02'}).
    pmin, pmax : float
      Percentiles for lower/upper clip.

    Returns
    -------
    np.ndarray
      uint8 RGB image of shape (H, W, 3).
    """
    if band_map is None:
        band_map = {'R':'04','G':'03','B':'02'}

    grp = s2_folder_groups[prefix]
    chans = {}
    for col, b in band_map.items():
        with rasterio.open(grp[b]) as src:
            chans[col] = src.read(1).astype(float)

    # Build the 3‐channel array
    arr = np.stack([chans['R'], chans['G'], chans['B']], axis=-1)

    # Per‐channel percentile stretch
    out = np.zeros_like(arr)
    for i, col in enumerate(['R','G','B']):
        band = arr[..., i]
        lo, hi = np.percentile(band, (pmin, pmax))
        band = np.clip(band, lo, hi)
        out[..., i] = ( (band - lo) / (hi - lo) * 255 )

    return out.astype(np.uint8)

# ---- Sentinel‑1 sampling ----
# We already have `sentinel1_files` and `flood_labels`
s1_flooded = [fp for fp in sentinel1_files    if flood_labels.get(os.path.basename(os.path.dirname(fp)),0)==1]
s1_non    = [fp for fp in sentinel1_files    if flood_labels.get(os.path.basename(os.path.dirname(fp)),0)==0]

n = 5
s1_flooded_samples = random.sample(s1_flooded, min(len(s1_flooded), n))
s1_non_samples     = random.sample(s1_non,    min(len(s1_non),    n))

print(f"Sentinel‑1: sampled {len(s1_flooded_samples)} flooded, {len(s1_non_samples)} non‑flooded images")

# ---- Sentinel‑2 sampling via B04 files ----
# Build list of all B04 band files
s2_b04 = [fp for fp in sentinel2_files if fp.endswith("_B04.tif")]

# Split by flood label (region folder)
s2_b04_flooded = [fp for fp in s2_b04 if flood_labels.get(os.path.basename(os.path.dirname(fp)),0)==1]
s2_b04_non     = [fp for fp in s2_b04 if flood_labels.get(os.path.basename(os.path.dirname(fp)),0)==0]

# Sample up to n from each
s2_b04_flooded_samples = random.sample(s2_b04_flooded, min(len(s2_b04_flooded), n))
s2_b04_non_samples     = random.sample(s2_b04_non,     min(len(s2_b04_non),     n))

print(f"Sentinel‑2: sampled {len(s2_b04_flooded_samples)} flooded, {len(s2_b04_non_samples)} non‑flooded B04 files")

def load_s1_gray(fp):
    """Load Sentinel‑1 band1, stretch to 0–255 uint8."""
    with rasterio.open(fp) as src:
        arr = src.read(1).astype(float)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if hi>lo: arr=(arr-lo)/(hi-lo)
    else:     arr=np.zeros_like(arr)
    return (arr*255).astype(np.uint8)

def load_s2_true_color(b04_fp):
    """
    Given a B04 filepath, infer the B03 and B02 paths by filename,
    load all three, then per‑band min‑max stretch.
    """
    base = b04_fp[:-8]  # strip "_B04.tif"
    fR = b04_fp
    fG = base + "_B03.tif"
    fB = base + "_B02.tif"
    with rasterio.open(fR) as r, rasterio.open(fG) as g, rasterio.open(fB) as b:
        R = r.read(1).astype(float)
        G = g.read(1).astype(float)
        B = b.read(1).astype(float)
    out = np.stack([R,G,B], axis=-1)
    for i in range(3):
        ch = out[...,i]
        lo, hi = np.nanpercentile(ch, (2,98))
        ch = np.clip(ch, lo, hi)
        out[...,i] = (ch - lo)/(hi-lo) if hi>lo else np.zeros_like(ch)
    return (out*255).astype(np.uint8)

# Build figure
fig, axes = plt.subplots(4, 5, figsize=(18,16))

# Row 0: S1 flooded
for i, fp in enumerate(s1_flooded_samples):
    axes[0,i].imshow(load_s1_gray(fp), cmap="gray")
    axes[0,i].set_title("S1 Flooded")
    axes[0,i].axis("off")

# Row 1: S1 non‑flooded
for i, fp in enumerate(s1_non_samples):
    axes[1,i].imshow(load_s1_gray(fp), cmap="gray")
    axes[1,i].set_title("S1 Non‑Flooded")
    axes[1,i].axis("off")

# Row 2: S2 flooded
for i, fp in enumerate(s2_b04_flooded_samples):
    axes[2,i].imshow(load_s2_true_color(fp))
    axes[2,i].set_title("S2 Flooded")
    axes[2,i].axis("off")

# Row 3: S2 non‑flooded
for i, fp in enumerate(s2_b04_non_samples):
    axes[3,i].imshow(load_s2_true_color(fp))
    axes[3,i].set_title("S2 Non‑Flooded")
    axes[3,i].axis("off")

plt.suptitle("5 Samples Each: Sentinel‑1 Flooded/Non & Sentinel‑2 Flooded/Non", fontsize=20, y=1.02)
plt.tight_layout()
plt.show()

def load_raw_greyscale_image(image_filepath):
    """
    Reads a TIFF file and returns a grayscale image that is suitable for human interpretation.
    
    The function:
      - Opens the TIFF file using rasterio.
      - Reads only the first band of the image.
      - Applies a simple min-max stretch to scale pixel values to the range [0, 255].
    
    Parameters:
      image_filepath (str): The full file path to the TIFF image.
      
    Returns:
      np.ndarray: A 2D NumPy array (height x width) of type uint8 representing the grayscale image.
    """
    # Open the image file
    with rasterio.open(image_filepath) as src:
        # Read the first band (assumed to contain grayscale data)
        image_data = src.read(1).astype(float)
    
    # Compute minimum and maximum pixel values
    pixel_min = np.nanmin(image_data)
    pixel_max = np.nanmax(image_data)
    
    # Apply min-max stretching if possible
    if pixel_max > pixel_min:
        stretched_image = (image_data - pixel_min) / (pixel_max - pixel_min)
    else:
        stretched_image = np.zeros_like(image_data)
    
    # Scale to 0-255 and convert to uint8
    grayscale_image = (stretched_image * 255).clip(0, 255).astype(np.uint8)
    
    return grayscale_image

# Assume that 'tif_files' and 'flood_labels' are already defined in previous cells.
# Filter the TIFF files into flooded and non-flooded lists using the flood_labels mapping.
flooded_files = [f for f in tif_files if flood_labels.get(os.path.basename(os.path.dirname(f)), 0) == 1]
non_flooded_files = [f for f in tif_files if flood_labels.get(os.path.basename(os.path.dirname(f)), 0) == 0]

print("Number of flooded images:", len(flooded_files))
print("Number of non-flooded images:", len(non_flooded_files))

# Display 5 sample flooded grayscale images
plt.figure(figsize=(15, 6))
for idx, image_path in enumerate(flooded_files[:5]):
    grayscale_img = load_raw_greyscale_image(image_path)
    plt.subplot(1, 5, idx+1)
    plt.imshow(grayscale_img, cmap="gray")
    plt.title("Flooded")
    plt.axis("off")
plt.suptitle("5 Sample Raw Flooded Images (Grayscale)")
plt.tight_layout()
plt.show()

# Display 5 sample non-flooded grayscale images
plt.figure(figsize=(15, 6))
for idx, image_path in enumerate(non_flooded_files[:5]):
    grayscale_img = load_raw_greyscale_image(image_path)
    plt.subplot(1, 5, idx+1)
    plt.imshow(grayscale_img, cmap="gray")
    plt.title("Non-Flooded")
    plt.axis("off")
plt.suptitle("5 Sample Raw Non-Flooded Images (Grayscale)")
plt.tight_layout()
plt.show()

import cv2
from PIL import Image
import torch

def is_sentinel1(path: str) -> bool:
    fname = os.path.basename(path)
    return "/S1" in path or fname.startswith("S1")

def is_sentinel2(path: str) -> bool:
    fname = os.path.basename(path)
    return "/S2" in path or fname.startswith("S2")

def speckle_reduce(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Median filter to reduce speckle noise (SAR)."""
    return cv2.medianBlur(img.astype(np.uint8), ksize)

def percentile_stretch(band: np.ndarray, pmin: float = 2, pmax: float = 98) -> np.ndarray:
    """Scale band to 0–255 by clipping to [pmin,pmax] percentile then stretching."""
    lo, hi = np.nanpercentile(band, (pmin, pmax))
    band = np.clip(band, lo, hi)
    band = (band - lo) / (hi - lo) if hi > lo else np.zeros_like(band)
    return (band * 255).astype(np.uint8)

def apply_clahe(band: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8,8)) -> np.ndarray:
    """Apply CLAHE to a single channel."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(band)

# Define transformations (e.g., resizing, converting to tensor, normalizing)
transform = transforms.Compose([
    transforms.Resize((224, 224)),   # Adjust size as needed
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])  # Adjust channels if needed
])

def preprocess_image(image_path: str) -> torch.Tensor:
    """
    Sensor‑aware read → enhancement → PIL → existing transform pipeline.
    You can drop this in place of your old preprocess_image and leave the rest of your notebook unchanged.
    """
    # 1) Read raw into bands
    with rasterio.open(image_path) as src:
        cnt = src.count
        if is_sentinel1(image_path):
            arr = src.read(1).astype(float)
            lo, hi = np.nanmin(arr), np.nanmax(arr)
            if hi > lo:
                # safe normalization
                norm = ((arr - lo) / (hi - lo) * 255).astype(np.uint8)
            else:
                # constant image → all zeros
                norm = np.zeros_like(arr, dtype=np.uint8)
            clean = speckle_reduce(norm)
            rgb = np.stack([clean]*3, axis=-1)

        elif is_sentinel2(image_path) and cnt >= 3:
            # assume bands B04=B, B03=G, B02=R ordering in filenames
            # adjust indices if necessary
            r = src.read(4).astype(float) if cnt>=4 else src.read(1).astype(float)
            g = src.read(3).astype(float) if cnt>=3 else src.read(1).astype(float)
            b = src.read(2).astype(float) if cnt>=3 else src.read(1).astype(float)
            # percentile stretch
            r, g, b = percentile_stretch(r), percentile_stretch(g), percentile_stretch(b)
            # CLAHE per channel
            r, g, b = apply_clahe(r), apply_clahe(g), apply_clahe(b)
            rgb = np.stack([r, g, b], axis=-1)
        else:
            # fallback single‐band → 3‐channel gray
            arr = src.read(1).astype(float)
            arr = (arr - arr.min()) / (arr.max() - arr.min()) if arr.max() > arr.min() else np.zeros_like(arr)
            arr = (arr * 255).astype(np.uint8)
            rgb = np.stack([arr]*3, axis=-1)

    # 2) Convert to PIL and hand off to your existing transform
    pil = Image.fromarray(rgb)
    return transform(pil)

def preprocess_image(image_path: str) -> torch.Tensor:
    """
    Sensor‑aware read → enhancement → PIL → existing transform pipeline.
    Falls back to a blank image if anything goes wrong reading the TIFF.
    """
    try:
        with rasterio.open(image_path) as src:
            cnt = src.count

            if is_sentinel1(image_path):
                # ---- Sentinel‑1: band1 → speckle filter → replicate to 3‐ch ----
                arr = src.read(1).astype(float)
                # normalize to 0–255 then median‐filter speckle
                norm = ((arr - arr.min()) / (arr.max() - arr.min()) * 255).astype(np.uint8)
                clean = speckle_reduce(norm)
                rgb = np.stack([clean]*3, axis=-1)

            elif is_sentinel2(image_path) and cnt >= 3:
                # ---- Sentinel‑2: true‐color bands → percentile stretch → CLAHE ----
                # assume at least 4 bands so we can read 4,3,2
                r = src.read(4).astype(float)
                g = src.read(3).astype(float)
                b = src.read(2).astype(float)
                r = apply_clahe(percentile_stretch(r))
                g = apply_clahe(percentile_stretch(g))
                b = apply_clahe(percentile_stretch(b))
                rgb = np.stack([r, g, b], axis=-1)

            else:
                # ---- fallback: single‐band → normalize → replicate ----
                arr = src.read(1).astype(float)
                lo, hi = np.nanmin(arr), np.nanmax(arr)
                if hi > lo:
                    arr = ((arr - lo)/(hi - lo) * 255).astype(np.uint8)
                else:
                    arr = np.zeros_like(arr, dtype=np.uint8)
                rgb = np.stack([arr]*3, axis=-1)

        # Convert to PIL and hand off to your existing `transform`
        pil = Image.fromarray(rgb)
        return transform(pil)

    except Exception as e:

        # return a blank 3×224×224 tensor so your training continues
        return torch.zeros((3, 224, 224))
    
class FloodDataset(Dataset):
    def __init__(self, img_dir, label_map):
        # Recursively gather all .tif images
        self.img_paths = glob.glob(os.path.join(img_dir, "**/*.tif"), recursive=True)
        self.label_map = label_map

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        folder_name = os.path.basename(os.path.dirname(img_path))
        label = self.label_map.get(folder_name, 0)  # Default to 0 if not found
        image = preprocess_image(img_path)
        return image, label

# Instantiate the dataset
dataset = FloodDataset(data_dir, flood_labels)
print(f"Dataset created with {len(dataset)} samples.")

total_size = len(dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

class ViTFloodClassifier(nn.Module):
    def __init__(self, pretrained=True, num_classes=2):
        super().__init__()
        # Load a pretrained Vision Transformer
        self.model = timm.create_model('vit_base_patch16_224', pretrained=pretrained)
        in_features = self.model.head.in_features
        # Replace classification head for binary classification
        self.model.head = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.model(x)
    
    model = ViTFloodClassifier(pretrained=True).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)

from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

num_epochs = 10
train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0
    all_labels, all_preds = [], []

    for imgs, labels in tqdm(train_loader, desc=f"Training Epoch {epoch+1}"):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        all_preds.append(outputs.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = accuracy_score(torch.cat(all_labels), torch.cat(all_preds))
    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)

    # Validation
    model.eval()
    val_loss = 0
    val_labels, val_preds = [], []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * imgs.size(0)

            val_preds.append(outputs.argmax(dim=1).cpu())
            val_labels.append(labels.cpu())

    val_epoch_loss = val_loss / len(val_loader.dataset)
    val_epoch_acc = accuracy_score(torch.cat(val_labels), torch.cat(val_preds))
    val_losses.append(val_epoch_loss)
    val_accs.append(val_epoch_acc)

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f} "
          f"Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc:.4f}")

    scheduler.step()

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accs, label='Train Accuracy')
plt.plot(val_accs, label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Curve')
plt.legend()

plt.show()

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accs, label='Train Accuracy')
plt.plot(val_accs, label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Curve')
plt.legend()

plt.show()
