import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from dataset import GalaxyContrastiveDataset, TABULAR_FEATURES, _preprocess_tabular_features
from models import ImageAutoencoder, TabularAutoencoder, ProjectionHead

from astropy.table import Table
from astropy.io import fits

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocessing pipeline for model input
transform_pipeline = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.CenterCrop(128),
    transforms.ToTensor()  # Automatically scales pixels from [0, 255] to [0.0, 1.0]
])

def load_and_preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    return transform_pipeline(img).unsqueeze(0).to(DEVICE)


# =========================================================================
# 1. DATABASE BUILDERS (Tabular & Image Embeddings)
# =========================================================================

def build_reference_database(fits_path, image_dir, tabular_model, image_model, tab_proj, scaler, imputer):
    """Builds reference database of tabular embeddings."""
    print("\nBuilding reference database of tabular embeddings...")
    dataset = GalaxyContrastiveDataset(fits_path=fits_path, image_dir=image_dir, tabular_scaler=scaler, tabular_imputer=imputer)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    tabular_model.eval()
    tab_proj.eval()
    all_z_tab = []
    
    with torch.no_grad():
        for _, tab_features, _ in dataloader:
            tab_features = tab_features.to(DEVICE)
            _, tab_latent = tabular_model(tab_features)
            z_t = tab_proj(tab_latent)
            z_t = F.normalize(z_t, p=2, dim=-1)
            all_z_tab.append(z_t.cpu().numpy())

    z_tab_database = np.concatenate(all_z_tab, axis=0)
    return z_tab_database, dataset


def build_image_database(fits_path, image_dir, image_model, img_proj, scaler, imputer):
    """Builds reference database of image embeddings for reverse inference."""
    print("\nBuilding reference database of image embeddings...")
    dataset = GalaxyContrastiveDataset(fits_path=fits_path, image_dir=image_dir, tabular_scaler=scaler, tabular_imputer=imputer)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    image_model.eval()
    img_proj.eval()
    all_z_img = []
    
    with torch.no_grad():
        for img_tensors, _, _ in dataloader:
            img_tensors = img_tensors.to(DEVICE)
            _, img_latent, _ = image_model(img_tensors)
            z_i = img_proj(img_latent)
            z_i = F.normalize(z_i, p=2, dim=-1)
            all_z_img.append(z_i.cpu().numpy())

    z_img_database = np.concatenate(all_z_img, axis=0)
    return z_img_database, dataset


# =========================================================================
# 2. VISUALIZATION & STITCHING FUNCTIONS
# =========================================================================

def stitch_and_save_comparison(query_image_path, top_k_indices, top_k_sims, dataset, output_path="out_data/comparison_result.jpg"):
    """Stitches query image and top-K reference images side-by-side with text labels."""
    thumb_size = (128, 128)
    padding = 10
    font_height = 20
    
    query_img = Image.open(query_image_path).convert("RGB").resize(thumb_size)
    
    ref_imgs = []
    for idx in top_k_indices:
        img_filename = f"{dataset.asset_ids[idx]}.jpg"
        img_path = os.path.join(dataset.image_dir, img_filename)
        if os.path.exists(img_path):
            ref_imgs.append(Image.open(img_path).convert("RGB").resize(thumb_size))
        else:
            ref_imgs.append(Image.new("RGB", thumb_size, (50, 50, 50)))

    num_images = 1 + len(top_k_indices)
    total_width = (num_images * thumb_size[0]) + ((num_images + 1) * padding)
    total_height = thumb_size[1] + padding * 3 + font_height
    
    canvas = Image.new("RGB", (total_width, total_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except IOError:
        font = ImageFont.load_default()

    x_offset = padding
    y_offset = padding
    canvas.paste(query_img, (x_offset, y_offset))
    draw.text((x_offset + 5, y_offset + thumb_size[1] + 4), "QUERY GALAXY", fill=(0, 0, 0), font=font)
    
    for i, (img, sim) in enumerate(zip(ref_imgs, top_k_sims)):
        x_offset += thumb_size[0] + padding
        canvas.paste(img, (x_offset, y_offset))
        label = f"Match {i+1} ({sim:.2f})"
        draw.text((x_offset + 5, y_offset + thumb_size[1] + 4), label, fill=(50, 50, 50), font=font)

    os.path.dirname(output_path) and os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path)
    print(f"Stitched comparison image successfully saved to {output_path}")


def stitch_and_save_tabular_query(top_k_indices, top_k_sims, dataset, output_path="out_data/reverse_comparison_result.jpg"):
    """Stitches top-K retrieved reference images corresponding to a tabular property query."""
    thumb_size = (128, 128)
    padding = 10
    font_height = 20
    
    ref_imgs = []
    for idx in top_k_indices:
        img_filename = f"{dataset.asset_ids[idx]}.jpg"
        img_path = os.path.join(dataset.image_dir, img_filename)
        if os.path.exists(img_path):
            ref_imgs.append(Image.open(img_path).convert("RGB").resize(thumb_size))
        else:
            ref_imgs.append(Image.new("RGB", thumb_size, (50, 50, 50)))

    num_images = len(top_k_indices)
    total_width = (num_images * thumb_size[0]) + ((num_images + 1) * padding)
    total_height = thumb_size[1] + padding * 3 + font_height
    
    canvas = Image.new("RGB", (total_width, total_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except IOError:
        font = ImageFont.load_default()

    x_offset = padding
    y_offset = padding
    for i, (img, sim) in enumerate(zip(ref_imgs, top_k_sims)):
        canvas.paste(img, (x_offset, y_offset))
        label = f"Match {i+1} ({sim:.2f})"
        draw.text((x_offset + 5, y_offset + thumb_size[1] + 4), label, fill=(50, 50, 50), font=font)
        x_offset += thumb_size[0] + padding

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path)
    print(f"Reverse inference comparison image successfully saved to {output_path}")


# =========================================================================
# 3. INFERENCE ENGINES (Forward & Reverse)
# =========================================================================

def batch_predict_and_visualize(
    test_image_dir, 
    z_tab_database, 
    dataset, 
    image_model, 
    img_proj, 
    output_csv="out_data/batch_predictions_report.csv", 
    top_k=5
):
    """Forward Inference: Image folder -> Tabular property predictions CSV + visual strips."""
    image_model.eval()
    img_proj.eval()

    valid_extensions = (".jpg", ".jpeg", ".png")
    image_files = [f for f in os.listdir(test_image_dir) if f.lower().endswith(valid_extensions)]
    
    if not image_files:
        print(f"No valid images found in {test_image_dir}")
        return

    all_results = []
    comparison_out_dir = "out_data/comparisons"
    os.makedirs(comparison_out_dir, exist_ok=True)

    print(f"\nProcessing {len(image_files)} images from {test_image_dir}...")
    reference_df = dataset.df[TABULAR_FEATURES]

    for img_name in image_files:
        img_path = os.path.join(test_image_dir, img_name)
        
        try:
            input_tensor = load_and_preprocess_image(img_path)
            with torch.no_grad():
                _, img_latent, _ = image_model(input_tensor)
                z_img = img_proj(img_latent)
                z_img = F.normalize(z_img, p=2, dim=-1).cpu().numpy()

            similarities = np.dot(z_img, z_tab_database.T)[0]
            top_k_indices = np.argsort(similarities)[::-1][:top_k]
            top_k_sims = similarities[top_k_indices]

            weights = np.exp(top_k_sims * 10.0)
            if np.sum(weights) > 0:
                weights /= np.sum(weights)
            else:
                weights = np.ones_like(weights) / len(weights)

            predicted_properties = {"image_filename": img_name}
            for col in TABULAR_FEATURES:
                col_vals = reference_df.iloc[top_k_indices][col].values
                valid_mask = ~np.isnan(col_vals)
                
                if not np.any(valid_mask):
                    predicted_properties[col] = np.nan
                    continue
                    
                v_vals = col_vals[valid_mask]
                v_weights = weights[valid_mask]
                
                if np.sum(v_weights) > 0:
                    v_weights /= np.sum(v_weights)
                    predicted_properties[col] = np.sum(v_vals * v_weights)
                else:
                    predicted_properties[col] = np.mean(v_vals)

            all_results.append(predicted_properties)

            comp_output_path = os.path.join(comparison_out_dir, f"comp_{img_name}")
            stitch_and_save_comparison(img_path, top_k_indices, top_k_sims, dataset, output_path=comp_output_path)
            print(f"Successfully processed: {img_name}")

        except Exception as e:
            print(f"Error processing {img_name}: {e}")

    results_df = pd.DataFrame(all_results)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    results_df.to_csv(output_csv, index=False)
    print(f"\nBatch processing complete! Saved report to {output_csv}")


def predict_images_from_tabular_batch(
    query_df, 
    z_img_database, 
    dataset, 
    tabular_model, 
    tab_proj, 
    top_k=5
):
    """
    Reverse Inference: Accepts a pandas DataFrame (or dictionary) of tabular properties,
    applies the exact training preprocessing pipeline (_preprocess_tabular_features) row-by-row,
    and retrieves the top-K closest galaxy images for each query.
    """
    tabular_model.eval()
    tab_proj.eval()

    # Ensure all required TABULAR_FEATURES columns exist (fill missing ones with NaN)
    for col in TABULAR_FEATURES:
        if col not in query_df.columns:
            query_df[col] = np.nan

    # Reorder columns to strictly match TABULAR_FEATURES order
    query_df = query_df[TABULAR_FEATURES]

    # 2. Apply the exact training preprocessing function (masking, log10, imputation, scaling)
    scaled_tensor_vals, _, _ = _preprocess_tabular_features(
        query_df, 
        scaler=dataset.scaler, 
        imputer=dataset.imputer
    )
    
    tensor_tab = torch.tensor(scaled_tensor_vals, dtype=torch.float32).to(DEVICE)

    # 3. Pass through Tabular Encoder & Projection Head
    with torch.no_grad():
        _, tab_latent = tabular_model(tensor_tab)
        z_tab = tab_proj(tab_latent)
        z_tab = F.normalize(z_tab, p=2, dim=-1).cpu().numpy() # [Num_Queries, 64]

    # 4. Compute Cosine Similarities against the pre-computed IMAGE database
    # z_tab is [M, D], z_img_database is [N, D]
    similarities_matrix = np.dot(z_tab, z_img_database.T) # [M, N]

    all_query_results = []

    for i in range(len(query_df)):
        sims = similarities_matrix[i]
        top_k_indices = np.argsort(sims)[::-1][:top_k]
        top_k_sims = sims[top_k_indices]

        print(f"\n" + "="*60)
        print(f"REVERSE INFERENCE FOR QUERY ROW {i+1}")
        print("="*60)
        for rank, (idx, sim) in enumerate(zip(top_k_indices, top_k_sims)):
            print(f"Match {rank+1}: Database Index {idx:<5} | Cosine Similarity: {sim:.4f}")
        print("="*60)

        # Save individual reverse comparison strip for each query row
        output_path = f"out_data/reverse_comparisons/reverse_comparison_row_{i+1}.jpg"
        stitch_and_save_tabular_query(top_k_indices, top_k_sims, dataset, output_path=output_path)
        
        all_query_results.append({
            "query_row": i,
            "top_k_indices": top_k_indices.tolist(),
            "top_k_similarities": top_k_sims.tolist()
        })

    return all_query_results


# =========================================================================
# 4. EXECUTION SCRIPT
# =========================================================================

if __name__ == "__main__":
    MODEL_DIR = "out_data/models"
    FITS_PATH = "out_data/out_crossmatched.fits"
    IMAGE_DIR = "data/images/images"
    TEST_IMAGE_DIR = "data/test_images/"

    # Load models
    image_model = ImageAutoencoder(latent_dim=64, num_gz2_classes=10).to(DEVICE)
    tabular_model = TabularAutoencoder(input_dim=16, latent_dim=64).to(DEVICE)
    img_proj = ProjectionHead(input_dim=64, projection_dim=64).to(DEVICE)
    tab_proj = ProjectionHead(input_dim=64, projection_dim=64).to(DEVICE)

    image_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "aligned_image_model.pth"), map_location=DEVICE))
    tabular_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "aligned_tabular_model.pth"), map_location=DEVICE))
    img_proj.load_state_dict(torch.load(os.path.join(MODEL_DIR, "image_projection_head.pth"), map_location=DEVICE))
    tab_proj.load_state_dict(torch.load(os.path.join(MODEL_DIR, "tabular_projection_head.pth"), map_location=DEVICE))

    temp_dataset = GalaxyContrastiveDataset(fits_path=FITS_PATH, image_dir=IMAGE_DIR)

    # ---------------------------------------------------------------------
    # OPTION A: Forward Inference (Image Folder -> Tabular Predictions CSV)
    # ---------------------------------------------------------------------
    if os.path.exists(TEST_IMAGE_DIR):
        print("\n--- Running Forward Inference (Image -> Tabular) ---")
        z_tab_db, dataset_instance = build_reference_database(
            FITS_PATH, IMAGE_DIR, tabular_model, image_model, tab_proj, 
            temp_dataset.tabular_scaler, temp_dataset.tabular_imputer
        )
        batch_predict_and_visualize(
            TEST_IMAGE_DIR, 
            z_tab_db, 
            dataset_instance, 
            image_model, 
            img_proj, 
            output_csv="out_data/batch_predictions_report.csv",
            top_k=5
        )

    # ---------------------------------------------------------------------
    # OPTION B: Reverse Inference (Tabular Query -> Matching Images)
    # ---------------------------------------------------------------------
    print("\n--- Running Reverse Inference (Tabular -> Image) ---")
    z_img_db, dataset_instance_img = build_image_database(
        FITS_PATH, IMAGE_DIR, image_model, img_proj, 
        temp_dataset.tabular_scaler, temp_dataset.tabular_imputer
    )
    

    
    with fits.open("out_data/out_kcor.fits") as hdu:
        df = Table(hdu[1].data).to_pandas()

    query_galaxy_properties = df[df['abs_W23']<1.75][:5]

    predict_images_from_tabular_batch(
        query_galaxy_properties,
        z_img_db,
        dataset_instance_img,
        tabular_model,
        tab_proj,
        top_k=5
    )