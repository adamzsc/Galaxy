import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import numpy as np

from dataset import (
    FullTabularDataset,
    UnsupervisedImageDataset,
    GalaxyContrastiveDataset
)
from models import (
    TabularAutoencoder,
    ImageAutoencoder,
    ProjectionHead
)

# Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "out_data/models"

# -------------------------------------------------------------------------
# InfoNCE / CLIP Contrastive Loss Function
# -------------------------------------------------------------------------
def info_nce_loss(image_embeds, tabular_embeds, temperature=0.07):
    """
    Computes symmetric CLIP-style InfoNCE contrastive loss between image and tabular embeddings.
    """
    logits = torch.matmul(image_embeds, tabular_embeds.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    
    loss_img = nn.functional.cross_entropy(logits, labels)
    loss_tab = nn.functional.cross_entropy(logits.T, labels)
    
    return (loss_img + loss_tab) / 2.0


# -------------------------------------------------------------------------
# Stage 1: Tabular Autoencoder Pretraining (or Loading)
# -------------------------------------------------------------------------
def get_or_train_tabular(fits_path, epochs=15, batch_size=128, lr=1e-3):
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "pretrained_tabular_ae.pth")
    
    # Always instantiate dataset to extract the fitted scaler and imputer
    dataset = FullTabularDataset(fits_path=fits_path)
    model = TabularAutoencoder(input_dim=16, latent_dim=64).to(DEVICE)

    if os.path.exists(model_path):
        print(f"\n[Stage 1] Found existing tabular weights at {model_path}. Loading model...")
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        return model, dataset.scaler, dataset.imputer

    print("\n" + "="*50)
    print("STAGE 1: Pretraining Tabular Autoencoder")
    print("="*50)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x, _ in dataloader:
            x = x.to(DEVICE)
            optimizer.zero_grad()
            reconstruction, _ = model(x)
            loss = criterion(reconstruction, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch}/{epochs}] - Tabular Pretrain MSE Loss: {avg_loss:.6f}")
        
    torch.save(model.state_dict(), model_path)
    print(f"Saved tabular weights to {model_path}")
    return model, dataset.scaler, dataset.imputer


# -------------------------------------------------------------------------
# Stage 2: Image Autoencoder Pretraining (or Loading)
# -------------------------------------------------------------------------
def get_or_train_image(fits_path, image_dir, epochs=10, batch_size=64, lr=1e-3):
    os.makedirs(MODEL_DIR, exist_ok=True)
    recon_dir = os.path.join("out_data", "reconstructions")
    os.makedirs(recon_dir, exist_ok=True)
    
    model_path = os.path.join(MODEL_DIR, "pretrained_image_ae.pth")
    model = ImageAutoencoder(latent_dim=64, num_gz2_classes=10).to(DEVICE)

    if os.path.exists(model_path):
        print(f"\n[Stage 2] Found existing image weights at {model_path}. Loading model...")
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        return model

    print("\n" + "="*50)
    print("STAGE 2: Pretraining Image Autoencoder (De-coupled Logging)")
    print("="*50)

    dataset = UnsupervisedImageDataset(fits_path=fits_path, image_dir=image_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    mse_criterion = nn.MSELoss()
    bce_criterion = nn.BCELoss()

    model.train()
    for epoch in range(1, epochs + 1):
        total_recon, total_aux, total_loss = 0.0, 0.0, 0.0
        
        # Grab a fixed batch from the first iteration to visually track progress across epochs
        sample_imgs = None
        
        for imgs, gz2_targets in dataloader:
            imgs = imgs.to(DEVICE)
            gz2_targets = gz2_targets.to(DEVICE)
            
            if sample_imgs is None:
                sample_imgs = imgs[:8].detach() # Keep first 8 for visualization

            optimizer.zero_grad()
            reconstruction, _, gz2_preds = model(imgs)
            
            loss_recon = mse_criterion(reconstruction, imgs)
            loss_aux = bce_criterion(gz2_preds, gz2_targets)
            loss = loss_recon + 0.5 * loss_aux
            
            loss.backward()
            optimizer.step()
            
            total_recon += loss_recon.item()
            total_aux += loss_aux.item()
            total_loss += loss.item()
            
        n_batches = len(dataloader)
        print(f"Epoch [{epoch}/{epochs}] "
              f"- Total Loss: {total_loss/n_batches:.4f} | "
              f"Recon Loss (MSE): {total_recon/n_batches:.4f} | "
              f"Aux Loss (BCE): {total_aux/n_batches:.4f}")
        
        # Save a visual comparison grid: Top row = Originals, Bottom row = Reconstructions
        model.eval()
        with torch.no_grad():
            sample_recon, _, _ = model(sample_imgs.to(DEVICE))
            comparison = torch.cat([sample_imgs, sample_recon.cpu()])
            vutils.save_image(
                comparison, 
                os.path.join(recon_dir, f"epoch_{epoch}_comparison.png"), 
                nrow=8, 
                normalize=False
            )
        model.train()
        
    torch.save(model.state_dict(), model_path)
    print(f"Saved image weights to {model_path}")
    return model


# -------------------------------------------------------------------------
# Stage 3: Multi-Modal Contrastive Alignment (with L2-Norm, Learnable Temp & Cosine Annealing)
# -------------------------------------------------------------------------
def train_contrastive_alignment(
    crossmatch_fits, 
    image_dir, 
    tabular_model, 
    image_model, 
    scaler, 
    imputer,
    epochs=100, 
    batch_size=32, 
    lr=1e-4
):
    os.makedirs(MODEL_DIR, exist_ok=True)
    tab_aligned_path = os.path.join(MODEL_DIR, "aligned_tabular_model.pth")
    img_aligned_path = os.path.join(MODEL_DIR, "aligned_image_model.pth")
    img_proj_path = os.path.join(MODEL_DIR, "image_projection_head.pth")
    tab_proj_path = os.path.join(MODEL_DIR, "tabular_projection_head.pth")
    logit_scale_path = os.path.join(MODEL_DIR, "logit_scale.pth")

    # Initialize projection heads
    img_proj = ProjectionHead(input_dim=64, projection_dim=64).to(DEVICE)
    tab_proj = ProjectionHead(input_dim=64, projection_dim=64).to(DEVICE)
    
    # Initialize learnable temperature logit scale (initialized to ln(1 / 0.07) ~ 2.659)
    logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), device=DEVICE))

    print("\n" + "="*50)
    print("STAGE 3: Multi-Modal Contrastive Alignment")
    print("="*50)

    dataset = GalaxyContrastiveDataset(
        fits_path=crossmatch_fits, 
        image_dir=image_dir, 
        tabular_scaler=scaler,
        tabular_imputer=imputer
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    optimizer = optim.AdamW(
        list(tabular_model.parameters()) + 
        list(image_model.parameters()) + 
        list(img_proj.parameters()) + 
        list(tab_proj.parameters()) + 
        [logit_scale], 
        lr=lr
    )

    # Cosine Annealing Learning Rate Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    tabular_model.train()
    image_model.train()
    img_proj.train()
    tab_proj.train()

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for imgs, tab_features, _ in dataloader:
            imgs = imgs.to(DEVICE)
            tab_features = tab_features.to(DEVICE)

            optimizer.zero_grad()

            _, tab_latent = tabular_model(tab_features)
            _, img_latent, _ = image_model(imgs)

            z_img = img_proj(img_latent)
            z_tab = tab_proj(tab_latent)

            # 1. L2 Normalize embeddings onto the unit hypersphere
            z_img = F.normalize(z_img, p=2, dim=-1)
            z_tab = F.normalize(z_tab, p=2, dim=-1)

            # 2. Compute scaled pairwise cosine similarities using learnable temperature
            scale = logit_scale.exp().clamp(max=100.0)
            sim_matrix = scale * torch.matmul(z_img, z_tab.t())

            # 3. Symmetric InfoNCE Loss (Image-to-Tabular and Tabular-to-Image)
            labels = torch.arange(sim_matrix.size(0), device=DEVICE)
            loss_i = F.cross_entropy(sim_matrix, labels)
            loss_t = F.cross_entropy(sim_matrix.t(), labels)
            loss = (loss_i + loss_t) / 2.0

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Step the scheduler at the end of each epoch
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch}/{epochs}] - Contrastive Loss: {avg_loss:.6f} | Temp Scale: {scale.item():.2f} | LR: {current_lr:.2e}")

    torch.save(tabular_model.state_dict(), tab_aligned_path)
    torch.save(image_model.state_dict(), img_aligned_path)
    torch.save(img_proj.state_dict(), img_proj_path)
    torch.save(tab_proj.state_dict(), tab_proj_path)
    torch.save(logit_scale.data, logit_scale_path)
    print(f"Multi-modal alignment complete! Saved all weights to {MODEL_DIR}/.")
    
    return tabular_model, image_model, img_proj, tab_proj, logit_scale


# -------------------------------------------------------------------------
# Main Execution Pipeline Entry Point
# -------------------------------------------------------------------------
def run_training_pipeline(
    input_dir: str = "data", 
    output_dir: str = "out_data", 
    epochs_tab: int = 15, 
    epochs_img: int = 10, 
    epochs_contrastive: int = 100
):
    kcor_fits = os.path.join(output_dir, "out_kcor.fits")
    gz2_fits = os.path.join(output_dir, "out_gz2_valid_images.fits")
    crossmatch_fits = os.path.join(output_dir, "out_crossmatched.fits")
    image_dir = os.path.join(input_dir, "images/images")

    # Step 1: Pretrain Tabular Autoencoder (~99k catalog, unconstrained z)
    tabular_model, scaler, imputer = get_or_train_tabular(
        fits_path=kcor_fits, 
        epochs=epochs_tab, 
    )

    # Step 2: Pretrain Image Autoencoder (~240k GZ2 images, z <= 0.1)
    image_model = get_or_train_image(
        fits_path=gz2_fits, 
        image_dir=image_dir, 
        epochs=epochs_img, 
    )

    # Step 3: Align via Contrastive Learning (~1k matched pairs, z <= 0.1)
    train_contrastive_alignment(
        crossmatch_fits=crossmatch_fits,
        image_dir=image_dir,
        tabular_model=tabular_model,
        image_model=image_model,
        scaler=scaler,
        imputer=imputer,
        epochs=epochs_contrastive,
    )