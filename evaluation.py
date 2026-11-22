import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

from dataset import GalaxyContrastiveDataset
from models import TabularAutoencoder, ImageAutoencoder, ProjectionHead

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def compute_retrieval_metrics(z_img, z_tab):
    """
    Computes cross-modal retrieval metrics (Recall@K, Median Rank).
    z_img, z_tab: [N, D] L2-normalized numpy arrays
    """
    sim_matrix = cosine_similarity(z_img, z_tab) # [N, N]
    n = sim_matrix.shape[0]
    
    ranks = []
    for i in range(n):
        # Sort descending by similarity for image i against all tabular entries
        row = sim_matrix[i]
        sorted_indices = np.argsort(row)[::-1]
        rank = np.where(sorted_indices == i)[0][0] + 1
        ranks.append(rank)
        
    ranks = np.array(ranks)
    metrics = {
        "Recall@1": np.mean(ranks <= 1),
        "Recall@5": np.mean(ranks <= 5),
        "Recall@10": np.mean(ranks <= 10),
        "Median Rank": np.median(ranks),
        "Mean Rank": np.mean(ranks)
    }
    return metrics


def run_evaluation(
    crossmatch_fits="out_data/out_crossmatched.fits",
    image_dir="data/images/images",
    output_dir="out_data",
):
    print("\n" + "="*50)
    print("EVALUATION & LATENT SPACE ANALYSIS")
    print("="*50)

    # 1. Load Dataset
    dataset = GalaxyContrastiveDataset(
        fits_path=crossmatch_fits,
        image_dir=image_dir,
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, drop_last=False)
    print(f"Loaded {len(dataset)} matched pairs for evaluation.")

    # 2. Load Trained Models & Projection Heads
    tabular_model = TabularAutoencoder(input_dim=16, latent_dim=64).to(DEVICE)
    image_model = ImageAutoencoder(latent_dim=64, num_gz2_classes=10).to(DEVICE)
    img_proj = ProjectionHead(input_dim=64, projection_dim=64).to(DEVICE)
    tab_proj = ProjectionHead(input_dim=64, projection_dim=64).to(DEVICE)

    tabular_model.load_state_dict(torch.load(os.path.join(output_dir, "models", "aligned_tabular_model.pth"), map_location=DEVICE))
    image_model.load_state_dict(torch.load(os.path.join(output_dir, "models", "aligned_image_model.pth"), map_location=DEVICE))
    img_proj.load_state_dict(torch.load(os.path.join(output_dir, "models", "image_projection_head.pth"), map_location=DEVICE))
    tab_proj.load_state_dict(torch.load(os.path.join(output_dir, "models", "tabular_projection_head.pth"), map_location=DEVICE))

    tabular_model.eval()
    image_model.eval()
    img_proj.eval()
    tab_proj.eval()

    # 3. Extract Embeddings
    all_z_img, all_z_tab = [], []
    all_mass = []

    with torch.no_grad():
        for imgs, tab_features, _ in dataloader:
            imgs = imgs.to(DEVICE)
            tab_features = tab_features.to(DEVICE)

            _, tab_latent = tabular_model(tab_features)
            _, img_latent, _ = image_model(imgs)

            z_i = img_proj(img_latent)
            z_t = tab_proj(tab_latent)

            all_z_img.append(z_i.cpu().numpy())
            all_z_tab.append(z_t.cpu().numpy())
            
            # Track stellar mass (first feature in TABULAR_FEATURES) for color-coding plots
            all_mass.append(tab_features[:, 0].cpu().numpy())

    z_img_arr = np.concatenate(all_z_img, axis=0)
    z_tab_arr = np.concatenate(all_z_tab, axis=0)
    mass_arr = np.concatenate(all_mass, axis=0)

    # 4. Compute Quantitative Performance Metrics
    metrics = compute_retrieval_metrics(z_img_arr, z_tab_arr)
    print("\n--- Cross-Modal Retrieval Performance ---")
    for k, v in metrics.items():
        if "Recall" in k:
            print(f"{k}: {v * 100:.2f}%")
        else:
            print(f"{k}: {v:.2f}")

    # 5. t-SNE Visualization of the Aligned Latent Space
    print("\nGenerating t-SNE visualization...")
    combined_embeddings = np.concatenate([z_img_arr, z_tab_arr], axis=0)
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    embeddings_2d = tsne.fit_transform(combined_embeddings)

    n = len(z_img_arr)
    img_2d = embeddings_2d[:n]
    tab_2d = embeddings_2d[n:]

    plt.figure(figsize=(10, 8))
    plt.scatter(img_2d[:, 0], img_2d[:, 1], c=mass_arr, cmap='viridis', alpha=0.6, marker='o', label='Image Embeddings')
    plt.scatter(tab_2d[:, 0], tab_2d[:, 1], c=mass_arr, cmap='plasma', alpha=0.6, marker='x', label='Tabular Embeddings')
    
    plt.colorbar(label='Scaled Stellar Mass (mstar)')
    plt.title("t-SNE Projection of Aligned Image & Tabular Latent Spaces")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, "tsne_latent_space.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"t-SNE visualization successfully saved to {plot_path}")