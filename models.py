import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------------------------------------------------------
# 1. Tabular Autoencoder (MLP)
# -------------------------------------------------------------------------
class TabularAutoencoder(nn.Module):
    """
    MLP Autoencoder for tabular galaxy features (mass, colors, fluxes, X-ray).
    """
    def __init__(self, input_dim=16, latent_dim=64, hidden_dims=[128, 64]):
        super().__init__()
        
        # --- Encoder ---
        encoder_layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(curr_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.1)
            ])
            curr_dim = h_dim
        encoder_layers.append(nn.Linear(curr_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # --- Decoder ---
        decoder_layers = []
        curr_dim = latent_dim
        rev_hidden_dims = hidden_dims[::-1]
        for h_dim in rev_hidden_dims:
            decoder_layers.extend([
                nn.Linear(curr_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.1)
            ])
            curr_dim = h_dim
        decoder_layers.append(nn.Linear(curr_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction, latent


# -------------------------------------------------------------------------
# 2. Image Autoencoder (CNN) + Auxiliary Morphology Head
# -------------------------------------------------------------------------
class ImageAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for 128x128 RGB galaxy images.
    Includes an auxiliary classification head for GZ2 vote fractions.
    """
    def __init__(self, latent_dim=64, num_gz2_classes=10):
        super().__init__()
        
        # --- Encoder ---
        # Input: [Batch, 3, 128, 128]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # -> [B, 32, 64, 64]
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # -> [B, 64, 32, 32]
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # -> [B, 128, 16, 16]
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),# -> [B, 256, 8, 8]
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Flatten(),                                          # -> [B, 256 * 8 * 8 = 16384]
            nn.Linear(256 * 8 * 8, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, latent_dim)                             # -> [B, latent_dim]
        )
        
        # --- Decoder ---
        # Maps latent vector back to 128x128 image
        self.decoder_input = nn.Linear(latent_dim, 256 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # -> [B, 128, 16, 16]
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # -> [B, 64, 32, 32]
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # -> [B, 32, 64, 64]
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # -> [B, 3, 128, 128]
            nn.Sigmoid() # Outputs pixel values normalized between 0 and 1
        )
        
        # --- Auxiliary GZ2 Morphology Head ---
        # Predicts the 10 debiased vote fractions from the latent space
        self.aux_head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_gz2_classes),
            nn.Sigmoid() # Vote fractions range between 0 and 1
        )

    def forward(self, x):
        latent = self.encoder(x)
        
        # Reconstruct image
        dec_in = self.decoder_input(latent).view(-1, 256, 8, 8)
        reconstruction = self.decoder(dec_in)
        
        # Predict auxiliary GZ2 targets
        gz2_preds = self.aux_head(latent)
        
        return reconstruction, latent, gz2_preds


# -------------------------------------------------------------------------
# 3. Contrastive Projection Heads (CLIP-style InfoNCE)
# -------------------------------------------------------------------------
class ProjectionHead(nn.Module):
    """
    Projects latent representations into a shared normalized space for contrastive loss.
    """
    def __init__(self, input_dim=64, hidden_dim=128, projection_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim)
        )

    def forward(self, x):
        projected = self.net(x)
        # L2 normalize embeddings onto the unit hypersphere for cosine similarity matching
        return F.normalize(projected, p=2, dim=1)