import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import numpy as np
import copy
from tqdm import tqdm
import os
import glob 
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split

INPUT_CHANNELS = 3
IMAGE_SIZE = 64
ENCODING_DIM = 6
N_EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
RAN_STATE = 42
IMAGE_DIRECTORY = 'test_images/'


torch.manual_seed(RAN_STATE)
np.random.seed(RAN_STATE)

TRAIN_AUG_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(), # Random shift/rotation
    transforms.RandomRotation(10), 
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # Colour transformation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*INPUT_CHANNELS, std=[0.5]*INPUT_CHANNELS)
])

BASE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*INPUT_CHANNELS, std=[0.5]*INPUT_CHANNELS)
])


class GalaxyAutoencoderDataset(Dataset):

    def __init__(self, image_paths, input_transform, target_transform):
        self.image_paths = image_paths
        self.input_transform = input_transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        image = Image.open(img_path).convert('RGB')
        
        input_image = self.input_transform(image)
        target_image = self.target_transform(image)
        
        return input_image, target_image


class ConvAutoencoder(nn.Module):

    def __init__(self, input_channels, encoding_dim, image_size):
        super(ConvAutoencoder, self).__init__()
        self.input_channels = input_channels
        self.image_size = image_size
        
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU()
        )
        
        #flattened size: 64 * 8 * 8 = 4096
        self.flat_size = 64 * (image_size // 8) * (image_size // 8)
        
        self.dropout = nn.Dropout(p=0.2) 
        
        self.h1 =  1024
        self.h2 =  128
        
        self.encoder_lin = nn.Sequential(
            nn.Linear(self.flat_size, self.h1),
            nn.LeakyReLU(),
            nn.Linear(self.h1,self.h2),
            nn.LeakyReLU(),
            nn.Linear(self.h2,encoding_dim),
            nn.Tanh()
        )

        self.decoder_lin = nn.Sequential(
            nn.Linear(encoding_dim,self.h2),
            nn.LeakyReLU(),
            nn.Linear(self.h2,self.h1),
            nn.LeakyReLU(),
            nn.Linear(self.h1,self.flat_size),
            nn.LeakyReLU()
        )
        
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(16, input_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
        
        self.final_conv_channels = 64
        self.final_conv_h_w = self.image_size // 8

    def forward(self, x):

        features = self.encoder_conv(x)

        features_flat = features.view(features.size(0), -1) 
        noisy_features = self.dropout(features_flat)
        encoded = self.encoder_lin(noisy_features)
        
        decoded_flat = self.decoder_lin(encoded)
        
        decoded_features = decoded_flat.view(
            decoded_flat.size(0), 
            self.final_conv_channels, 
            self.final_conv_h_w, 
            self.final_conv_h_w
        )
        
        reconstructed_image = self.decoder_conv(decoded_features)
        
        return reconstructed_image

    def encode(self, x):
        self.eval() 
        with torch.no_grad():
            features = self.encoder_conv(x)
            features_flat = features.view(features.size(0), -1)
            
            return self.encoder_lin(features_flat)



def model_train(model, train_loader, val_loader, n_epochs, learning_rate, weight_decay, device):

    criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    best_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs} (Train)"):
            inputs = inputs.to(device) # Augmented images
            targets = targets.to(device) # Clean images
            
            optimizer.zero_grad()
            
            reconstructed_image = model(inputs)
            loss = criterion(reconstructed_image, targets) 
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                
                val_reconstructed = model(inputs)
                val_loss += criterion(val_reconstructed, targets).item() * inputs.size(0)
            
            val_loss /= len(val_loader.dataset)
        
        print(f'Epoch {epoch+1}/{n_epochs}, Train Loss: {epoch_loss:.6f}, Val Loss: {val_loss:.6f}')
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_wts)
    return model

def save_model(model, filename):
    torch.save(model.state_dict(), f'{filename}.pth')
    print(f"Model saved as {filename}.pth")

def get_all_image_paths(image_dir):
    image_files = glob.glob(os.path.join(image_dir, '*.jpg')) 
    return image_files


if __name__ == '__main__':
    
    all_image_paths = get_all_image_paths(IMAGE_DIRECTORY)
    N_IMAGES = len(all_image_paths)
    
    print(f"Found {N_IMAGES} JPG files in '{IMAGE_DIRECTORY}'.")
    
    full_dataset = GalaxyAutoencoderDataset(all_image_paths, TRAIN_AUG_TRANSFORM, BASE_TRANSFORM)
    train_size = int(0.8 * N_IMAGES)
    test_val_size = N_IMAGES - train_size
    val_size = test_val_size // 2
    test_size = N_IMAGES - train_size - val_size
    

    train_dataset, val_base_dataset_split, test_base_dataset_split = random_split(
        full_dataset, 
        [train_size, val_size, test_size], 
        generator=torch.Generator().manual_seed(RAN_STATE)
    )
    

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    val_paths = [all_image_paths[i] for i in val_base_dataset_split.indices]
    test_paths = [all_image_paths[i] for i in test_base_dataset_split.indices]
    
    val_loader = DataLoader(
        GalaxyAutoencoderDataset(val_paths, BASE_TRANSFORM, BASE_TRANSFORM), 
        batch_size=BATCH_SIZE, 
        shuffle=False
    )
    test_loader_base = DataLoader(
        GalaxyAutoencoderDataset(test_paths, BASE_TRANSFORM, BASE_TRANSFORM), 
        batch_size=BATCH_SIZE, 
        shuffle=False
    )
    
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = ConvAutoencoder(INPUT_CHANNELS, ENCODING_DIM, IMAGE_SIZE).to(device)
    
    model = model_train(model, train_loader, val_loader, N_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, device) 
    save_model(model, 'image_autoencoder')
    

    model.eval()
    all_encoded_data = []

    with torch.no_grad():
        for inputs, _ in tqdm(test_loader_base, desc="Encoding Test Batch"):
            inputs = inputs.to(device)
            encoded_data_batch = model.encode(inputs).cpu().numpy()
            all_encoded_data.append(encoded_data_batch)

    encoded_data = np.concatenate(all_encoded_data, axis=0)