import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import copy
import tqdm

class Autoencoder(nn.Module):
   def __init__(self, input_size,encoding_dim,l1=64,l2=32,l3=16):
       super(Autoencoder, self).__init__()
       self.encoder = nn.Sequential(
           nn.Linear(input_size, l1),
           nn.LeakyReLU(),
           nn.Linear(l1, l2),
           nn.LeakyReLU(),
           nn.Linear(l2, l3),
           nn.LeakyReLU(),
           nn.Linear(l3, encoding_dim),
       )
       self.decoder = nn.Sequential(
           nn.Linear(encoding_dim, l3),
           nn.LeakyReLU(),
           nn.Linear(l3, l2),
           nn.LeakyReLU(),
           nn.Linear(l2, l1),
           nn.LeakyReLU(),
           nn.Linear(l1, input_size),
           nn.Identity()
       )

   def forward(self, x):
       z = self.encoder(x)
       x_pred = self.decoder(z)
       return x_pred, z

class Deep(nn.Module):
    def __init__(self,n_features,l1=22,l2=16,l3=8):
        super().__init__()
        self.layer1 = nn.Linear(n_features, l1)
        self.act1 = nn.ReLU()
        self.layer2 = nn.Linear(l1, l2)
        self.act2 = nn.ReLU()
        self.layer3 = nn.Linear(l2, l3)
        self.act3 = nn.ReLU()
        self.output = nn.Linear(l3, 1)
        self.sigmoid = nn.Sigmoid()
 
    def forward(self, x):
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        x = self.act3(self.layer3(x))
        x = self.sigmoid(self.output(x))
        return x
    
def save_model(model, path):
    torch.save(model.state_dict(), "models/"+path+".pth")
    #print(f"Model saved successfully to {path}")
    
def train_autoencoder(model, X_train, X_val, n_epochs, batch_size, lr, n_latent, feature_set):

    DAE_NOISE_FACTOR = 0.05  # Gaussian noise standard deviation for DAE
    SPARSITY_WEIGHT = 1e-4   # Lambda for the L1 sparsity penalty

    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr) # Use the passed lr
    scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.5, total_iters=30)
  
    lowest_val_loss = np.inf   
    best_weights = None
    trainingEpoch_loss = []
    validationEpoch_loss = []
    
    means = np.zeros((n_epochs, n_latent))
    stds = np.zeros((n_epochs, n_latent))
 
    for epoch in range(n_epochs):
        step_loss = []
        model.train()
        batch_start = torch.arange(0, len(X_train), batch_size)
        
        with tqdm.tqdm(batch_start, unit="batch", mininterval=0) as bar:
            bar.set_description(f"Epoch {epoch}")
            for start in bar:
                X_batch = X_train[start:start+batch_size]
                
                #Gaussian Noise
                noise = DAE_NOISE_FACTOR * torch.randn(X_batch.shape)
                X_corrupted = X_batch + noise
                
                #Forward pass with corrupted input
                X_pred, Z_latent = model(X_corrupted)
                
                #Reconstruction Loss (comparing prediction to UNCORRUPTED input)
                reconstruction_loss = loss_fn(X_pred, X_batch)
                
                #Sparsity Loss (L1 Regularization)
                sparsity_loss = SPARSITY_WEIGHT * torch.norm(Z_latent, p=1)
                
                #Total Loss
                loss = reconstruction_loss + sparsity_loss
                
                step_loss.append(loss.detach().numpy())
                
                #Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                bar.set_postfix(
                    recon_loss=float(reconstruction_loss),
                    sparsity_loss=float(sparsity_loss)
                )
        trainingEpoch_loss.append(np.mean(step_loss))       
        
        # --- Validation Loop  ---
        model.eval()
        batch_start = torch.arange(0, len(X_val), batch_size)
        with tqdm.tqdm(batch_start, unit="batch", mininterval=0, disable=True) as bar:
            validationStep_loss = []
            for start in bar:
                X_batch = X_val[start:start+batch_size]
                
                # Use UNCORRUPTED input for validation
                X_pred, Z_latent = model(X_batch) 
                
                # Loss calculation on validation data
                reconstruction_loss = loss_fn(X_pred, X_batch)
                sparsity_loss = SPARSITY_WEIGHT * torch.norm(Z_latent, p=1)
                val_loss = reconstruction_loss + sparsity_loss
                validationStep_loss.append(val_loss.detach().numpy())
                
        val_loss = np.mean(validationStep_loss)
        validationEpoch_loss.append(val_loss)
        
        scheduler.step()
        
        if val_loss < lowest_val_loss:
            best_weights = copy.deepcopy(model.state_dict())
            lowest_val_loss = val_loss
            best_epoch = epoch
            
        encoded_data = model.encoder(X_train)
        latent_vars = pd.DataFrame(data=encoded_data.detach().numpy(),columns=[f'var{i}'for i in range(n_latent)])
        latent_vars.reset_index(drop=True, inplace=True)

        means[epoch] = latent_vars.mean()
        stds[epoch] = latent_vars.std()
                        
    model.load_state_dict(best_weights)
    
    plt.plot(range(n_epochs),trainingEpoch_loss,label = 'Training')
    plt.plot(range(n_epochs),validationEpoch_loss,label = 'Validation')
    plt.vlines(best_epoch, np.min(trainingEpoch_loss), np.max(trainingEpoch_loss), ls =  '--',color = 'black')
    plt.legend()
    plt.title(f'Lowest Val Loss: {lowest_val_loss}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE + Sparsity)')
    plt.savefig(f'latent/loss_curves/loss_{feature_set}_n={n_latent}.png',dpi=300)
    plt.show()   
    
    for i in range(n_latent):
        plt.plot(range(n_epochs),means[:,i],label = f'F{i}')
        plt.fill_between(range(n_epochs), means[:,i] - stds[:,i], means[:,i] + stds[:,i], alpha=0.2)
    plt.xlabel('Epoch')
    plt.ylabel('Mean Value')
    plt.legend()
    plt.show()

    return model,best_epoch

def train_deep(model, X_train, y_train, X_val, y_val, n_epochs, batch_size, lr, directory):
    # loss function and optimizer
    loss_fn = nn.BCELoss()  # binary cross entropy
    optimizer = optim.Adam(model.parameters(), lr=lr)
  
    # Hold the best model
    lowest_val_loss = np.inf   # init to infinity
    best_weights = None

    trainingEpoch_loss = []
    validationEpoch_loss = []
 
    for epoch in range(n_epochs):
        step_loss = []
        model.train()
        batch_start = torch.arange(0, len(X_train), batch_size)
        with tqdm.tqdm(batch_start, unit="batch", mininterval=0) as bar:
            bar.set_description(f"Epoch {epoch}")
            for start in bar:
                # take a batch
                X_batch = X_train[start:start+batch_size]
                y_batch = y_train[start:start+batch_size]
                # forward pass
                y_pred = model(X_batch)
                loss = loss_fn(y_pred, y_batch)
                step_loss.append(loss.detach().numpy())
                # backward pass
                optimizer.zero_grad()
                loss.backward()
                # update weights
                optimizer.step()
                
                acc = (y_pred.round() == y_batch).float().mean()
                bar.set_postfix(
                    loss=float(loss),
                    acc=float(acc)
                )
        trainingEpoch_loss.append(np.mean(step_loss))       
        
        model.eval()
        batch_start = torch.arange(0, len(X_val), batch_size)
        with tqdm.tqdm(batch_start, unit="batch", mininterval=0, disable=True) as bar:
            validationStep_loss = []
            for start in bar:
                # take a batch
                X_batch = X_val[start:start+batch_size]
                y_batch = y_val[start:start+batch_size]
                # forward pass
                y_pred = model(X_batch)
                loss = loss_fn(y_pred, y_batch)
                validationStep_loss.append(loss.detach().numpy())
        val_loss = np.mean(validationStep_loss)
        validationEpoch_loss.append(val_loss)
        
        # evaluate loss at end of each epoch
        if val_loss < lowest_val_loss:
            best_weights = copy.deepcopy(model.state_dict())
            lowest_val_loss = val_loss
            best_epoch = epoch
        
        
    # restore model and return best accuracy
    model.load_state_dict(best_weights)
    
    plt.plot(range(n_epochs),trainingEpoch_loss,label = 'Training')
    plt.plot(range(n_epochs),validationEpoch_loss,label = 'Validation')
    plt.vlines(best_epoch, 0, 1, ls =  '--',color = 'black')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Loss (BCE)')
    plt.savefig(f'{directory}/loss_curve.png',dpi = 300, bbox_inches='tight')
    plt.show()
    
    return model,best_epoch


