import torch

import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split

from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

import numpy as np
import pandas as pd

from astropy.table import Table
from astropy.io import fits

import model_utils as m



pd.set_option('mode.chained_assignment', None)
    
with fits.open('out.fits') as hdu:
    df = Table(hdu[1].data).to_pandas()
    
lin_cols = ['hard_hm','hard_hs','hard_ms',
               'WISE1_w1snr','WISE1_w2snr','WISE1_w3snr',
               'z',
               'absmag_w1', 'absmag_w2', 'absmag_w3',
               'WISE1_w1','WISE1_w2','WISE1_w3',
               'SDSS18_u','gmag','rmag','imag','zmag',
               'absmag_u','absmag_g', 'absmag_r', 'absmag_i', 'absmag_z',
               'absmag_j','absmag_h','absmag_k',
               'MASS_j','MASS_k','MASS_h'
]
log_cols = ['LxB','LxH','LxM','LxS',
               'FxB','FxH','FxM','FxS','mstar','Fxo']

scaler = StandardScaler()
imputer = KNNImputer(n_neighbors=40,weights='distance')

batch_size = 32
learning_rate = 0.0003
n_epochs = 200

z_train_lim_etg_spec = 0.2
z_train_lim_etg_morph = 0.1
z_train_lim_ltg_spec = 0.5
z_train_lim_ltg_morph = 0.2

#n_latent = 6
#feature_set = 12


    #FEATURE SETS

base_features = ['hard_hm','hard_hs','hard_ms','Fxo','mstar']

fluxes      = ['FxB','FxH','FxM','FxS']
lumins      = ['LxB','LxH','LxM','LxS']
mags        = ['gmag','rmag','imag','zmag','WISE1_w1','WISE1_w2','WISE1_w3']
abs_mags    = ['absmag_g','absmag_r','absmag_i','absmag_z','absmag_w1', 'absmag_w2', 'absmag_w3']
colors      = ['gr','ri','iz','W12','W23']
other_mags        = ['SDSS18_u','2MASS_j','2MASS_h','2MASS_k']
other_abs_mags    = ['absmag_u','absmag_j','absmag_h','absmag_k']
ucol        = ['ug']

new_features = {
    1   : fluxes + mags + colors,
    2   : fluxes + colors,
    3   : fluxes + mags,
    4   : fluxes + mags + colors + other_mags + ucol,
    5   : fluxes + colors + ucol,
    6   : fluxes + mags + other_mags,
    
    7   : lumins + abs_mags + colors,
    8   : lumins + colors,
    9   : lumins + abs_mags,
    10  : lumins + abs_mags + colors + other_abs_mags + ucol,
    11  : lumins + colors + ucol,
    12  : lumins + abs_mags + other_abs_mags
    }


for feature_set in range(1,13):
    for n_latent in [2,4,6,8]:

        new = new_features[feature_set]
        
        features = base_features + new
        
        n_features = len(features)
            
        
        #--------TRAINING SET--------#
        
        X = df[features]
        
        used_log_cols_bool = np.isin(log_cols,X.columns)
        used_log_cols = np.array(log_cols)[used_log_cols_bool]
        
        X[used_log_cols] = np.log10(X[used_log_cols])
        
        #--------            --------#
        
        ran_state = 0
        
        X_train, X_val = train_test_split(X, test_size = 0.2, random_state = ran_state)
        
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val) 
        
        X_train = imputer.fit_transform(X_train)
        X_val = imputer.transform(X_val)        
        
        X_train = torch.tensor(X_train,dtype=torch.float32)
        X_val = torch.tensor(X_val,dtype=torch.float32)
        
        torch.manual_seed(ran_state)  
            
        model = m.Autoencoder(n_features,n_latent)
        
        model,total_epochs = m.train_autoencoder(model, X_train, X_val, n_epochs, batch_size, learning_rate, n_latent, feature_set)
        m.save_model(model,f'autoencoders/autoencoder_{feature_set}_n={n_latent}')
        
        X = scaler.transform(X)
        X = imputer.transform(X)
        
        
        # Encoding the data using the trained autoencoder
        encoded_data = model.encoder(torch.tensor(X,dtype=torch.float32))
        reconstructed_features = model.decoder(encoded_data).detach().numpy()
        X_train = X_train.detach().numpy()
        
        MSE = (reconstructed_features-X)**2
        
        x = MSE.flatten()
        plt.hist(x,bins=20,edgecolor='black')
        plt.xlabel("MSE")
        plt.show()
        
        latent_vars = pd.DataFrame(data=encoded_data.detach().numpy(),columns=[f'var{i}'for i in range(n_latent)])      
        latent_vars.to_csv(f'latent/latent_data/latent_{feature_set}_n={n_latent}.csv',index=False)
        
        sb.pairplot(
          latent_vars, corner=True, 
          plot_kws=dict(alpha=0.3, edgecolor='none'),
          diag_kind="hist",
          diag_kws=dict(multiple="stack", edgecolor='none'),
        )
        plt.savefig(f'latent/latent_plots/full/latent_{feature_set}_n={n_latent}.png',dpi=300)
        plt.show()
