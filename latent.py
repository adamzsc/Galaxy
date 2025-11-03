import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN

from sklearn.manifold import TSNE

from astropy.table import Table
from astropy.io import fits

with fits.open('out.fits') as hdu:
    df = Table(hdu[1].data).to_pandas()   

        
feature_set = 8
n_latent = 6
        
if __name__ == '__main__':
    
    file_dir = f'latent\latent_data\latent_{feature_set}_n={n_latent}.csv'  
    
    latent_df = pd.read_csv(file_dir)
    latent_df.index = df.index
    
    #---------------------#
    
    if not ('tsne1' in list(latent_df.columns)):
        tsne = TSNE(n_components=2, perplexity = 50, random_state=42)
        X_tsne = tsne.fit_transform(latent_df)
        latent_df['tsne1'] = X_tsne[:,0]
        latent_df['tsne2'] = X_tsne[:,1]
        
        latent_df.to_csv(file_dir,index=False)
    
    #---------------------#
    df = pd.concat([df,latent_df],axis=1)
    
    qu = df[df['class_type']=='ETG']
    sf = df[df['class_type']=='LTG']
    
    ell = df[df['combined_zoo_type'] == 'ETG']
    sp = df[df['combined_zoo_type'] == 'LTG']
    
    x='tsne1'
    y='tsne2'
    
    plt.scatter(df[x],df[y],s=3,label = 'All',color = 'gray',alpha = 0.3)
    plt.scatter(qu[x],qu[y],label = 'Quiescent',s=3)
    plt.scatter(sf[x],sf[y],label = 'Star Forming',s=3)
    plt.xlabel(f'{x}')
    plt.ylabel(f'{y}')
    plt.legend()
    plt.savefig(f'latent/latent_plots/tsne/SF/tsne_{feature_set}_n={n_latent}.png',dpi=300)
    plt.show()
    
    plt.scatter(df[x],df[y],s=3,label = 'All',color = 'gray',alpha = 0.3)
    plt.scatter(ell[x],ell[y],label = 'Ellipticals',s=3)
    plt.scatter(sp[x],sp[y],label = 'Spirals',s=3)
    plt.xlabel(f'{x}')
    plt.ylabel(f'{y}')
    plt.legend()
    plt.savefig(f'latent/latent_plots/tsne/MORPH/tsne_{feature_set}_n={n_latent}.png',dpi=300)
    plt.show()
    
    for samp in range(1,4):
        for feature_set in range(1,13):
            prob_col = df[f'prob_ts{samp}fs{feature_set}']
            
            plt.scatter(df[x],df[y],s=3,c=prob_col,cmap = 'jet_r')
            plt.xlabel(f'{x}')
            plt.ylabel(f'{y}')
            plt.title(f'ts{samp}fs{feature_set}')
            plt.colorbar()
            plt.show()
    
    
    cols = ['LxB','LxH','LxM','LxS','hard_hm','hard_hs','hard_ms',
    'z', 'Fxo', 
    'mstar','absmag_j','absmag_h','absmag_k',
    'absmag_u','absmag_g','absmag_r','absmag_i','absmag_z','absmag_w1', 'absmag_w2', 'absmag_w3'
    ]
    log_cols = ['LxB','LxH','LxM','LxS','Fxo','mstar']
    
    for col in cols:
        
        plt.title(col)
        if col in log_cols:
            plt.scatter(df[x],df[y],c=np.log10(df[col]),s=3)
        else:
            plt.scatter(df[x],df[y],c=df[col],s=3)
        plt.xlabel(f'{x}')
        plt.ylabel(f'{y}')
        plt.colorbar()
        plt.show()

        
        #-------------#

