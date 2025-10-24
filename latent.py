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

def n_plotted(x,y):
    bool_arr = ~(np.isnan(x) | np.isnan(y))
    return np.sum(bool_arr)

def plot_hists(cols,log_cols,df,hue):
    value_counts = df[hue].value_counts()
    colors = ['blue','red','green','orange']
    for col_name in cols:
        for value, count in value_counts.items():
            X = df[df[hue]==value]
            
            if col_name in log_cols:
                plt.hist(np.log10(X[col_name]),color = colors[value],density=True,alpha=0.4,label = f'{value} ({count})',bins=20)            
                plt.hist(np.log10(X[col_name]),color = colors[value],density=True,histtype = 'step',bins=20)
                
                plt.xlabel(f'log {col_name}',fontsize=16)
                
            else:        
                plt.hist(X[col_name],color = colors[value],density=True,alpha=0.4,label = f'{value} ({count})',bins=20)
                plt.hist(X[col_name],color = colors[value],density=True,histtype = 'step',bins=20)
                
                plt.xlabel(f'{col_name}',fontsize=16)
    
        plt.legend(fontsize=14) 
        plt.savefig(f'hists/hist_{col_name}',dpi = 300)
        plt.show()
        
if __name__ == '__main__':
        
    latent_df = pd.read_csv('latent.csv')
    latent_df.index = df.index
    
    #---------------------#
    
    if not ('tsne1' in list(latent_df.columns)):
        tsne = TSNE(n_components=2, perplexity = 50, random_state=42)
        X_tsne = tsne.fit_transform(latent_df)
        df['tsne1'] = X_tsne[:,0]
        df['tsne2'] = X_tsne[:,1]
        
        df.to_csv('latent.csv',index=False)
    
    #---------------------#
    df = pd.concat([df,latent_df],axis=1)
    
    qu = df[df['class_type']=='ETG']
    sf = df[df['class_type']=='LTG']
    
    ell = df[df['combined_zoo_type'] == 'ETG']
    sp = df[df['combined_zoo_type'] == 'LTG']
    
    qu_spirals = df[(df['class_type']=='ETG') & (df['combined_zoo_type'] == 'LTG')]
    sf_ellipticals = df[(df['class_type']=='LTG') & (df['combined_zoo_type'] == 'ETG')]
    
    train = df[df['train_samp1']!=-9]
    
    x='tsne1'
    y='tsne2'
    
    plt.legend()
    plt.show()
    
    plt.scatter(df[x],df[y],s=3,label = 'All',color = 'gray',alpha = 0.3)
    plt.scatter(qu[x],qu[y],label = 'Quiescent',s=3)
    plt.scatter(sf[x],sf[y],label = 'Star Forming',s=3)
    plt.xlabel(f'{x}')
    plt.ylabel(f'{y}')
    plt.legend()
    plt.show()
    
    plt.scatter(df[x],df[y],s=3,label = 'All',color = 'gray',alpha = 0.3)
    plt.scatter(ell[x],ell[y],label = 'Ellipticals',s=3)
    plt.scatter(sp[x],sp[y],label = 'Spirals',s=3)
    plt.xlabel(f'{x}')
    plt.ylabel(f'{y}')
    plt.legend()
    plt.show()
    
    plt.scatter(df[x],df[y],s=3,label = 'All',color = 'gray',alpha = 0.3)
    plt.scatter(sf_ellipticals[x],sf_ellipticals[y],label = 'SF Ellipticals',s=3)
    plt.scatter(qu_spirals[x],qu_spirals[y],label = 'QU Spirals',s=3)
    plt.xlabel(f'{x}')
    plt.ylabel(f'{y}')
    plt.legend()
    plt.show()
    
    plt.scatter(df[x],df[y],s=3,label = 'All',color = 'gray',alpha = 0.3)
    plt.scatter(train[x],train[y],s=3,label = 'Train',color = 'green')
    plt.xlabel(f'{x}')
    plt.ylabel(f'{y}')
    plt.legend()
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

