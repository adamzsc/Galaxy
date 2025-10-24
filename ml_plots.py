import matplotlib.pyplot as plt
import seaborn as sb
import numpy as np
import pandas as pd

from astropy.table import Table
from astropy.io import fits

import os
    
out_folder = 'ml_plots/'
directory = os.path.dirname(out_folder)
if not os.path.exists(directory):
    os.makedirs(directory, exist_ok=True)

file_name = 'out'
with fits.open(f'{file_name}.fits') as hdu:
    df = Table(hdu[1].data).to_pandas()
df_05 = df[df['z']<0.5]

    
SHOW = True
font_size = 16

pd.set_option('mode.chained_assignment', None)

def transform(x):
    x=np.array(x)
    den = (1/x) + 1
    return 1/den

def g(X):
    den = 0.411*(1+8.59*(X-0.15))
    return 1/den

def n_plotted(x,y):
    bool_arr = ~(np.isnan(x) | np.isnan(y))
    return np.sum(bool_arr)

def draw_line(x,m,c):
    pos1 = (x[0],(x[0]*m)+c)
    plt.axline(pos1,slope = m,color = 'black')
        
def plot_cm(df,df1,df2,color = 'ur',plt_type = 'dots'):
    fig,ax = plt.subplots(2,2)
    fig.set_figwidth(8)
    fig.set_figheight(5)
    plt.subplots_adjust(wspace=0, hspace=0)
    
    if color == 'ur':
        mag1 = 'absmag_u'
        mag2 = 'absmag_r'
    elif color == 'gr':
        mag1 = 'absmag_g'
        mag2 = 'absmag_r'
    
    for x in ax:
        for y in x:
            y.set_xlim(8.5,12.5)
            if color == 'ur':
                ymin = 0
                ymax = 5  
            elif color == 'gr':
                ymin = -0.5
                ymax = 2
            y.set_ylim(ymin,ymax)
    
    x = np.log10(df['mstar'])
    y = df[mag1] - df[mag2]  
        
    x1 = np.log10(df1['mstar'])
    y1 = df1[mag1] - df1[mag2]
        
    x2 = np.log10(df2['mstar'])
    y2 = df2[mag1] - df2[mag2]
    
    if plt_type == 'dots':
        ax[0,0].scatter(x,y,s=1)
        ax[0,1].scatter(x1,y1,s=1,color = 'red')
        ax[1,1].scatter(x2,y2,s=1,color = 'blue')
        
        ax[1,0].scatter(x1,y1,s=1,color = 'red')
        ax[1,0].scatter(x2,y2,s=1,color = 'blue')
    else:
        sb.kdeplot(x=x,y=y,ax = ax[0,0],fill = True,levels = (0.05,0.25,0.5,0.75,1))       
        sb.kdeplot(x=x1,y=y1,ax = ax[0,1],fill = True,color = 'red',levels = (0.05,0.25,0.5,0.75,1))   
        sb.kdeplot(x=x2,y=y2,ax = ax[1,1],fill = True,levels = (0.05,0.25,0.5,0.75,1))
    
        sb.kdeplot(x=x1,y=y1,ax = ax[1,0],fill = True,color = 'red',label = 'ETGs',levels = (0.05,0.25,0.5,0.75,1))
        sb.kdeplot(x=x2,y=y2,ax = ax[1,0],fill = True,label = 'LTGs',alpha = 0.5,levels = (0.05,0.25,0.5,0.75,1))
    
    ax[0,0].set_ylabel('')
    ax[0,0].text(8.8,0.8*ymax,f'All Galaxies ({n_plotted(x,y)})',fontsize=font_size)
    
    ax[0,1].text(9,0.8*ymax,f'ETGs ({n_plotted(x1,y1)})',fontsize=font_size)
    ax[0,1].tick_params(axis='y', which='both', length=0)  
    ax[0,1].set_xticklabels([])
    ax[0,1].set_yticklabels([])
    ax[0,1].set_ylabel('')
    
    ax[1,1].set_xlabel('')
    ax[1,1].text(9,0.8*ymax,f'LTGs ({n_plotted(x2,y2)})',fontsize=font_size)
    ax[1,1].tick_params(axis='y', which='both', length=0)
    ax[1,1].set_yticklabels([])
    ax[1,1].set_ylabel('')
    
    ax[1,0].set_xlabel('')
    ax[1,0].set_ylabel('') 
    old_ticks=ax[1,0].get_yticks()
    new_ticks=[x for x in old_ticks if x!=ymax]
    ax[1,0].set_yticks(new_ticks)
    
    ax[0,0].grid(True, alpha=0.4)
    ax[0,1].grid(True, alpha=0.4)
    ax[1,1].grid(True, alpha=0.4)
    ax[1,0].grid(True, alpha=0.4)
    
    fig.supxlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
    fig.supylabel(f"${color[0]}-{color[1]}$",x=0.05,fontsize=font_size)
    
    if color =='ur':
        for a in ax.flat:
            a.axline((0,-0.24),slope=0.25,c='green')
            a.axline((0,-0.75),slope=0.25,c='green')
    
def plot_LxW23(df1,label1,df2,label2,snr_lim = 0,plt_type = 'dots',df = None,label = None):
     
    if isinstance(df, pd.DataFrame):
        W2 = df[(df['WISE1_w2snr'] > snr_lim) & (df['WISE1_w3snr'] > snr_lim)]['absmag_w2']
        W3 = df[(df['WISE1_w2snr'] > snr_lim) & (df['WISE1_w3snr'] > snr_lim)]['absmag_w3']
        x = W2 - W3

        y = df[(df['WISE1_w2snr'] > snr_lim) & (df['WISE1_w3snr'] > snr_lim)]['LxB']
        plt.scatter(x,y,s = 1,color = 'gold',label = f'{label} ({n_plotted(x,y)})')
        
    W2_1 = df1[(df1['WISE1_w2snr'] > snr_lim) & (df1['WISE1_w3snr'] > snr_lim)]['absmag_w2']
    W3_1 = df1[(df1['WISE1_w2snr'] > snr_lim) & (df1['WISE1_w3snr'] > snr_lim)]['absmag_w3']
    x_1 = W2_1 - W3_1

    W2_2 = df2[(df2['WISE1_w2snr'] > snr_lim) & (df2['WISE1_w3snr'] > snr_lim)]['absmag_w2']
    W3_2 = df2[(df2['WISE1_w2snr'] > snr_lim) & (df2['WISE1_w3snr'] > snr_lim)]['absmag_w3']
    x_2 = W2_2 - W3_2
    
    y_1 = df1[(df1['WISE1_w2snr'] > snr_lim) & (df1['WISE1_w3snr'] > snr_lim)]['LxB']
    y_2 = df2[(df2['WISE1_w2snr'] > snr_lim) & (df2['WISE1_w3snr'] > snr_lim)]['LxB']
    
    if plt_type == 'dots':
        plt.scatter(x_1,y_1,s = 1,color = 'red',label = f'{label1} ({n_plotted(x_1,y_1)})')
        plt.scatter(x_2,y_2,s = 1,color = 'blue',label = f'{label2} ({n_plotted(x_2,y_2)})')
    else:
        sb.kdeplot(x=x_1,y=y_1,fill = True,color = 'red',label = 'ETGs',log_scale = (False,True),levels = (0.05,0.25,0.5,0.75,1))
        sb.kdeplot(x=x_2,y=y_2,fill = True,label = 'LTGs',alpha = 0.5,log_scale = (False,True),levels = (0.05,0.25,0.5,0.75,1))
        
    plt.grid(alpha=0.4)
    #plt.xlim(-0.5,5.5)
    plt.xlabel('W2-W3',fontsize=font_size)
    plt.ylabel('$L_X (B)\;[erg\; s^{-1}]$' ,fontsize=font_size) 
    if plt_type == 'dots':
        plt.yscale('log')
        plt.legend()
    else:
        plt.legend(handles=[plt.Line2D([], [], color='red'),plt.Line2D([], [], color='blue')], labels=[f'{label1} ({n_plotted(x_1,y_1)})',f'{label2} ({n_plotted(x_2,y_2)})'])


if __name__ == '__main__':
    
    z_lim_etg_spec = 0.2
    z_lim_etg_morph = 0.1
    z_lim_ltg_spec = 0.5
    z_lim_ltg_morph = 0.2
        
    red_spr = df[((df['class_type'] == 'ETG') & (df['z'] < z_lim_etg_spec)) & ((df['combined_zoo_type'] == 'LTG') & (df['z'] < z_lim_ltg_morph))]
    blue_elp = df[((df['class_type'] == 'LTG') & (df['z'] < z_lim_ltg_spec)) & ((df['combined_zoo_type'] == 'ETG') & (df['z'] < z_lim_etg_morph))]
    
    norm_elp = df[((df['class_type'] == 'ETG') & (df['z'] < z_lim_etg_spec)) & ((df['combined_zoo_type'] == 'ETG') & (df['z'] < z_lim_etg_morph))]
    norm_spr = df[((df['class_type'] == 'LTG') & (df['z'] < z_lim_ltg_spec)) & ((df['combined_zoo_type'] == 'LTG') & (df['z'] < z_lim_ltg_morph))]
    
        #FIMP PLOTS
     
    all_samps = range(1,4)
    all_feature_sets = range(1,13)
       
    
    for feature_set in all_feature_sets:
        file_name = f'fimp/fimp{feature_set}.csv'
        directory = os.path.dirname(file_name)
        
        
        if os.path.exists(directory):
            fimp = pd.read_csv(f'fimp/fimp_data/fimp{feature_set}.csv')
        
            # Create the figure and axes
            fig, ax = plt.subplots(2,2)
            
            # Set the width of each bar
            bar_width = 0.8/len(all_samps)
            
            mapping = {
                'hard_ms':'hard_ms',
                'hard_hs':'hard_hs',
                'hard_hm':'hard_hm',
                'Fxo':'$F_{xo}$',
                'z':'$z(d)$',
                'mstar':'$M_{\star}$',
                
                'LxS':'LxS',
                'LxM':'LxM',
                'LxH':'LxH',
                'LxB':'LxB',
                
                'FxS':'FxS',
                'FxM':'FxM',
                'FxH':'FxH',
                'FxB':'FxB',
                
                'W23':'$W2-W3$',
                'W12':'$W1-W2$',
                'iz':'$i-z$',
                'ri':'$r-i$',
                'gr':'$g-r$',
                'ug':'$u-g$',
                
                'abs_W23':'$W2-W3$',
                'abs_W12':'$W1-W2$',
                'abs_iz':'$i-z$',
                'abs_ri':'$r-i$',
                'abs_gr':'$g-r$',
                'abs_ug':'$u-g$',
                
                'absmag_j':'$K$',
                'absmag_h':'$H$',
                'absmag_k':'$J$',
                'absmag_fuv':'$FUV$_mag',
                'absmag_nuv':'$NUV$_mag',
                'absmag_w3':'$W3$',
                'absmag_w2':'$W2$',
                'absmag_w1':'$W1$',
                'absmag_u':'$U$',
                'absmag_g':'$G$',
                'absmag_r':'$R$',
                'absmag_i':'$I$',
                'absmag_z':'$Z$',
                
                '2MASS_k':'$k$',
                '2MASS_h':'$h$',
                '2MASS_j':'$j$',
                'fuv_mag':'$fuv$_mag',
                'nuv_mag':'$nuv$_mag',
                'WISE1_w3':'$w3$',
                'WISE1_w2':'$w2$',
                'WISE1_w1':'$w1$',
                'SDSS18_u':'$u$',
                'gmag':'$g$',
                'rmag':'$r$',
                'imag':'$i$',
                'zmag':'$z$'
                }
            
            # Vectorize the mapping using numpy.vectorize
            vfunc = np.vectorize(lambda x: mapping[x])
            
            n=fimp.shape[0]
            
            l0=0
            l1=int(np.floor(n/4))
            l2=int(np.floor(n/2))
            l3=int(np.floor(3*n/4))
            l4=n
            
            
            
            categories1 = vfunc(fimp['features'][l0:l1])           
            categories2 = vfunc(fimp['features'][l1:l2])
            categories3 = vfunc(fimp['features'][l2:l3])
            categories4 = vfunc(fimp['features'][l3:l4])
            
            values1 = []
            values2 = []
            values3 = []
            values4 = []
            for i in range(len(all_samps)):
                values1.append(fimp[f'means_samp{i+1}'][l0:l1].values)
                values2.append(fimp[f'means_samp{i+1}'][l1:l2].values)
                values3.append(fimp[f'means_samp{i+1}'][l2:l3].values)
                values4.append(fimp[f'means_samp{i+1}'][l3:l4].values)
            values1 = np.array(values1)
            values2 = np.array(values2)
            values3 = np.array(values3)
            values4 = np.array(values4)
                
            ymax = (len(all_samps)-1)*bar_width
            
            # Create the bars
            for i, group in enumerate(all_samps):
                y_pos = np.arange(len(categories1)) + (ymax - i * bar_width)
                ax[0,0].barh(y_pos, values1[i], height=bar_width, label=f'Sample {group}', edgecolor = 'black')
            
            
            for i, group in enumerate(all_samps):
                y_pos = np.arange(len(categories2)) + (ymax - i * bar_width)
                ax[0,1].barh(y_pos, values2[i], height=bar_width, label=f'Sample {group}', edgecolor = 'black')
            
            
            
            for i, group in enumerate(all_samps):
                y_pos = np.arange(len(categories3)) + (ymax - i * bar_width)
                ax[1,0].barh(y_pos, values3[i], height=bar_width, label=f'Sample {group}', edgecolor = 'black')
            
            
            for i, group in enumerate(all_samps):
                y_pos = np.arange(len(categories4)) + (ymax - i * bar_width)
                ax[1,1].barh(y_pos, values4[i], height=bar_width, label=f'Sample {group}', edgecolor = 'black')
            
            
            fig.set_figheight(10)
            fig.set_figwidth(16)
            
            
            # Set the labels and title
            
            dy = ((len(all_samps) - 1)/2) * bar_width
            
            ax[0,0].set_yticks(np.arange(len(categories1))+dy)
            ax[0,0].set_yticklabels(categories1,fontsize=14)
            
            ax[0,1].set_yticks(np.arange(len(categories2))+dy)
            ax[0,1].set_yticklabels(categories2,fontsize=14)
            
            ax[1,0].set_yticks(np.arange(len(categories3))+dy)
            ax[1,0].set_yticklabels(categories3,fontsize=14)
            
            ax[1,1].set_yticks(np.arange(len(categories4))+dy)
            ax[1,1].set_yticklabels(categories4,fontsize=14)
            
            ax[0,0].grid(True, alpha=0.4)
            ax[0,1].grid(True, alpha=0.4)
            ax[1,1].grid(True, alpha=0.4)
            ax[1,0].grid(True, alpha=0.4)
            
            xlim = np.max(np.concatenate([values1.flatten(),values2.flatten(),values3.flatten(),values4.flatten()]))*1.05
            for a in ax:
                for b in a:
                    b.set_xlim(0,xlim)
                    if len(all_samps)>1:
                        b.legend()
                    
            ax[1,0].set_xlabel('Mean |SHAP Value|',fontsize=14)
            ax[1,1].set_xlabel('Mean |SHAP Value|',fontsize=14)
            
            # Show the plot
            directory = os.path.dirname('fimp_plots/')
            if not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
            plt.savefig(f'fimp/fimp_plots/fimp{feature_set}',dpi=300,bbox_inches='tight')
            plt.show()
    
        #RS/BE C-M 
    
    x = np.log10(df['mstar'])
    x_rs = np.log10(red_spr['mstar'])
    x_be = np.log10(blue_elp['mstar'])
    
    x_bs = np.log10(norm_spr['mstar'])
    x_re = np.log10(norm_elp['mstar'])
    
    y = df['absmag_u'] - df['absmag_r']
    y_rs = red_spr['absmag_u'] - red_spr['absmag_r']
    y_be = blue_elp['absmag_u'] - blue_elp['absmag_r']
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',color = 'gold')
    
    plt.scatter(x_be,y_be,s=1,label = f'Star-Forming Ellipticals ({n_plotted(x_be,y_be)})',color = 'blue')
    plt.scatter(x_rs,y_rs,s=1,label = f'Quiescent Spirals ({n_plotted(x_rs,y_rs)})',color = 'red')
    
    plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
    plt.ylabel('$u-r$',fontsize=font_size)
    plt.axline((0,-0.24),slope=0.25,c='green')
    plt.axline((0,-0.75),slope=0.25,c='green')
    plt.xlim(8.5,12.5)
    plt.ylim(0,5)
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/rs-be-CM.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #Star-Forming Spirals & ELLIPTICALS - C-M
        
    y_bs = norm_spr['absmag_u'] - norm_spr['absmag_r']
    y_re = norm_elp['absmag_u'] - norm_elp['absmag_r']
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',color = 'gold')
    
    plt.scatter(x_bs,y_bs,s=1,label = f'Star-Forming Spirals ({n_plotted(x_bs,y_bs)})',color = 'blue')
    plt.scatter(x_re,y_re,s=1,label = f'Quiescent Ellipticals ({n_plotted(x_re,y_re)})',color = 'red')
    
    plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
    plt.ylabel('$u-r$',fontsize=font_size)
    plt.axline((0,-0.24),slope=0.25,c='green')
    plt.axline((0,-0.75),slope=0.25,c='green')
    plt.xlim(8.5,12.5)
    plt.ylim(0,5)
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/bs-re-CM.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        
        #RS/BE C-M (gr)
        
    y = df['absmag_g'] - df['absmag_r']
    y_rs = red_spr['absmag_g'] - red_spr['absmag_r']
    y_be = blue_elp['absmag_g'] - blue_elp['absmag_r']
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',color = 'gold')
    
    plt.scatter(x_be,y_be,s=1,label = f'Star-Forming Ellipticals ({n_plotted(x_be,y_be)})',color = 'blue')
    plt.scatter(x_rs,y_rs,s=1,label = f'Quiescent Spirals ({n_plotted(x_rs,y_rs)})',color = 'red')   
    
    plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
    plt.ylabel('$g-r$',fontsize=font_size)
    plt.xlim(8.5,12.5)
    plt.ylim(-0.5,2)
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/rs-be-CM_gr.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #Star-Forming Spirals & ELLIPTICALS - C-M (gr)
        
    y_bs = norm_spr['absmag_g'] - norm_spr['absmag_r']
    y_re = norm_elp['absmag_g'] - norm_elp['absmag_r']
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',color = 'gold')
    
    plt.scatter(x_bs,y_bs,s=1,label = f'Star-Forming Spirals ({n_plotted(x_bs,y_bs)})',color = 'blue')
    plt.scatter(x_re,y_re,s=1,label = f'Quiescent Ellipticals ({n_plotted(x_re,y_re)})',color = 'red')
    
    plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
    plt.ylabel('$g-r$',fontsize=font_size)
    plt.xlim(8.5,12.5)
    plt.ylim(-0.5,2)
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/bs-re-CM_gr.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #RS/BE Lx-W23
        
    plot_LxW23(red_spr, 'Quiescent Spirals', blue_elp, 'Star-Forming Ellipticals', df = df,label = 'All Galaxies')
    plt.savefig(f'{out_folder}/rs-be-Lx-W23.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #Star-Forming Spirals & ELLIPTICALS - Lx-W23
        
    plot_LxW23(norm_elp, 'Quiescent Ellipticals', norm_spr, 'Star-Forming Spirals', df = df,label = 'All Galaxies')
    plt.savefig(f'{out_folder}/bs-re-Lx-W23.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #RS/BE HR
    
    x = df['hard_ms']
    x_rs = red_spr['hard_ms']
    x_be = blue_elp['hard_ms']
    
    y = df['hard_hm']
    y_rs = red_spr['hard_hm']
    y_be = blue_elp['hard_hm']
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',alpha=0.1)
    
    plt.scatter(x_rs,y_rs,s=10,marker = '*',label = f'Quiescent Spirals ({n_plotted(x_rs,y_rs)})')
    plt.scatter(x_be,y_be,s=10,marker = '^',label = f'Star-Forming Ellipticals ({n_plotted(x_be,y_be)})')
    
    plt.scatter(x,y,c=df['z'],s=1,cmap = 'jet_r',alpha=0.1)
    plt.scatter(x_rs,y_rs,c=red_spr['z'],s=10,marker = '*',cmap = 'jet_r')
    plt.scatter(x_be,y_be,c=blue_elp['z'],s=10,marker = '^',cmap = 'jet_r')
    
    plt.xlabel('hard_ms',fontsize=font_size)
    plt.ylabel('hard_hm',fontsize=font_size)
    
    plt.legend()
    plt.colorbar()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/rs-be-HR.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #Star-Forming Spirals & ELLIPTICALS - HR
    
    x = df['hard_ms']
    x_bs = norm_spr['hard_ms']
    x_re = norm_elp['hard_ms']
    
    y = df['hard_hm']
    y_bs = norm_spr['hard_hm']
    y_re = norm_elp['hard_hm']
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',alpha=0.1)
    
    plt.scatter(x_bs,y_bs,s=10,marker = '*',label = f'Star-Forming Spirals ({n_plotted(x_bs,y_bs)})')
    plt.scatter(x_re,y_re,s=10,marker = '^',label = f'Quiescent Ellipticals ({n_plotted(x_re,y_re)})')
    
    plt.scatter(x,y,c=df['z'],s=1,cmap = 'jet_r',alpha=0.1)
    plt.scatter(x_bs,y_bs,c=norm_spr['z'],s=10,marker = '*',cmap = 'jet_r')
    plt.scatter(x_re,y_re,c=norm_elp['z'],s=10,marker = '^',cmap = 'jet_r')
    
    plt.xlabel('hard_ms',fontsize=font_size)
    plt.ylabel('hard_hm',fontsize=font_size)
    
    plt.legend()
    plt.colorbar()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/bs-re-HR.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #RS/BE HR (NO COLOR)
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',alpha=0.1)
    
    plt.scatter(x_rs,y_rs,s=10,marker = '*',label = f'Quiescent Spirals ({n_plotted(x_rs,y_rs)})')
    plt.scatter(x_be,y_be,s=10,marker = '^',label = f'Star-Forming Ellipticals ({n_plotted(x_be,y_be)})')
    
    plt.xlabel('hard_ms',fontsize=font_size)
    plt.ylabel('hard_hm',fontsize=font_size)
    
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/rs-be-HR-nocol.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
        
        #Star-Forming Spirals & ELLIPTICALS - HR (NO COLOR)
    
    plt.scatter(x,y,s=1,label = f'All Galaxies ({n_plotted(x,y)})',alpha=0.1)
    
    plt.scatter(x_bs,y_bs,s=10,marker = '*',label = f'Star-Forming Spirals ({n_plotted(x_bs,y_bs)})')
    plt.scatter(x_re,y_re,s=10,marker = '^',label = f'Quiescent Ellipticals ({n_plotted(x_re,y_re)})')
    
    plt.xlabel('hard_ms',fontsize=font_size)
    plt.ylabel('hard_hm',fontsize=font_size)
    
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(f'{out_folder}/bs-re-HR-nocol.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
            
        #NUV-r-J
    
    x = df['rmag'] - df['2MASS_j']
    y = df['nuv_mag'] - df['rmag']
    
    x_rs = red_spr['rmag'] - red_spr['2MASS_j']
    y_rs = red_spr['nuv_mag'] - red_spr['rmag']
    
    x_be = blue_elp['rmag'] - blue_elp['2MASS_j']
    y_be = blue_elp['nuv_mag'] - blue_elp['rmag']
    
    x_bs = norm_spr['rmag'] - norm_spr['2MASS_j']
    y_bs = norm_spr['nuv_mag'] - norm_spr['rmag']
    
    x_re = norm_elp['rmag'] - norm_elp['2MASS_j']
    y_re = norm_elp['nuv_mag'] - norm_elp['rmag']
    
    plt.scatter(x,y,color = 'gold', label = f'All Galaxies ({n_plotted(x,y)})',s=1)
    
    plt.scatter(x_rs,y_rs,color = 'blue', label = f'Star-Forming Ellipticals ({n_plotted(x_be,y_be)})',s=3)
    plt.scatter(x_be,y_be,color = 'red', label = f'Quiescent Spirals ({n_plotted(x_rs,y_rs)})',s=3)
    
    plt.grid(alpha=0.4)
    plt.legend()
    plt.xlabel('$r-J$',fontsize=font_size)
    plt.ylabel('$NUV-r$',fontsize=font_size)
    plt.savefig(f'{out_folder}/NUV-r-J.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
    
        #NORMAL NUV-r-J
    
    plt.scatter(x,y,color = 'gold', label = f'All Galaxies ({n_plotted(x,y)})',s=1)
    
    plt.scatter(x_bs,y_bs,color = 'blue', label = f'Star-Forming Spirals ({n_plotted(x_bs,y_bs)})',s=3)
    plt.scatter(x_re,y_re,color = 'red', label = f'Quiescent Ellipticals ({n_plotted(x_re,y_re)})',s=3)
    
    plt.grid(alpha=0.4)
    plt.legend()
    plt.xlabel('$r-J$',fontsize=font_size)
    plt.ylabel('$NUV-r$',fontsize=font_size)
    plt.savefig(f'{out_folder}/NUV-r-J-normal.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
    
        #----------QUIESCENT-RATIO----------#
        
    Nbins = 10
    bin_size = 0.5/Nbins
    ratios_spec = []
    ratios_morph = []
    for x in range(Nbins):
        low_z = x*bin_size
        high_z = (x + 1)*bin_size
        ETGs = df_05[df_05['class_type'] == 'ETG']
        LTGs = df_05[df_05['class_type'] == 'LTG']
        n_ETG = ETGs[ETGs['z'].between(low_z,high_z)].shape[0]
        n_LTG = LTGs[LTGs['z'].between(low_z,high_z)].shape[0]    
        if n_LTG == 0 or n_ETG == 0:
            ratios_spec.append(np.nan)
        else:
            ratios_spec.append(n_ETG/(n_LTG+n_ETG))
        ETGs = df_05[df_05['combined_zoo_type'] == 'ETG']
        LTGs = df_05[df_05['combined_zoo_type'] == 'LTG']
        n_ETG = ETGs[ETGs['z'].between(low_z,high_z)].shape[0]
        n_LTG = LTGs[LTGs['z'].between(low_z,high_z)].shape[0]    
        if n_LTG == 0 or n_ETG == 0:
            ratios_morph.append(np.nan)
        else:
            ratios_morph.append(n_ETG/(n_LTG+n_ETG))
            
    plt.scatter(np.linspace(0,0.5,Nbins),ratios_spec,marker = 'o',color = 'red',label = 'Spec Class')
    plt.scatter(np.linspace(0,0.5,Nbins),ratios_morph,marker = 'o',color = 'blue',label = 'Morphology Class')
    plt.plot(np.linspace(0,0.5,Nbins),ratios_spec,color = 'red')
    plt.plot(np.linspace(0,0.5,Nbins),ratios_morph,color = 'blue')
    plt.xlabel('z',fontsize=font_size)
    plt.title('Observation',fontsize=font_size)
    plt.ylabel('Quiescent Fraction',fontsize=font_size)
    #plt.yscale('log')
    plt.grid()
    plt.legend()
    plt.savefig(f'{out_folder}/ratio_train.png',dpi = 300, bbox_inches='tight')
    if SHOW:
        plt.show()
    else:
        plt.close()
    
    for sample in all_samps:
        
        out_folder_specific = f'samp{sample}'
        directory = os.path.join(out_folder,out_folder_specific)
        if not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
        
        sample_col = f'train_samp{sample}'
        
            #-----TRAIN SAMP-----#
        
        train_df = df[df[sample_col]>=0]
        ETGs = train_df[train_df[sample_col]==0]
        LTGs = train_df[train_df[sample_col]==1]
        
        plot_LxW23(ETGs, 'ETGs', LTGs, 'LTGs',plt_type='shaded')
        plt.savefig(f'{directory}/Lx-W23_train_samp{sample}.png',dpi = 300, bbox_inches='tight')
        if SHOW:
            plt.show()
        else:
            plt.close()
        
        plot_cm(train_df, ETGs, LTGs,plt_type='shaded')
        plt.savefig(f'{directory}/C-M_train_samp{sample}.png',dpi = 300, bbox_inches='tight')
        if SHOW:
            plt.show()
        else:
            plt.close() 
        plot_cm(train_df, ETGs, LTGs,color = 'gr',plt_type='shaded')
        plt.savefig(f'{directory}/C-M_gr_train_samp{sample}.png',dpi = 300, bbox_inches='tight')
        if SHOW:
            plt.show()
        else:
            plt.close()
        
        for feature_set in all_feature_sets:
            
            out_folder_specific = f'samp{sample}set{feature_set}'
            directory = os.path.join(out_folder,out_folder_specific)
            if not os.path.exists(directory):
                    os.makedirs(directory, exist_ok=True)
            
            
            prob_col = f'prob_ts{sample}fs{feature_set}'
            
                #------z<2------#
                
            ETGs = df[df[prob_col]<0.5]
            LTGs = df[df[prob_col]>0.5]
            
            x = df['absmag_r'] - df['absmag_j']
            y = df['absmag_nuv'] - df['absmag_r']
            plt.text(-1,0.2,f'Ext. Target Set ({n_plotted(x,y)})')
            plt.scatter(x,y,c=df[prob_col],s=1,cmap = 'jet_r')
            plt.xlabel('$r-J$',fontsize=font_size)
            plt.ylabel('$NUV-r$',fontsize=font_size)
            plt.grid(alpha=0.4)
            plt.colorbar()
            plt.savefig(f'{directory}/NUV-r-J.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
                
            z = df[prob_col]
            x = np.log10(df['mstar'])
            y = df['LxS']
            plt.text(6.5,8e42,f'Ext. Target Set ({n_plotted(x,y)})')
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$L_X (S)\;[erg\; s^{-1}]$',fontsize=font_size)
            plt.yscale('log')
            plt.colorbar()
            plt.grid(alpha=0.4)
            plt.savefig(f'{directory}/LxS-mstar.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            z = df[prob_col]
            x = np.log10(df['mstar'])
            y = df['LxB']
            plt.text(5,8e42,f'Ext. Target Set ({n_plotted(x,y)})')
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$L_X (B)\;[erg\; s^{-1}]$',fontsize=font_size)
            plt.yscale('log')
            plt.colorbar()
            plt.grid(alpha=0.4)
            plt.savefig(f'{directory}/LxB-mstar.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            plot_LxW23(ETGs, 'ETGs', LTGs, 'LTGs',plt_type = 'shaded')
            plt.savefig(f'{directory}/Lx-W23_pred.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            plot_cm(df, ETGs, LTGs, plt_type = 'shaded')
            plt.savefig(f'{directory}/C-M_pred.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            plot_cm(df, ETGs, LTGs,color = 'gr', plt_type = 'shaded')
            plt.savefig(f'{directory}/C-M_gr_pred.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
                #------z<0.5------#
                   
            ETGs = df_05[df_05[prob_col]<0.5]
            LTGs = df_05[df_05[prob_col]>0.5]
            
            x = df_05['absmag_r'] - df_05['absmag_j']
            y = df_05['absmag_nuv'] - df_05['absmag_r']
            plt.text(-1,0.2,f'Target Set ({n_plotted(x,y)})')
            plt.scatter(x,y,c=df_05[prob_col],s=1,cmap = 'jet_r')
            plt.xlabel('$r-J$',fontsize=font_size)
            plt.ylabel('$NUV-r$',fontsize=font_size)
            plt.grid(alpha=0.4)
            plt.colorbar()
            plt.savefig(f'{directory}/NUV-r-J0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
                
            z = df_05[prob_col]
            x = np.log10(df_05['mstar'])
            y = df_05['LxS']
            plt.text(6.5,8e42,f'Target Set ({n_plotted(x,y)})')
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$L_X (S)\;[erg\; s^{-1}]$',fontsize=font_size)
            plt.yscale('log')
            plt.colorbar()
            plt.grid(alpha=0.4)
            plt.savefig(f'{directory}/LxS-mstar0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            z = df_05[prob_col]
            x = np.log10(df_05['mstar'])
            y = df_05['LxB']
            plt.text(5,8e42,f'Target Set ({n_plotted(x,y)})')      
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$L_X (B)\;[erg\; s^{-1}]$',fontsize=font_size)
            plt.yscale('log')
            plt.colorbar()
            plt.grid(alpha=0.4)
            plt.savefig(f'{directory}/LxB-mstar0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            plot_LxW23(ETGs, 'ETGs', LTGs, 'LTGs',plt_type = 'shaded')
            plt.savefig(f'{directory}/Lx-W23_pred0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            plot_cm(df_05, ETGs, LTGs, plt_type = 'shaded')
            plt.savefig(f'{directory}/C-M_pred0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            plot_cm(df_05, ETGs, LTGs, color = 'gr',plt_type = 'shaded')
            plt.savefig(f'{directory}/C-M_gr_pred0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
                #------PREDICTION PROBABILITIES (W23)------#
                
            W2 = df['absmag_w2']
            W3 = df['absmag_w3']
            x = W2 - W3
            y = df['LxB']
            z = df[prob_col]
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel('W2-W3',fontsize=font_size)
            plt.ylabel('$L_X (B)\;[erg\; s^{-1}]$',fontsize=font_size)
            plt.yscale('log')
            plt.colorbar()
            plt.grid(alpha=0.4)
            plt.text(0,4e38,f'Ext. Target Set ({n_plotted(x,y)})')
            #plt.xlim(-0.5,5.5)
            plt.savefig(f'{directory}/Lx-W23_prob.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            W2 = df_05['absmag_w2']
            W3 = df_05['absmag_w3']
            x = W2 - W3
            y = df_05['LxB']
            z = df_05[prob_col]
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel('W2-W3',fontsize=font_size)
            plt.ylabel('$L_X (B)\;[erg\; s^{-1}]$',fontsize=font_size)
            plt.yscale('log')
            plt.colorbar()
            plt.grid(alpha=0.4)
            plt.text(0,4e38,f'Target Set ({n_plotted(x,y)})')
            #plt.xlim(-0.5,5.5)
            plt.savefig(f'{directory}/Lx-W23_prob0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
                #------PREDICTION PROBABILITIES (CM)------#
                
            x = np.log10(df['mstar'])
            y = df['absmag_u'] - df['absmag_r']
            z = df[prob_col]
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$u-r$',fontsize=font_size)
            plt.colorbar()
            plt.axline((0,-0.24),slope=0.25,c='green')
            plt.axline((0,-0.75),slope=0.25,c='green')
            plt.xlim(8.5,12.5)
            plt.ylim(0,5)
            plt.grid(alpha=0.4)
            plt.text(8.6,4.5,f'Ext. Target Set ({n_plotted(x,y)})')
            plt.savefig(f'{directory}/CM_prob.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            x = np.log10(df_05['mstar'])
            y = df_05['absmag_u'] - df_05['absmag_r']
            z = df_05[prob_col]
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$u-r$',fontsize=font_size)
            plt.colorbar()
            plt.axline((0,-0.24),slope=0.25,c='green')
            plt.axline((0,-0.75),slope=0.25,c='green')
            plt.xlim(8.5,12.5)
            plt.ylim(0,5)
            plt.grid(alpha=0.4)
            plt.text(8.6,4.5,f'Target Set ({n_plotted(x,y)})')
            plt.savefig(f'{directory}/CM_prob0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()  
                
                #------PREDICTION PROBABILITIES (CM - gr)------#
                
            x = np.log10(df['mstar'])
            y = df['absmag_g'] - df['absmag_r']
            z = df[prob_col]
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$g-r$',fontsize=font_size)
            plt.colorbar()
            plt.xlim(8.5,12.5)
            plt.ylim(-0.5,2)
            plt.grid(alpha=0.4)
            plt.text(8.6,1.6,f'Ext. Target Set ({n_plotted(x,y)})')
            plt.savefig(f'{directory}/CM_gr_prob.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            x = np.log10(df_05['mstar'])
            y = df_05['absmag_g'] - df_05['absmag_r']
            z = df_05[prob_col]
            plt.scatter(x,y,s=1,c=z,cmap = 'jet_r')
            plt.xlabel("$\log M_{star}$ [$M_{\odot}$]",fontsize=font_size)
            plt.ylabel('$g-r$',fontsize=font_size)
            plt.colorbar()
            plt.xlim(8.5,12.5)
            plt.ylim(-0.5,2)
            plt.grid(alpha=0.4)
            plt.text(8.6,1.6,f'Target Set ({n_plotted(x,y)})')
            plt.savefig(f'{directory}/CM_gr_prob0.5.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()  
            
                #----------QUIESCENT-RATIO----------#
            
            Nbins = 10
            z_end = 0.5
            bin_size = z_end/Nbins
            
            ratios_low = []
            yerrs_low = []
            
            ratios_mid = []
            yerrs_mid = []
            
            ratios_high = []
            yerrs_high = []
            
            ETGs = df[df[prob_col] < 0.5]
            LTGs = df[df[prob_col] > 0.5]
            for x in range(Nbins):
                low_z = x*bin_size
                high_z = (x + 1)*bin_size
                ETGz = ETGs[ETGs['z'].between(low_z,high_z)]
                LTGz = LTGs[LTGs['z'].between(low_z,high_z)]
                
                n_ETG_low = ETGz[np.log10(ETGz['mstar']).between(10,10.5)].shape[0]
                n_LTG_low = LTGz[np.log10(LTGz['mstar']).between(10,10.5)].shape[0]
                
                n_ETG_mid = ETGz[np.log10(ETGz['mstar']).between(10.5,11)].shape[0]
                n_LTG_mid = LTGz[np.log10(LTGz['mstar']).between(10.5,11)].shape[0]
                
                n_ETG_high = ETGz[np.log10(ETGz['mstar']).between(11,11.5)].shape[0]
                n_LTG_high = LTGz[np.log10(LTGz['mstar']).between(11,11.5)].shape[0]
                
                if n_LTG_low == 0 or n_ETG_low == 0:
                    ratios_low.append(np.nan)
                    err = 0
                else:
                    ratios_low.append(n_ETG_low/(n_ETG_low+n_LTG_low))
                    err = np.sqrt(n_ETG_low*(2*n_ETG_low + n_LTG_low)/(n_ETG_low+n_LTG_low)**3)
                yerrs_low.append(err)
                    
                if n_LTG_mid == 0 or n_ETG_mid == 0:
                    ratios_mid.append(np.nan)
                    err = 0
                else:
                    ratios_mid.append(n_ETG_mid/(n_ETG_mid+n_LTG_mid))
                    err = np.sqrt(n_ETG_mid*(2*n_ETG_mid + n_LTG_mid)/(n_ETG_mid+n_LTG_mid)**3)
                yerrs_mid.append(err)
                
                if n_LTG_high == 0 or n_ETG_high == 0:
                    ratios_high.append(np.nan)
                    err = 0
                else:
                    ratios_high.append(n_ETG_high/(n_ETG_high+n_LTG_high))
                    err = np.sqrt(n_ETG_high*(2*n_ETG_high + n_LTG_high)/(n_ETG_high+n_LTG_high)**3)
                yerrs_high.append(err)
                    
            weaver_x_low = [0.356,0.664,0.946,1.302]
            weaver_y_low = [0.295,0.290,0.292,0.179]
            
            weaver_x_mid = [0.356,0.651,0.960,1.302]
            weaver_y_mid = [0.474,0.423,0.423,0.353]
            
            weaver_x_high = [0.348,0.648,0.948,1.306]
            weaver_y_high = [0.602,0.626,0.509,0.347]
            
            X = np.linspace(0.1,z_end,Nbins) - 0.05
            
            plt.plot(np.linspace(0.1,0.6,100), transform(g(np.linspace(0.1,0.6,100))),label = 'V. de Lapparent et al (2004)',color = 'black',ls = '--')
            
            plt.errorbar(X,ratios_low,yerr=yerrs_low,ls='',capsize=2,marker = 'o',color = 'blue',label = 'Predicted (LM)')
            #plt.errorbar(X,ratios_mid,yerr=yerrs_mid,ls='',capsize=2,marker = 'o',color = 'green',label = 'Predicted (MM)')
            plt.errorbar(X,ratios_high,yerr=yerrs_high,ls='',capsize=2,marker = 'o',color = 'red',label = 'Predicted (HM)')
            
            plt.scatter(weaver_x_low,weaver_y_low,c='blue',marker = 's',label = 'Weaver et al (2023) (LM)')
            plt.plot(weaver_x_low,weaver_y_low,c='blue')
            #plt.scatter(weaver_x_mid,weaver_y_mid,c='green',marker = 's',label = 'Weaver et al (2023) (MM)')
            #plt.plot(weaver_x_mid,weaver_y_mid,c='green')
            plt.scatter(weaver_x_high,weaver_y_high,c='red',marker = 's',label = 'Weaver et al (2023) (HM)')
            plt.plot(weaver_x_high,weaver_y_high,c='red')
                   
            #plt.yscale('log')
            plt.xlabel('z',fontsize=font_size)
            plt.ylabel('Quiescent Fraction',fontsize=font_size)
            plt.ylim(2e-3,1)
            plt.xlim(0,1.5)
            plt.grid()
            
            plt.legend(fontsize=8)
            plt.savefig(f'{directory}/ratio_pred_range.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
                
                #----------QUIESCENT-RATIO 2----------#
       
            Nbins = 10
            z_end = 0.5
            bin_size = z_end/Nbins
            ratios = []
            ratios_low = []
            ratios_high = []
            ETGs = df[(df[prob_col] < 0.5) & (np.log10(df['mstar']).between(9.5,11.5))]
            LTGs = df[(df[prob_col] > 0.5) & (np.log10(df['mstar']).between(9.5,11.5))]
            yerrs = []
            for x in range(Nbins):
                low_z = x*bin_size
                high_z = (x + 1)*bin_size
                ETGz = ETGs[ETGs['z'].between(low_z,high_z)]
                LTGz = LTGs[LTGs['z'].between(low_z,high_z)]
                
                n_ETG = ETGz.shape[0]
                n_LTG = LTGz.shape[0]
                
                if n_LTG == 0 or n_ETG == 0:
                    ratios.append(np.nan)
                    err = 0
                else:
                    ratios.append(n_ETG/(n_ETG+n_LTG))
                    err = np.sqrt(n_ETG*(2*n_ETG + n_LTG)/(n_ETG+n_LTG)**3)
                yerrs.append(err)
            
            weaver_x_all = [0.354,0.652,0.956,1.304]#,1.753,2.253]
            weaver_y_all = [0.128,0.098,0.089,0.05]#,0.043,0.022]
        
            X = np.linspace(0,z_end,Nbins) + (bin_size/2)
        
            plt.errorbar(X,ratios,yerr=yerrs,ls='',marker = 's',capsize=2,color = 'red',label = 'Predicted [9.5,11.5]')
               
            plt.scatter(weaver_x_all,weaver_y_all,c='black',marker = 's',label = 'Weaver et al (2023) [9.5,11.5]')
            plt.plot(weaver_x_all,weaver_y_all,c='black')    
            
            plt.plot(np.linspace(0.1,0.6,100), transform(g(np.linspace(0.1,0.6,100))),label = 'V. de Lapparent et al (2004)',color = 'blue',ls = '--')
         
                   
            #plt.yscale('log')
            plt.xlabel('z',fontsize=font_size)
            plt.ylabel('Quiescent Fraction',fontsize=font_size)
            plt.ylim(0,1)
            plt.xlim(0,1.5)
            plt.grid()
            
            plt.legend(fontsize=8)
            plt.savefig(f'{directory}/ratio_pred_full.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
         
