import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, recall_score, precision_score

from astropy.table import Table
from astropy.io import fits

import feature_importance as ft
import model_utils as m

import os



all_samples = range(1,4)
all_feature_sets = range(1,13)
    
out_folder = 'ml_plots/'
directory = os.path.dirname(out_folder)
if not os.path.exists(directory):
    os.makedirs(directory, exist_ok=True)
        
SHOW = True

file_name = 'out'
with fits.open(f'{file_name}.fits') as hdu:
    df = Table(hdu[1].data).to_pandas()    
    #set unknown values to nan


batch_size = 32
learning_rate = 0.0003

z_train_lim_etg_spec = 0.2
z_train_lim_etg_morph = 0.1
z_train_lim_ltg_spec = 0.5
z_train_lim_ltg_morph = 0.2

pd.set_option('mode.chained_assignment', None)

lin_cols = ['hard_hm','hard_hs','hard_ms',
               'z',
               'absmag_w1', 'absmag_w2', 'absmag_w3',
               'WISE1_w1','WISE1_w2','WISE1_w3',
               'SDSS18_u','gmag','rmag','imag','zmag',
               'absmag_u','absmag_g', 'absmag_r', 'absmag_i', 'absmag_z',
               'absmag_j','absmag_h','absmag_k',
               '2MASS_j','2MASS_k','2MASS_h',
               'nuv_mag','fuv_mag','absmag_nuv','absmag_fuv']

log_cols = ['LxB','LxH','LxM','LxS',
               'FxB','FxH','FxM','FxS','mstar','Fxo']

scaler = StandardScaler()
imputer = KNNImputer(n_neighbors=40)

accs = np.full((3,12),np.nan)
precs = np.full((3,12),np.nan)
recs = np.full((3,12),np.nan)
f1s = np.full((3,12),np.nan)
tps= np.full((3,12),np.nan)
fps= np.full((3,12),np.nan)
tns= np.full((3,12),np.nan)
fns= np.full((3,12),np.nan)
sampsets = np.full((3,12),"",dtype='S8')
epochs = np.full((3,12),np.nan)

#-------------------------#

base_features = ['hard_hm','hard_hs','hard_ms',
                 'z',
                 'Fxo','mstar'
]

fluxes      = ['FxB','FxH','FxM','FxS']
lumins      = ['LxB','LxH','LxM','LxS']
mags        = ['gmag','rmag','imag','zmag','WISE1_w1','WISE1_w2','WISE1_w3']
abs_mags    = ['absmag_g','absmag_r','absmag_i','absmag_z','absmag_w1','absmag_w2','absmag_w3']
colors          = ['gr','ri','iz','W12','W23']
abs_colors      = ['abs_gr','abs_ri','abs_iz','abs_W12','abs_W23']
other_mags        = ['SDSS18_u','2MASS_j','2MASS_h','2MASS_k']
other_abs_mags    = ['absmag_u','absmag_j','absmag_h','absmag_k']
ucol            = ['ug']
abs_ucol        = ['abs_ug']

new_features = {
    1   : fluxes + mags + colors,
    2   : fluxes + colors,
    3   : fluxes + mags,
    4   : fluxes + mags + colors + other_mags + ucol,
    5   : fluxes + colors + ucol,
    6   : fluxes + mags + other_mags,
    
    7   : lumins + abs_mags + abs_colors,
    8   : lumins + abs_colors,
    9   : lumins + abs_mags,
    10  : lumins + abs_mags + abs_colors + other_abs_mags + abs_ucol,
    11  : lumins + abs_colors + abs_ucol,
    12  : lumins + abs_mags + other_abs_mags
    }

for sample in all_samples:
    print('TS',sample)
    for feature_set in all_feature_sets:
        print('FS',feature_set)
        n_epochs = 1000
        
        out_folder_specific = f'samp{sample}set{feature_set}'
        directory = os.path.join(out_folder,out_folder_specific)
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        
        #FEATURE SETS

        new = new_features[feature_set]
      
        features = base_features + new
        n_features = len(features)
            
            #SAMPLES
        
        #AND (1)
        if sample == 1:
            etg_bool = ((df['class_type'] == 'ETG') & (df['z'] < z_train_lim_etg_spec)) & ((df['combined_zoo_type'] == 'ETG') & (df['z'] < z_train_lim_etg_morph))
            ltg_bool = ((df['class_type'] == 'LTG') & (df['z'] < z_train_lim_ltg_spec)) & ((df['combined_zoo_type'] == 'LTG') & (df['z'] < z_train_lim_ltg_morph))
            train_df = df[etg_bool | ltg_bool]
            y_vals = np.where(train_df['class_type'] == 'ETG',0,1)   
                #update table info
            df['train_samp1'] = -9.0
            df.loc[etg_bool,'train_samp1'] = 0
            df.loc[ltg_bool,'train_samp1'] = 1
        
        #REDUCED SPEC (2)
        elif sample == 2:
            etg_bool = (df['class_type'] == 'ETG') & (df['combined_zoo_type'] != 'LTG') & (df['z'] < z_train_lim_etg_spec)
            ltg_bool = ((df['class_type'] == 'LTG') & (df['z'] < z_train_lim_ltg_spec)) & ~((df['combined_zoo_type'] == 'ETG') & (df['z'] < z_train_lim_etg_morph))
            train_df = df[etg_bool | ltg_bool]
            y_labels = np.where(train_df['class_type'].notnull(),train_df['class_type'],train_df['combined_zoo_type']) 
            y_vals = np.where(y_labels == 'ETG',0,1)  
                    #update table info
            df['train_samp2'] = -9.0
            df.loc[etg_bool,'train_samp2'] = 0
            df.loc[ltg_bool,'train_samp2'] = 1
        
        #SPEC CLASS ONLY (3)
        elif sample == 3:
            etg_bool = (df['class_type'] == 'ETG') & (df['z'] < z_train_lim_etg_spec)
            ltg_bool = (df['class_type'] == 'LTG') & (df['z'] < z_train_lim_ltg_spec)
            train_df = df[etg_bool | ltg_bool]
            y_vals = np.where(train_df['class_type'] == 'ETG',0,1)    
                    #update table info
            df['train_samp3'] = -9.0
            df.loc[etg_bool,'train_samp3'] = 0
            df.loc[ltg_bool,'train_samp3'] = 1
            
        train_df[log_cols] = np.log10(train_df[log_cols])
        
        
        #--------TRAINING SET--------#
        
        X = train_df[features]
        
        #--------            --------#
        
        ran_state = 0
        
        X_train, X_test, y_train, y_test = train_test_split(X, y_vals, test_size = 0.3, random_state = ran_state)
        
        X_test, X_val, y_test, y_val = train_test_split(X_test, y_test, test_size=0.33, random_state = ran_state) # 0.25 x 0.8 = 0.2

        
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        X_val = scaler.transform(X_val) 
        
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)
        X_val = imputer.transform(X_val)        

        X_train = torch.tensor(X_train,dtype=torch.float32)
        X_test = torch.tensor(X_test,dtype=torch.float32)
        X_val = torch.tensor(X_val,dtype=torch.float32)

        y_train = torch.tensor(y_train,dtype=torch.float32).reshape(-1, 1)
        y_test = torch.tensor(y_test,dtype=torch.float32).reshape(-1, 1)
        y_val = torch.tensor(y_val,dtype=torch.float32).reshape(-1, 1)
        
        torch.manual_seed(ran_state)  
            
        model = m.Deep(n_features)
                  
        model,total_epochs = m.train_deep(model, X_train, y_train, X_val, y_val, n_epochs, batch_size, learning_rate, directory)
        m.save_model(model,'deep/'+out_folder_specific)
         
        exp = ft.shap_importance(model, X_train, X_test, features)
        ft.shap_summary(exp,out_folder_specific)
        ft.shap_bar(exp,sample,feature_set,features) 
        
        with torch.no_grad():
        
            # Plot the ROC curve
            y_pred = model(X_test)
            fpr, tpr, thresholds = roc_curve(y_test, y_pred)

            plt.plot(fpr, tpr) # ROC curve = TPR vs FPR
            plt.title("Receiver Operating Characteristics")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.savefig(f'{directory}/roc.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
            
            cm = confusion_matrix(y_test, y_pred.round())
            precision = precision_score(y_test, y_pred.round())
            recall = recall_score(y_test, y_pred.round())
            
            if (precision + recall == 0):
                f1 = np.nan
            else:
                f1 = 2 * (precision * recall)/(precision + recall)                
            
            disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=['ETG','LTG'])
            disp.plot()
            plt.savefig(f'{directory}/confusion_matrix.png',dpi = 300, bbox_inches='tight')
            if SHOW:
                plt.show()
            else:
                plt.close()
                
        X_all = df[features]
        
        used_log_cols_bool = np.isin(log_cols,X_all.columns)
        used_log_cols = np.array(log_cols)[used_log_cols_bool]
        
        X_all[used_log_cols] = np.log10(X_all[used_log_cols])
        
        X_all = scaler.transform(X_all)
        X_all = imputer.transform(X_all)     
        
        X_all = torch.tensor(X_all,dtype=torch.float32)
        
        y_probs = model(X_all).detach().numpy().T.flatten()
            #--PERFORMANCE--#
        acc = (y_pred.round() == y_test).float().mean().item()
        
        
        print("-- Performance --")
        print(f"Epochs: {n_epochs}")
        print(f"Accuracy: {acc*100:.2f}")
        print(f"Precision: {round(precision,3)}")
        print(f"Recall: {round(recall,3)}")
        print(f"F1 score: {round(f1,3)}\n")
            
        TN = cm[0, 0]
        FP = cm[0, 1]
        FN = cm[1, 0]
        TP = cm[1, 1]
            
        accs[sample-1,feature_set-1] = acc
        precs[sample-1,feature_set-1] = precision
        recs[sample-1,feature_set-1] = recall
        f1s[sample-1,feature_set-1] = f1
        
        tps[sample-1,feature_set-1] = TP
        fps[sample-1,feature_set-1] = FP
        tns[sample-1,feature_set-1] = TN
        fns[sample-1,feature_set-1] = FN
        
        epochs[sample-1,feature_set-1] = total_epochs
        sampsets[sample-1,feature_set-1] = f"ts{sample}-fs{feature_set}"
   

            #Update probs in table
        print(y_probs)
        df[f'prob_ts{sample}fs{feature_set}'] = y_probs
                   
        #Write table
table = Table.from_pandas(df)
table.write(f'{file_name}.fits', format='fits', overwrite=True)

    #Write summary table
data = {
    'samp-set':sampsets.flatten(),
    'Epochs':epochs.flatten(),
    'Accuracy':accs.flatten(),
    'Precision':precs.flatten(),
    'Recall':recs.flatten(),
    'F1':f1s.flatten(),
    'TP':tps.flatten(),
    'FP':fps.flatten(),
    'TN':tns.flatten(),
    'FN':fns.flatten()
        }
summary_df = pd.DataFrame(data)

file_path = 'summary.fits'
if os.path.exists(file_path):
    with fits.open(file_path) as hdu:
        existing_df = Table(hdu[1].data).to_pandas()

    bool_arr = summary_df['Accuracy'].notnull()
    existing_df.loc[bool_arr] = summary_df.loc[bool_arr]
    summary_table = Table.from_pandas(existing_df)
    summary_table.write('summary.fits', format='fits', overwrite=True)

else:
    summary_table = Table.from_pandas(summary_df)
    summary_table.write('summary.fits', format='fits', overwrite=True)
    
    
    



