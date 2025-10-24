import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import shap
from shap import Explanation

import os

from sklearn.inspection import permutation_importance

from sklearn.ensemble import RandomForestClassifier

def shap_importance(model,X_train,X_test,features):
    # Initialize JS visualization
    shap.initjs()

    # Calculate SHAP values
    explainer = shap.DeepExplainer(model, X_train)
    
    exp = explainer(X_test)
    exp.values = exp.values.reshape((X_test.shape[0],len(features)))
    exp.feature_names = features   
    
    return exp

def shap_summary(exp,file_name):
    shap_values = exp.values
    data = exp.data
    shap.plots.violin(shap_values, features=data, feature_names=exp.feature_names, plot_type="layered_violin",show=False)
    
    plt.savefig(f'fimp/fimp_plots/shap_summary_{file_name}.png',dpi=300)
    plt.show()  
    
def shap_bar(exp,sample,feature_set,features):
    vals = exp.values
    
    means = []
    for x in features:
        i = exp.feature_names.index(x)
        means.append(np.mean(abs(vals[:,i])))
        
    directory = os.path.dirname('fimp/')
    if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
    
    file_path = f'fimp/fimp{feature_set}.csv'
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        data = {'features': features,'means_samp1': np.zeros(len(features)),'means_samp2': np.zeros(len(features)),'means_samp3': np.zeros(len(features)),'means_samp4': np.zeros(len(features))}
        df = pd.DataFrame(data)
    df[f'means_samp{sample}'] = means
    
    df.to_csv(f'fimp/fimp_data/fimp{feature_set}.csv',index=False)