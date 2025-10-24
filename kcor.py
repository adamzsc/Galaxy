import numpy as np
import pandas as pd
import kcorrect

from kcorrect.utils import sdss_asinh_to_maggies,sdss_ab_correct

from astropy.table import Table
from astropy.io import fits

def flux_to_luminosity(F,d):
    return F*4*np.pi*(d*3.086e24)**2  

with fits.open('master_100K.fits') as hdu:
    df = Table(hdu[1].data).to_pandas()

    #Lx-Fxo cut
df=df[np.log10(df['LxB']/4.64e42) + 1/3*np.log10(df['Fxo']/0.1) < 0]

    #Lx-W12 cut
W12_bool = np.log10(df['LxB']) + 2.22 * (df['WISE1_w1'] - df['WISE1_w2']) - 43.78 > 0
remove_bool = (W12_bool) & (df['WISE1_w1snr']  > 2) & (df['WISE1_w2snr']  > 2)
df = df[~remove_bool]

    #valid r,gmag
df = df[df['rmag'].between(0,50)]
df = df[df['gmag'].between(0,50)]

    #remove QSOs
df = df[~(df['class']=='QSO')]

df = df[~(df['spectype_DESI']=='QSO')]

    #Outside galactic plane
df = df[np.abs(df['gal_b'])>15]

    #z < 2
df = df[df['z']<2]

print(df.shape[0])

    #Add cols
    
df['class_type'] = np.where(df['subClass']=='','ETG',np.where(df['subClass'].isin(['STARBURST','STARFORMING','STARBURST BROADLINE','STARFORMING BROADLINE']),'LTG',''))
df['gz_type'] = np.where(df['p_el']>0.5,'ETG',np.where(df['p_cs']>0.5,'LTG',''))
df['leg_gz_type'] = np.where(df['SFSM']>0.5,'ETG',np.where(df['SFFDF']>0.5,'LTG',''))
df['combined_zoo_type'] = np.where(df['gz_type']!='',df['gz_type'],df['leg_gz_type'])

df['LxH'] = flux_to_luminosity(df['FxH'], df['d'])
df['LxM'] = flux_to_luminosity(df['FxM'], df['d'])
df['LxS'] = flux_to_luminosity(df['FxS'], df['d'])

    #K-correction
    
def mag_to_maggie(mag,err):
    power = -mag/2.5
    maggies = 10**power
    sigma = (10**(err/2.5)-1)*maggies
    ivar = 1/(sigma**2)
    return maggies,ivar

def kcorr(redshift, responses, maggies, ivar):
    kc = kcorrect.kcorrect.Kcorrect(responses=responses)
    coeffs = kc.fit_coeffs(redshift=redshift, maggies=maggies, ivar=ivar)
    k = kc.kcorrect(redshift=redshift, coeffs=coeffs)
    absmag = kc.absmag(redshift=redshift, maggies=maggies, ivar=ivar, coeffs=coeffs)
    derived = kc.derived(redshift=redshift, coeffs=coeffs)
    return k,absmag,derived

def update_cols(mask_bool,ks,absmag,maggies,ivar,z,code,mstar):
    
    df['k_g'].mask(mask_bool,other = ks[:,-4],inplace = True)
    df['k_r'].mask(mask_bool,other = ks[:,-3],inplace = True)
    df['k_i'].mask(mask_bool,other = ks[:,-2],inplace = True)
    df['k_z'].mask(mask_bool,other = ks[:,-1],inplace = True)

    df['absmag_g'].mask(mask_bool,other = absmag[:,-4],inplace = True)
    df['absmag_r'].mask(mask_bool,other = absmag[:,-3],inplace = True)
    df['absmag_i'].mask(mask_bool,other = absmag[:,-2],inplace = True)
    df['absmag_z'].mask(mask_bool,other = absmag[:,-1],inplace = True)

    df['maggies_g'].mask(mask_bool, other = maggies[:,-4],inplace = True)
    df['maggies_r'].mask(mask_bool, other = maggies[:,-3],inplace = True)
    df['maggies_i'].mask(mask_bool, other = maggies[:,-2],inplace = True)
    df['maggies_z'].mask(mask_bool, other = maggies[:,-1],inplace = True)

    df['ivar_g'].mask(mask_bool, other = ivar[:,-4],inplace = True)
    df['ivar_r'].mask(mask_bool, other = ivar[:,-3],inplace = True)
    df['ivar_i'].mask(mask_bool, other = ivar[:,-2],inplace = True)
    df['ivar_z'].mask(mask_bool, other = ivar[:,-1],inplace = True)
    
    if ks.shape[1] == 5:
        df['k_u'].mask(mask_bool,other = ks[:,-5],inplace = True)
        df['absmag_u'].mask(mask_bool,other = absmag[:,-5],inplace = True)
        df['maggies_u'].mask(mask_bool, other = maggies[:,-5],inplace = True)
        df['ivar_u'].mask(mask_bool, other = ivar[:,-5],inplace = True)

    df['kcor_z'].mask(mask_bool, other = redshift,inplace = True)
    df['kcor_code'].mask(mask_bool, other = code,inplace = True)

    df['mstar'].mask(mask_bool, other = mstar,inplace = True)

    
df['k_u'] = np.full(df.shape[0],np.nan)
df['k_g'] = np.full(df.shape[0],np.nan)
df['k_r'] = np.full(df.shape[0],np.nan)
df['k_i'] = np.full(df.shape[0],np.nan)
df['k_z'] = np.full(df.shape[0],np.nan)

df['absmag_u'] = np.full(df.shape[0],np.nan)
df['absmag_g'] = np.full(df.shape[0],np.nan)
df['absmag_r'] = np.full(df.shape[0],np.nan)
df['absmag_i'] = np.full(df.shape[0],np.nan)
df['absmag_z'] = np.full(df.shape[0],np.nan)

df['maggies_u'] = np.full(df.shape[0],np.nan)
df['maggies_g'] = np.full(df.shape[0],np.nan)
df['maggies_r'] = np.full(df.shape[0],np.nan)
df['maggies_i'] = np.full(df.shape[0],np.nan)
df['maggies_z'] = np.full(df.shape[0],np.nan)

df['ivar_u'] = np.full(df.shape[0],np.nan)
df['ivar_g'] = np.full(df.shape[0],np.nan)
df['ivar_r'] = np.full(df.shape[0],np.nan)
df['ivar_i'] = np.full(df.shape[0],np.nan)
df['ivar_z'] = np.full(df.shape[0],np.nan)

df['kcor_z'] = np.full(df.shape[0],np.nan)
df['kcor_code'] = np.full(df.shape[0],'N/A')

df['absmag_j'] = np.full(df.shape[0],np.nan)
df['absmag_h'] = np.full(df.shape[0],np.nan)
df['absmag_k'] = np.full(df.shape[0],np.nan)

df['absmag_w1'] = np.full(df.shape[0],np.nan)
df['absmag_w2'] = np.full(df.shape[0],np.nan)
df['absmag_w3'] = np.full(df.shape[0],np.nan)

df['absmag_nuv'] = np.full(df.shape[0],np.nan)
df['absmag_fuv'] = np.full(df.shape[0],np.nan)

df['mstar'] = np.full(df.shape[0],np.nan)


#SDSS first, then DESI, then PS1

    #SDSS kcorrect
print('SDSS18')
    
umag = df['SDSS18_u']
gmag = df['SDSS18_g']
rmag = df['SDSS18_r']
imag = df['SDSS18_i']
zmag = df['SDSS18_z']

umag_err = df['SDSS18_err_u']
gmag_err = df['SDSS18_err_g']
rmag_err = df['SDSS18_err_r']
imag_err = df['SDSS18_err_i']
zmag_err = df['SDSS18_err_z']

responses = ['sdss_u0','sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0']
mag = np.array([umag,gmag,rmag,imag,zmag]).T
err = np.array([umag_err,gmag_err,rmag_err,imag_err,zmag_err]).T

    #galaxies with valid sdss mags
mask_bool_sdss = df['SDSS18_g'] > 0

mag = mag[mask_bool_sdss]
err = err[mask_bool_sdss]
redshift = (df['z'])[mask_bool_sdss]

maggies,ivar = sdss_asinh_to_maggies(mag,err)
maggies_ab,ivar_ab = sdss_ab_correct(maggies,ivar)
ks,absmag,derived = kcorr(redshift,responses,maggies_ab,ivar_ab)

update_cols(mask_bool_sdss, ks, absmag, maggies_ab, ivar_ab, redshift, 'SDSS18', derived['mremain'])

    #LEG kcorrect
print('LEG10')
    
gmag_leg = df['LEG10_g']
rmag_leg = df['LEG10_r']
imag_leg = df['LEG10_i']
zmag_leg = df['LEG10_z']

gmag_leg_err = df['LEG10_err_g']
rmag_leg_err = df['LEG10_err_r']
imag_leg_err = df['LEG10_err_i']
zmag_leg_err = df['LEG10_err_z']

responses = ['sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0']
mag = np.array([gmag_leg,rmag_leg,imag_leg,zmag_leg]).T
err = np.array([gmag_leg_err,rmag_leg_err,imag_leg_err,zmag_leg_err]).T

mag[np.isin(mag, [np.inf,-9,-9.9,-999,-9999,-99])] = -9
nan_bool = (~(mag<0).any(axis=1))
nan_bool_reduced = np.sum(mag>0, axis=1) > 2
mask_bool_leg_full = nan_bool & ~(mask_bool_sdss)
mask_bool_leg = (nan_bool_reduced) & ~(mask_bool_sdss)

mag = mag[mask_bool_leg]
err = err[mask_bool_leg]
redshift = (df['z'])[mask_bool_leg]

maggies,ivar = mag_to_maggie(mag,err)
ks,absmag,derived = kcorr(redshift,responses,maggies,ivar)

update_cols(mask_bool_leg, ks, absmag, maggies, ivar, redshift, 'LEG10', derived['mremain'])

    #PS1_kron kcorrect
print('PS1_Kron')
    
gmag_Kron = df['PS1_Kron_g']
rmag_Kron = df['PS1_Kron_r']
imag_Kron = df['PS1_Kron_i']
zmag_Kron = df['PS1_Kron_z']

gmag_Kron_err = df['PS1_err_Kron_g']
rmag_Kron_err = df['PS1_err_Kron_r']
imag_Kron_err = df['PS1_err_Kron_i']
zmag_Kron_err = df['PS1_err_Kron_z']

responses = ['sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0']
mag = np.array([gmag_Kron,rmag_Kron,imag_Kron,zmag_Kron]).T
err = np.array([gmag_Kron_err,rmag_Kron_err,imag_Kron_err,zmag_Kron_err]).T

mag[np.isin(mag, [np.inf,-9,-9.9,-999,-9999,-99])] = -9
err[err==0] = 0.01
nan_bool = (~(mag<0).any(axis=1))
nan_bool_reduced = np.sum(mag>0, axis=1) > 2
mask_bool_ps_kron_full = nan_bool & ~(mask_bool_sdss | mask_bool_leg_full)
mask_bool_ps_kron = nan_bool_reduced & ~(mask_bool_sdss | mask_bool_leg_full)

mag = mag[mask_bool_ps_kron]
err = err[mask_bool_ps_kron]
redshift = (df['z'])[mask_bool_ps_kron]

maggies,ivar = mag_to_maggie(mag,err)
ks,absmag,derived = kcorr(redshift,responses,maggies,ivar)

update_cols(mask_bool_ps_kron, ks, absmag, maggies, ivar, redshift, 'PS1_Kron', derived['mremain'])


    #PS1_AP kcorrect
print('PS1_AP')
    
gmag_AP = df['PS1_AP_g']
rmag_AP = df['PS1_AP_r']
imag_AP = df['PS1_AP_i']
zmag_AP = df['PS1_AP_z']   

gmag_AP_err = df['PS1_err_AP_g']
rmag_AP_err = df['PS1_err_AP_r']
imag_AP_err = df['PS1_err_AP_i']
zmag_AP_err = df['PS1_err_AP_z'] 

responses = ['sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0']
mag = np.array([gmag_AP,rmag_AP,imag_AP,zmag_AP]).T
err = np.array([gmag_AP_err,rmag_AP_err,imag_AP_err,zmag_AP_err]).T

mag[np.isin(mag, [np.inf,-9,-9.9,-999,-9999,-99])] = -9
nan_bool = (~(mag<0).any(axis=1))
nan_bool_reduced = np.sum(mag>0, axis=1) > 2
mask_bool_ps_ap = nan_bool_reduced & ~(mask_bool_sdss | mask_bool_leg_full | mask_bool_ps_kron_full)

mag = mag[mask_bool_ps_ap]
err = err[mask_bool_ps_ap]
redshift = (df['z'])[mask_bool_ps_ap]

maggies,ivar = mag_to_maggie(mag,err)
ks,absmag,derived = kcorr(redshift,responses,maggies,ivar)

update_cols(mask_bool_ps_ap, ks, absmag, maggies, ivar, redshift, 'PS1_AP', derived['mremain'])

    #----------------------------------------------------#



    #----------------------------------------------------#

columns_to_replace = ['absmag_u','absmag_g','absmag_r','absmag_i','absmag_z']

    #JHK kcorrect
    
mask_jhk = (df['2MASS_j'] > 0)  & (df['2MASS_h'] > 0) & (df['2MASS_k'] > 0)
    
jmag = df['2MASS_j']
hmag = df['2MASS_h']
kmag = df['2MASS_k']

jmag_err = df['2MASS_err_j']
hmag_err = df['2MASS_err_h']
kmag_err = df['2MASS_err_k']

responses = ['twomass_J','twomass_H','twomass_Ks']

mag = np.array([jmag,hmag,kmag]).T
err = np.array([jmag_err,hmag_err,kmag_err]).T

mag = mag[mask_jhk]
err = err[mask_jhk]
redshift = (df['z'])[mask_jhk]

maggies,ivar = mag_to_maggie(mag,err)
ks,absmag,derived = kcorr(redshift,responses,maggies,ivar)

df['absmag_j'].mask(mask_jhk,other = absmag[:,0], inplace = True)
df['absmag_h'].mask(mask_jhk,other = absmag[:,1], inplace = True)
df['absmag_k'].mask(mask_jhk,other = absmag[:,2], inplace = True)

    #WISE kcorrect
    
mask_wise = (df['WISE1_w1'] > 0) & (df['WISE1_w2'] > 0) & (df['WISE1_w3'] > 0)
    
w1 = df['WISE1_w1'] + 2.699
w2 = df['WISE1_w2'] + 3.339
w3 = df['WISE1_w3'] + 5.174

w1_err = np.zeros(w1.shape) + 0.1
w2_err = np.zeros(w2.shape) + 0.1
w3_err = np.zeros(w3.shape) + 0.1

responses = ['wise_w1','wise_w2','wise_w3']

mag = np.array([w1,w2,w3]).T
err = np.array([w1_err,w2_err,w3_err]).T

mag = mag[mask_wise]
err = err[mask_wise]
redshift = (df['z'])[mask_wise]

maggies,ivar = mag_to_maggie(mag,err)
ks,absmag,derived = kcorr(redshift,responses,maggies,ivar)

df['absmag_w1'].mask(mask_wise,other = absmag[:,0], inplace = True)
df['absmag_w2'].mask(mask_wise,other = absmag[:,1], inplace = True)
df['absmag_w3'].mask(mask_wise,other = absmag[:,2], inplace = True)
    
    #UV kcorrect
    
mask_uv = (df['nuv_mag'] > 0) & (df['fuv_mag'] > 0)
    
nuv_mag = df['nuv_mag']
fuv_mag = df['fuv_mag']

nuv_mag_err = df['nuv_magerr']
fuv_mag_err = df['fuv_magerr']

responses = ['galex_NUV','galex_FUV']

mag = np.array([nuv_mag,fuv_mag]).T
err = np.array([nuv_mag_err,fuv_mag_err]).T

mag = mag[mask_uv]
err = err[mask_uv]
redshift = (df['z'])[mask_uv]

maggies,ivar = mag_to_maggie(mag,err)
ks,absmag,derived = kcorr(redshift,responses,maggies,ivar)

df['absmag_nuv'].mask(mask_uv,other = absmag[:,0], inplace = True)
df['absmag_fuv'].mask(mask_uv,other = absmag[:,1], inplace = True)

df = df.replace([-9,-9.9,-999,-9999,-99,np.inf,-np.inf],np.nan)   

df['absmag_u'] = np.where(df['absmag_u']<-30, np.nan, df['absmag_u'])
df['absmag_g'] = np.where(df['absmag_g']<-30, np.nan, df['absmag_g'])
df['absmag_r'] = np.where(df['absmag_r']<-30, np.nan, df['absmag_r'])
df['absmag_i'] = np.where(df['absmag_i']<-30, np.nan, df['absmag_i'])
df['absmag_z'] = np.where(df['absmag_z']<-30, np.nan, df['absmag_z'])

df['hard_hm'] = np.where(df['FxH_hilim'].isnull() | df['FxM_hilim'].isnull(),np.nan,df['hard_hm'])
df['hard_hs'] = np.where(df['FxH_hilim'].isnull() | df['FxS_hilim'].isnull(),np.nan,df['hard_hs'])
df['hard_ms'] = np.where(df['FxM_hilim'].isnull() | df['FxS_hilim'].isnull(),np.nan,df['hard_ms'])

df['ug'] = df['SDSS18_u'] - df['gmag']
df['gr'] = df['gmag'] - df['rmag']
df['ri'] = df['rmag'] - df['imag']
df['iz'] = df['imag'] - df['zmag']
df['W12'] = df['WISE1_w1'] - df['WISE1_w2']
df['W23'] = df['WISE1_w2'] - df['WISE1_w3']

df['abs_ug'] = df['absmag_u'] - df['absmag_g']
df['abs_gr'] = df['absmag_g'] - df['absmag_r']
df['abs_ri'] = df['absmag_r'] - df['absmag_i']
df['abs_iz'] = df['absmag_i'] - df['absmag_z']
df['abs_W12'] = df['absmag_w1'] - df['absmag_w2']
df['abs_W23'] = df['absmag_w2'] - df['absmag_w3']

for sample in range(1,4):
    df[f'train_samp{sample}'] = np.full(df.shape[0],np.nan)
    for feature_set in range(1,13):
        df[f'prob_ts{sample}fs{feature_set}'] = np.full(df.shape[0],np.nan)        

    #Write table

table_name = 'out'
table = Table.from_pandas(df)
table.write(f'{table_name}.fits', format='fits', overwrite=True)