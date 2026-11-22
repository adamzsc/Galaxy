import os
import numpy as np
import pandas as pd
import kcorrect
from kcorrect.utils import sdss_asinh_to_maggies, sdss_ab_correct
from astropy.table import Table
from astropy.io import fits

def flux_to_luminosity(F, d):
    """Converts flux to luminosity given distance d."""
    return F * 4 * np.pi * (d * 3.086e24)**2  

def mag_to_maggie(mag, err):
    """Converts apparent magnitudes and errors to maggies and inverse variance."""
    power = -mag / 2.5
    maggies = 10**power
    sigma = (10**(err / 2.5) - 1) * maggies
    ivar = 1 / (sigma**2)
    return maggies, ivar

def kcorr(redshift, responses, maggies, ivar):
    """Runs kcorrect fitting and returns k-corrections, absolute magnitudes, and derived properties."""
    kc = kcorrect.kcorrect.Kcorrect(responses=responses)
    coeffs = kc.fit_coeffs(redshift=redshift, maggies=maggies, ivar=ivar)
    k = kc.kcorrect(redshift=redshift, coeffs=coeffs)
    absmag = kc.absmag(redshift=redshift, maggies=maggies, ivar=ivar, coeffs=coeffs)
    derived = kc.derived(redshift=redshift, coeffs=coeffs)
    return k, absmag, derived

def update_cols(df, mask_bool, ks, absmag, maggies, ivar, z, code, mstar):
    """Updates dataframe columns safely using a mask."""
    df.loc[mask_bool, 'k_g'] = ks[:, -4]
    df.loc[mask_bool, 'k_r'] = ks[:, -3]
    df.loc[mask_bool, 'k_i'] = ks[:, -2]
    df.loc[mask_bool, 'k_z'] = ks[:, -1]

    df.loc[mask_bool, 'absmag_g'] = absmag[:, -4]
    df.loc[mask_bool, 'absmag_r'] = absmag[:, -3]
    df.loc[mask_bool, 'absmag_i'] = absmag[:, -2]
    df.loc[mask_bool, 'absmag_z'] = absmag[:, -1]

    df.loc[mask_bool, 'maggies_g'] = maggies[:, -4]
    df.loc[mask_bool, 'maggies_r'] = maggies[:, -3]
    df.loc[mask_bool, 'maggies_i'] = maggies[:, -2]
    df.loc[mask_bool, 'maggies_z'] = maggies[:, -1]

    df.loc[mask_bool, 'ivar_g'] = ivar[:, -4]
    df.loc[mask_bool, 'ivar_r'] = ivar[:, -3]
    df.loc[mask_bool, 'ivar_i'] = ivar[:, -2]
    df.loc[mask_bool, 'ivar_z'] = ivar[:, -1]
    
    if ks.shape[1] == 5:
        df.loc[mask_bool, 'k_u'] = ks[:, -5]
        df.loc[mask_bool, 'absmag_u'] = absmag[:, -5]
        df.loc[mask_bool, 'maggies_u'] = maggies[:, -5]
        df.loc[mask_bool, 'ivar_u'] = ivar[:, -5]

    df.loc[mask_bool, 'kcor_z'] = z
    df.loc[mask_bool, 'kcor_code'] = code
    df.loc[mask_bool, 'mstar'] = mstar
    return df

def run_kcorrection(input_dir: str, output_dir: str):
    """Main function to execute the full K-correction and photometry pipeline."""
    
    input_fits_path = os.path.join(input_dir, "master_100K.fits")
    output_fits_path = os.path.join(output_dir, "out_kcor.fits")
    
    print(f"Loading data from {input_fits_path}...")
    
    with fits.open(input_fits_path) as hdu:
        df = Table(hdu[1].data).to_pandas()

    # Initial filtering
    df = df[np.abs(df['gal_b']) > 15]
    df = df[df['z'] < 2]
    print(f"Rows after filtering (|gal_b| > 15, z < 2): {df.shape[0]}")

    df[['FxH','FxM','FxS']] = df[['FxH','FxM','FxS']].replace([-9, -9.9, -999, -9999, -99, np.inf, -np.inf], np.nan) 

    # Add luminosity columns
    df['LxH'] = flux_to_luminosity(df['FxH'], df['d'])
    df['LxM'] = flux_to_luminosity(df['FxM'], df['d'])
    df['LxS'] = flux_to_luminosity(df['FxS'], df['d'])
    
    # Initialize empty columns
    for band in ['u', 'g', 'r', 'i', 'z']:
        df[f'k_{band}'] = np.nan
        df[f'absmag_{band}'] = np.nan
        df[f'maggies_{band}'] = np.nan
        df[f'ivar_{band}'] = np.nan

    df['kcor_z'] = np.nan
    df['kcor_code'] = 'N/A'

    for band in ['j', 'h', 'k', 'w1', 'w2', 'w3', 'nuv', 'fuv']:
        df[f'absmag_{band}'] = np.nan

    df['mstar'] = np.nan

    # 1. SDSS K-correct
    print('Processing SDSS18...')
    mask_bool_sdss = df['SDSS18_g'] > 0
    if mask_bool_sdss.sum() > 0:
        mag = np.array([df['SDSS18_u'], df['SDSS18_g'], df['SDSS18_r'], df['SDSS18_i'], df['SDSS18_z']]).T[mask_bool_sdss]
        err = np.array([df['SDSS18_err_u'], df['SDSS18_err_g'], df['SDSS18_err_r'], df['SDSS18_err_i'], df['SDSS18_err_z']]).T[mask_bool_sdss]
        redshift = df['z'][mask_bool_sdss]

        maggies, ivar = sdss_asinh_to_maggies(mag, err)
        maggies_ab, ivar_ab = sdss_ab_correct(maggies, ivar)
        ks, absmag, derived = kcorr(redshift, ['sdss_u0','sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0'], maggies_ab, ivar_ab)
        df = update_cols(df, mask_bool_sdss, ks, absmag, maggies_ab, ivar_ab, redshift, 'SDSS18', derived['mremain'])

    # 2. LEG K-correct
    print('Processing LEG10...')
    mag_leg = np.array([df['LEG10_g'], df['LEG10_r'], df['LEG10_i'], df['LEG10_z']]).T
    err_leg = np.array([df['LEG10_err_g'], df['LEG10_err_r'], df['LEG10_err_i'], df['LEG10_err_z']]).T
    mag_leg[np.isin(mag_leg, [np.inf, -9, -9.9, -999, -9999, -99])] = -9
    nan_bool_leg_full = (~(mag_leg < 0).any(axis=1))
    mask_bool_leg = (np.sum(mag_leg > 0, axis=1) > 2) & (~mask_bool_sdss)

    if mask_bool_leg.sum() > 0:
        maggies, ivar = mag_to_maggie(mag_leg[mask_bool_leg], err_leg[mask_bool_leg])
        redshift = df['z'][mask_bool_leg]
        ks, absmag, derived = kcorr(redshift, ['sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0'], maggies, ivar)
        df = update_cols(df, mask_bool_leg, ks, absmag, maggies, ivar, redshift, 'LEG10', derived['mremain'])

    # 3. PS1_Kron K-correct
    print('Processing PS1_Kron...')
    mag_kron = np.array([df['PS1_Kron_g'], df['PS1_Kron_r'], df['PS1_Kron_i'], df['PS1_Kron_z']]).T
    err_kron = np.array([df['PS1_err_Kron_g'], df['PS1_err_Kron_r'], df['PS1_err_Kron_i'], df['PS1_err_Kron_z']]).T
    mag_kron[np.isin(mag_kron, [np.inf, -9, -9.9, -999, -9999, -99])] = -9
    err_kron[err_kron == 0] = 0.01
    nan_bool_ps_kron_full = (~(mag_kron < 0).any(axis=1)) & (~mask_bool_sdss & ~(nan_bool_leg_full & ~mask_bool_sdss))
    mask_bool_ps_kron = (np.sum(mag_kron > 0, axis=1) > 2) & (~(mask_bool_sdss | (nan_bool_leg_full & ~mask_bool_sdss)))

    if mask_bool_ps_kron.sum() > 0:
        maggies, ivar = mag_to_maggie(mag_kron[mask_bool_ps_kron], err_kron[mask_bool_ps_kron])
        redshift = df['z'][mask_bool_ps_kron]
        ks, absmag, derived = kcorr(redshift, ['sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0'], maggies, ivar)
        df = update_cols(df, mask_bool_ps_kron, ks, absmag, maggies, ivar, redshift, 'PS1_Kron', derived['mremain'])

    # 4. PS1_AP K-correct
    print('Processing PS1_AP...')
    mag_ap = np.array([df['PS1_AP_g'], df['PS1_AP_r'], df['PS1_AP_i'], df['PS1_AP_z']]).T
    err_ap = np.array([df['PS1_err_AP_g'], df['PS1_err_AP_r'], df['PS1_err_AP_i'], df['PS1_err_AP_z']]).T
    mag_ap[np.isin(mag_ap, [np.inf, -9, -9.9, -999, -9999, -99])] = -9
    mask_bool_ps_ap = (np.sum(mag_ap > 0, axis=1) > 2) & (~(mask_bool_sdss | (nan_bool_leg_full & ~mask_bool_sdss) | nan_bool_ps_kron_full))

    if mask_bool_ps_ap.sum() > 0:
        maggies, ivar = mag_to_maggie(mag_ap[mask_bool_ps_ap], err_ap[mask_bool_ps_ap])
        redshift = df['z'][mask_bool_ps_ap]
        ks, absmag, derived = kcorr(redshift, ['sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0'], maggies, ivar)
        df = update_cols(df, mask_bool_ps_ap, ks, absmag, maggies, ivar, redshift, 'PS1_AP', derived['mremain'])

    # 5. 2MASS K-correct
    print('Processing 2MASS...')
    mask_jhk = (df['2MASS_j'] > 0) & (df['2MASS_h'] > 0) & (df['2MASS_k'] > 0)
    if mask_jhk.sum() > 0:
        mag = np.array([df['2MASS_j'], df['2MASS_h'], df['2MASS_k']]).T[mask_jhk]
        err = np.array([df['2MASS_err_j'], df['2MASS_err_h'], df['2MASS_err_k']]).T[mask_jhk]
        redshift = df['z'][mask_jhk]
        maggies, ivar = mag_to_maggie(mag, err)
        _, absmag, _ = kcorr(redshift, ['twomass_J','twomass_H','twomass_Ks'], maggies, ivar)
        df.loc[mask_jhk, 'absmag_j'] = absmag[:, 0]
        df.loc[mask_jhk, 'absmag_h'] = absmag[:, 1]
        df.loc[mask_jhk, 'absmag_k'] = absmag[:, 2]

    # 6. WISE K-correct
    print('Processing WISE...')
    mask_wise = (df['WISE1_w1'] > 0) & (df['WISE1_w2'] > 0) & (df['WISE1_w3'] > 0)
    if mask_wise.sum() > 0:
        w1 = df['WISE1_w1'][mask_wise] + 2.699
        w2 = df['WISE1_w2'][mask_wise] + 3.339
        w3 = df['WISE1_w3'][mask_wise] + 5.174
        mag = np.array([w1, w2, w3]).T
        err = np.full(mag.shape, 0.1)
        redshift = df['z'][mask_wise]
        maggies, ivar = mag_to_maggie(mag, err)
        _, absmag, _ = kcorr(redshift, ['wise_w1','wise_w2','wise_w3'], maggies, ivar)
        df.loc[mask_wise, 'absmag_w1'] = absmag[:, 0]
        df.loc[mask_wise, 'absmag_w2'] = absmag[:, 1]
        df.loc[mask_wise, 'absmag_w3'] = absmag[:, 2]

    # 7. GALEX UV K-correct
    print('Processing GALEX UV...')
    mask_uv = (df['nuv_mag'] > 0) & (df['fuv_mag'] > 0)
    if mask_uv.sum() > 0:
        mag = np.array([df['nuv_mag'], df['fuv_mag']]).T[mask_uv]
        err = np.array([df['nuv_magerr'], df['fuv_magerr']]).T[mask_uv]
        redshift = df['z'][mask_uv]
        maggies, ivar = mag_to_maggie(mag, err)
        _, absmag, _ = kcorr(redshift, ['galex_NUV','galex_FUV'], maggies, ivar)
        df.loc[mask_uv, 'absmag_nuv'] = absmag[:, 0]
        df.loc[mask_uv, 'absmag_fuv'] = absmag[:, 1]

    # Clean up flags and compute colors
    df = df.replace([-9, -9.9, -999, -9999, -99, np.inf, -np.inf], np.nan)   
    for band in ['u', 'g', 'r', 'i', 'z']:
        df[f'absmag_{band}'] = np.where(df[f'absmag_{band}'] < -30, np.nan, df[f'absmag_{band}'])

    df['ug'] = df['SDSS18_u'] - df['SDSS18_g']
    df['gr'] = df['SDSS18_g'] - df['SDSS18_r']
    df['ri'] = df['SDSS18_r'] - df['SDSS18_i']
    df['iz'] = df['SDSS18_i'] - df['SDSS18_z']
    df['W12'] = df['WISE1_w1'] - df['WISE1_w2']
    df['W23'] = df['WISE1_w2'] - df['WISE1_w3']

    df['abs_ug'] = df['absmag_u'] - df['absmag_g']
    df['abs_gr'] = df['absmag_g'] - df['absmag_r']
    df['abs_ri'] = df['absmag_r'] - df['absmag_i']
    df['abs_iz'] = df['absmag_i'] - df['absmag_z']
    df['abs_W12'] = df['absmag_w1'] - df['absmag_w2']
    df['abs_W23'] = df['absmag_w2'] - df['absmag_w3']

    # Write output table    
    print(f"Saving processed table to {output_fits_path}...")
    table = Table.from_pandas(df)
    table.write(output_fits_path, format='fits', overwrite=True)
    print("K-correction pipeline completed successfully!")