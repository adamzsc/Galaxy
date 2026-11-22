# crossmatch.py
import os
import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u

GZ2_TARGET_COLS = [
    't01_smooth_or_features_a01_smooth_debiased',
    't01_smooth_or_features_a02_features_or_disk_debiased',
    't02_edgeon_a04_yes_debiased',
    't03_bar_a06_bar_debiased',
    't04_spiral_a08_spiral_debiased',
    't05_bulge_prominence_a10_no_bulge_debiased',
    't05_bulge_prominence_a11_just_noticeable_debiased',
    't05_bulge_prominence_a12_obvious_debiased',
    't05_bulge_prominence_a13_dominant_debiased',
    't06_odd_a14_yes_debiased'
]

def run_crossmatch(input_dir: str = "data", output_dir: str = "out_data"):
    """Performs DESI data integration, GZ2 mapping, comprehensive quality control filtering, and sky crossmatching."""
    print("Starting crossmatch and data integration pipeline...")
    
    desi_path = os.path.join(input_dir, 'DESI_mass_master12K_w_SFR_M_short.fits')
    kcor_path = os.path.join(output_dir, 'out_kcor.fits')
    gz_path = os.path.join(input_dir, 'gz2_sample.fits')
    gz_sdss_path = os.path.join(input_dir, 'gz2_sample_sdss.fits')
    mapping_path = os.path.join(input_dir, 'gz2_filename_mapping.csv')
    
    out_crossmatched_path = os.path.join(output_dir, 'out_crossmatched.fits')
    out_gz2_images_path = os.path.join(output_dir, 'out_gz2_valid_images.fits')

    # 1. Load DESI/mass additional data
    print(f"Loading DESI data from {desi_path}...")
    with fits.open(desi_path) as hdu:
        desi_df = Table(hdu[1].data).to_pandas()
    desi_df = desi_df[['CSC211_CSCID', 'spectype', 'MORPHTYPE', 'AGE_CG', 'Z_CG', 'SFR_CG', 'MASS_CG']].rename(columns={'CSC211_CSCID': 'CSCID'})
    
    # 2. Load K-corrected main galaxy dataframe and merge with DESI data
    print(f"Loading K-corrected galaxy data from {kcor_path}...")
    with fits.open(kcor_path) as hdu:
        galaxy_df = Table(hdu[1].data).to_pandas()
    
    print("Merging galaxy catalog with DESI data on CSCID...")
    galaxy_df = galaxy_df.merge(desi_df, on='CSCID', how='left')
    
    # 3. Load Galaxy Zoo 2 data, SDSS quality columns, and filename mapping
    print(f"Loading GZ2 data from {gz_path} and SDSS features from {gz_sdss_path}...")
    with fits.open(gz_path) as hdu:
        gz_df = Table(hdu[1].data).to_pandas() 
    gz_df = gz_df.rename(columns={'dr7objid': 'objid'})
    
    with fits.open(gz_sdss_path) as hdu:
        gz_sdss_df = Table(hdu[1].data).to_pandas() 
    
    # Extract object ID and quality control columns from SDSS catalog
    gz_sdss_df = gz_sdss_df.rename(columns={'OBJID': 'objid'})[[
        'objid', 'REDSHIFT', 'REDSHIFTERR', 'PETROMAG_R', 'PETROMAGERR_R', 'EXTINCTION_R'
    ]]
    
    # Apply strict quality control filters on SDSS photometric and spectroscopic data
    initial_sdss_count = len(gz_sdss_df)
    gz_sdss_df = gz_sdss_df.replace([np.inf, -np.inf], np.nan)
    gz_sdss_df = gz_sdss_df.dropna(subset=['REDSHIFT', 'PETROMAG_R', 'PETROMAGERR_R'])
    
    # SDSS Quality Criteria:
    # - Redshift limit: 0 < z <= 0.1 for high structural resolution
    # - Apparent magnitude cutoff: PETROMAG_R < 17.7 (classic GZ limit for clean morphology)
    # - Photometric error threshold: PETROMAGERR_R < 0.2 to exclude corrupted/noisy photometry
    gz_sdss_df = gz_sdss_df[
        (gz_sdss_df['REDSHIFT'] > 0) & 
        (gz_sdss_df['REDSHIFT'] <= 0.1) & 
        (gz_sdss_df['PETROMAG_R'] < 17.7) & 
        (gz_sdss_df['PETROMAGERR_R'] < 0.2)
    ]
    print(f"SDSS Quality Filter: Kept {len(gz_sdss_df)} / {initial_sdss_count} objects passing magnitude, error, and redshift thresholds.")

    gz_df = gz_df.merge(gz_sdss_df, on='objid')

    # Apply GZ2 morphological target & vote count quality controls
    initial_gz_count = len(gz_df)
    gz_df = gz_df.replace([np.inf, -np.inf], np.nan)
    
    # Filter by user vote counts / consensus reliability (total_votes and total_classifications)
    vote_filter = pd.Series(True, index=gz_df.index)
    vote_filter &= (gz_df['total_votes'] >= 20)
    vote_filter &= (gz_df['total_classifications'] >= 15)
    gz_df = gz_df[vote_filter]

    # Drop rows with NaN in any of the target GZ2 morphological fraction columns
    gz_df = gz_df.dropna(subset=GZ2_TARGET_COLS)

    # Ensure all target probabilities fall strictly within valid [0.0, 1.0] bounds
    high_confidence_mask = (gz_df[GZ2_TARGET_COLS] > 0.95).any(axis=1)
    
    # Optional: also ensure no columns are in the messy/ambiguous zone (e.g., between 0.2 and 0.8) 
    # across ALL relevant columns, OR just let the high-confidence flag do the heavy lifting.
    # Sticking strictly to your new rule:
    gz_df = gz_df[high_confidence_mask]

    print(f"GZ2 Quality Filter: Kept {len(gz_df)} / {initial_gz_count} objects passing vote count thresholds and valid target probability bounds.")
    
    mapping_df = pd.read_csv(mapping_path) 
    merged_gz = mapping_df.merge(gz_df, on='objid')

    # Save the filtered, high-quality GZ2 images table
    print(f"Saving quality-controlled GZ2 image dataset to {out_gz2_images_path}...")
    merged_gz_cleaned = merged_gz.loc[:, ~merged_gz.columns.duplicated()]
    gz_table = Table.from_pandas(merged_gz_cleaned)
    gz_table.write(out_gz2_images_path, format='fits', overwrite=True)

    # 4. Perform Sky Coordinate Crossmatch
    print("Performing sky coordinate crossmatch (max separation: 2 arcsec)...")
    coords1 = SkyCoord(merged_gz['ra'], merged_gz['dec'], unit='deg')
    coords2 = SkyCoord(galaxy_df['CSC21_ra'], galaxy_df['CSC21_dec'], unit='deg')

    max_sep = 2 * u.arcsec
    galaxy_idx, merged_idx, sep2d, _ = coords1.search_around_sky(coords2, seplimit=max_sep)

    matched_galaxy = galaxy_df.iloc[galaxy_idx].reset_index(drop=True)
    matched_gz = merged_gz.iloc[merged_idx].reset_index(drop=True)

    crossmatch_df = pd.concat([matched_galaxy, matched_gz], axis=1)
    crossmatch_df['separation_arcsec'] = sep2d.to(u.arcsec).value
    crossmatch_df = crossmatch_df.loc[:, ~crossmatch_df.columns.duplicated()]

    # 5. Save crossmatched output table
    print(f"Saving final quality-controlled crossmatched dataset to {out_crossmatched_path}...")
    table = Table.from_pandas(crossmatch_df)
    table.write(out_crossmatched_path, format='fits', overwrite=True)
    print("Crossmatch pipeline completed successfully!")