import pandas as pd

from astropy.table import Table
from astropy.io import fits

from astropy.coordinates import SkyCoord
from astropy import units as u

file_name = 'out'
with fits.open(f'{file_name}.fits') as hdu:
    galaxy_df = Table(hdu[1].data).to_pandas()
    
file_name = 'gz2_hart16'
with fits.open(f'{file_name}.fits') as hdu:
    gz_df = Table(hdu[1].data).to_pandas() 
gz_df = gz_df.rename(columns={'dr7objid':'objid'})
    
mapping_df = pd.read_csv('gz2_filename_mapping.csv') 
    
all_features = ['hard_hm','hard_hs','hard_ms','Fxo','mstar',
                'FxB','FxH','FxM','FxS',
                'LxB','LxH','LxM','LxS',
                'gmag','rmag','imag','zmag','WISE1_w1','WISE1_w2','WISE1_w3',
                'absmag_g','absmag_r','absmag_i','absmag_z','absmag_w1', 'absmag_w2', 'absmag_w3',
                'gr','ri','iz','W12','W23',
                'SDSS18_u','2MASS_j','2MASS_h','2MASS_k',
                'absmag_u','absmag_j','absmag_h','absmag_k',
                'ug']
    
merged_df = mapping_df.merge(gz_df,on='objid')

coords1 = SkyCoord(merged_df['ra'], merged_df['dec'], unit='deg')
coords2 = SkyCoord(galaxy_df['CSC21_ra'], galaxy_df['CSC21_dec'], unit='deg')

max_sep = 2 * u.arcsec

galaxy_idx, merged_idx, sep2d, _ = coords1.search_around_sky(coords2, seplimit=max_sep)

crossmatch_df = pd.DataFrame({
    'CSC_ID': galaxy_df.iloc[galaxy_idx]['CSCID'].values,
    'CSC_ra': galaxy_df.iloc[galaxy_idx]['CSC21_ra'].values,
    'CSC_dec': galaxy_df.iloc[galaxy_idx]['CSC21_dec'].values,
    'dr7_ID': merged_df.iloc[merged_idx]['objid'].values,
    'ra': merged_df.iloc[merged_idx]['ra'].values,
    'dec': merged_df.iloc[merged_idx]['dec'].values,
    'asset_id' : merged_df.iloc[merged_idx]['asset_id'].values,
    'gz2_class' : merged_df.iloc[merged_idx]['gz2_class'].values,
    
    'separation (arcsec)': sep2d.to(u.arcsec).value
})

for feature in all_features:
    crossmatch_df[feature] = galaxy_df.iloc[galaxy_idx][feature].values
    
table = Table.from_pandas(crossmatch_df)
table.write('galaxies_for_contrastive_learning.fits', format='fits', overwrite=True)