"""
This script fills in NA counties in sample level data with most likely boundary from the CWS boundary dataset
"""

# Load Packages
import pandas as pd
import numpy as np
import geopandas as gpd

from Processing_Functions import clean_county, IOC_CHEMICALS, VOC_CHEMICALS, SOC_CHEMICALS

def sort_by_prop(df):
    """
    Aggregate counties, FIPS, and proportions as lists and sort within each pwsid
    """
    df_sorted = df.sort_values("prop", ascending=False)
    return {
        "counties": list(df_sorted["NAME"]),
        "fips": list(df_sorted["FIPS"]),  # Add FIPS
        "props": list(df_sorted["prop"])
    }

def read_data():
    """Reads in necessary data"""
    
    # Public Water System lead and copper samples
    samples = pd.read_parquet(
        "/projects/eel/echo-notify/use_data/consolidated_data/final_all_states_all_years.parquet"
    )
    
    # Community Water System Boundaries
    gdf = gpd.read_file(
        "/projects/eel/echo-notify/raw_data/mapping_data/CWS_Boundaries/CWS_1_2.gpkg"
    )

    # Spatial file for all US counties
    county = gpd.read_file(
        "/projects/eel/echo-notify/raw_data/mapping_data/2018_US_county_shp_files/cb_2018_us_county_500k.shp"
    )
    county["FIPS"] = county["STATEFP"] + county["COUNTYFP"]
    
    return samples, gdf, county

def find_counties_for_pws(gpkg, counties, drop_close_calls=True):
    """
    Finds the county each CWS is most likely to serve
    """
    # Ensure same CRS
    if counties.crs != gpkg.crs:
        counties = counties.to_crs(gpkg.crs)
    
    # Project to equal-area projection (Albers Equal Area for US)
    gpkg_projected = gpkg.to_crs("EPSG:5070")  # NAD83 / Conus Albers
    counties_projected = counties.to_crs("EPSG:5070")
        
    # Perform spatial overlay (intersection)
    intersections = gpd.overlay(gpkg_projected, counties_projected, how="intersection")

    # Now area calculations are in square meters (accurate)
    intersections["intersect_area"] = intersections.geometry.area

    # Total service area by pwsid
    total_area = intersections.groupby("PWSID")["intersect_area"].sum().rename("total_area")

    # Merge total back in
    intersections = intersections.merge(total_area, on="PWSID")

    # Compute proportion of each county in that pwsid
    intersections["prop"] = intersections["intersect_area"] / intersections["total_area"]

    collapsed = (
        intersections.groupby("PWSID", group_keys=False)
        .apply(sort_by_prop, include_groups=False)
        .apply(pd.Series)
        .reset_index()
    )

    # Figure out max number of counties per PWS
    max_counties = collapsed["counties"].apply(len).max()

    for i in range(max_counties):
        collapsed[f"county_{i+1}"] = collapsed["counties"].apply(
            lambda x: x[i] if len(x) > i else None
        )
        collapsed[f"fips_{i+1}"] = collapsed["fips"].apply(  # Add FIPS columns
            lambda x: x[i] if len(x) > i else None
        )
        collapsed[f"county_{i+1}_prop"] = collapsed["props"].apply(
            lambda x: x[i] if len(x) > i else None
        )

    # Drop the list columns
    df = collapsed.drop(columns=["counties", "fips", "props"])  # Drop fips too

    # Identify the county, fips, and proportion columns
    county_cols = [col for col in df.columns if col.startswith('county_') and not col.endswith('_prop')]
    fips_cols = [col for col in df.columns if col.startswith('fips_')]
    prop_cols = [f"county_{i+1}_prop" for i in range(max_counties)]
    
    def sort_counties(row):
        """Pair each county with its FIPS and proportion"""
        triplets = []
        for c_col, f_col, p_col in zip(county_cols, fips_cols, prop_cols):
            county = row[c_col]
            fips = row[f_col]
            prop = row[p_col]
            if pd.notna(county) and pd.notna(prop):
                triplets.append((county, fips, prop))

        # Sort by proportion descending
        triplets.sort(key=lambda x: x[2], reverse=True)

        # Refill the row with sorted values
        for i, (county, fips, prop) in enumerate(triplets, start=1):
            row[f'county_{i}'] = county
            row[f'fips_{i}'] = fips
            row[f'county_{i}_prop'] = prop

        # Clear out leftover columns
        for j in range(len(triplets) + 1, len(county_cols) + 1):
            row[f'county_{j}'] = pd.NA
            row[f'fips_{j}'] = pd.NA
            row[f'county_{j}_prop'] = pd.NA

        return row

    # Apply row-wise
    use_df = df.apply(sort_counties, axis=1)
    
    if drop_close_calls:
        use_df = use_df[(use_df['county_2_prop'] < 0.4) | (use_df['county_2_prop'].isna())]

    return use_df


def group_analyte(analyte):
    """Group analytes for conciseness"""
    if analyte in (SOC_CHEMICALS):
        analyte = "SOC"
    elif analyte in (VOC_CHEMICALS):
        analyte = "VOC"
    elif analyte in (IOC_CHEMICALS):
        analyte = "IOC"
    # elif analyte in DROP:
    #     analyte = np.nan

    return analyte


def fill_samples_counties(data=None):
    """
    Fills NA counties in sample data with counties from CWS boundaries and 2018 Census
    """
    samples, gpkg, counties = read_data()
    if data is not None:
        samples = data
        
    # Create sample_month column and better mg/L units
    samples["sample_month"] = (
        pd.to_datetime(samples["sample_date"]).dt.to_period("M").dt.to_timestamp()
    )
    samples["concentration (mg/L)"] = samples["concentration (g/L)"] * 1000
    
    # Group analytes for conciseness
    samples["analytename"] = samples["analytename"].apply(group_analyte)
    samples = samples.dropna(subset="analytename")
        
    # Add counties based on boundaries
    use_df = find_counties_for_pws(gpkg, counties)
    
    # Merge new counties and FIPS
    samples = samples.merge(
        use_df[['PWSID', 'county_1', 'fips_1']],
        left_on='pwsid',
        right_on='PWSID',
        how='left'
    )

    # Fill NA with new counties
    samples['county'] = samples['county'].fillna(samples['county_1'])
    
    # Create or fill FIPS column
    if 'FIPS' not in samples.columns:
        samples['FIPS'] = samples['fips_1']  # Create new column
    else:
        samples['FIPS'] = samples['FIPS'].fillna(samples['fips_1'])  # Fill existing

    samples = samples.drop(columns=['PWSID', 'county_1', 'fips_1'])
    
    # Standardize/clean county names
    samples["county"] = samples["county"].apply(clean_county)

    # Save as a new parquet file
    samples.to_parquet(
        "/projects/eel/echo-notify/tsegal5/code/chem/tony_thesis/samples_with_counties.parquet",
        index=False
    )
    
    return samples
    
if __name__ == "__main__":
    samples = fill_samples_counties()
    