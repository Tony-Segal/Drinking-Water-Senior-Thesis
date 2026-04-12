import pandas as pd
from sklearn.preprocessing import StandardScaler


from Processing_Functions import *
from fill_counties import *

def pre_process(cleaned_samples=None, filter_for = None, add_charac = True):
    """
    Runs data cleaning workflow by calling on functions from Processing_Functions.py
    Begins from raw samples by filling missing counties, pivoting to get analytes as columns, 
    and adding demographics and drought data. Final steps create a balanced panel,
    winsorize and standardize the data (mean 0, std 1), and save the cleaned data to 'data' folder.
    """

    # Add counties if no cleaned data provided
    if cleaned_samples is None:
        cleaned_samples = fill_samples_counties()

    cleaned_samples["sample_date"] = pd.to_datetime(cleaned_samples["sample_date"])

    if add_charac:
        cleaned_samples = add_characteristics(cleaned_samples)
            # Encode the categorical columns
        cleaned_samples["Owner Type"] = cleaned_samples["Owner Type"].map({'Gov': 0, 'Prv': 1})
        cleaned_samples["Outstanding Performer"] = cleaned_samples["Outstanding Performer"].map({'Y': 1, 'N': 0}).fillna(0)

    # Convert FIPS to int, handling NaN values
    cleaned_samples["FIPS"] = cleaned_samples["FIPS"].apply(clean_fips)
    
    # Fuzzy match US county data for additional FIPS for better merging
    cleaned_samples = fuzzy_match_fips(cleaned_samples)
    print(f"Counties: {len(cleaned_samples[['state', 'county']].drop_duplicates())}")
    print(f"FIPS after fuzzy matching: {cleaned_samples['FIPS'].nunique()}")

    # Save FIPS -> state/county mapping before pivoting (pivot drops these columns)
    fips_to_county = cleaned_samples[['FIPS', 'state', 'county']].drop_duplicates('FIPS')

    # Pivot to get columns for each analyte and analyte_winsorized
    pivoted = cleaned_samples.pivot_table(
        index=["FIPS", "sample_year", "gw_sw_code"],
        columns=["analytename"],
        values='concentration (mg/L)',
        aggfunc="mean",
    ).reset_index()

    # Re-attach state/county lost during pivot
    pivoted = pivoted.merge(fips_to_county, on='FIPS', how='left')

    if filter_for == "GW":
        pivoted = pivoted[pivoted["gw_sw_code"] == "GW"]
    elif filter_for == "SW":
        pivoted = pivoted[pivoted["gw_sw_code"] == "SW"]

    if add_charac:
        # Add PWS characteristics separately with their own aggregations
        other_cols = cleaned_samples.pivot_table(
            index=["FIPS", "sample_year", "gw_sw_code"],
            values={
                "Owner Type": "mean",
                "Outstanding Performer": "mean",
                "Service Connections Count": "sum"
            },
            aggfunc="first"  # This is overridden by the dict above
        ).reset_index()

        # Merge them together
        pivoted = pivoted.merge(
            other_cols,
            on=["FIPS", "sample_year", "gw_sw_code"],
            how="left"
        )

    # Add demographics data
    demo = add_demographics(pivoted)

    # Drop counties with missing or non-positive median household income
    demo = demo[demo["median_household_income"] > 0]

    # Add drought data
    data = add_drought(demo)
    
    data.drop(columns=ANALYTES_TO_DROP + ['state', 'county'], inplace=True)
    
    # CREATE BALANCED PANEL 
    # Get existing state_county-gw_sw_code-FIPS combinations
    existing_combinations = data[['FIPS', 'gw_sw_code']].drop_duplicates()

    # Get all years
    years = range(data['sample_year'].min(), data['sample_year'].max() + 1)

    # Create complete panel
    balanced_list = []
    for _, row in existing_combinations.iterrows():
        for year in years:
            balanced_list.append({
                'FIPS': row['FIPS'],
                'gw_sw_code': row['gw_sw_code'],
                'sample_year': year
            })

    balanced_panel = pd.DataFrame(balanced_list)

    # Merge with original data
    data = balanced_panel.merge(
        data, 
        on=['FIPS', 'sample_year', 'gw_sw_code'], 
        how='left'
    )
    
    # Fill in missing values with previous observation for that county for up to 3 years
    data = data.sort_values(["FIPS", "gw_sw_code", "sample_year"])
    data[cols_to_fill] = data.groupby(["FIPS", "gw_sw_code"])[cols_to_fill].ffill(limit=3)
    data["Outstanding Performer"].fillna(0, inplace=True)

    # Winsorize data
    # Get 5th and 95th percentiles for each column
    lower_bounds = data[cols_to_fill].quantile(0.05)
    upper_bounds = data[cols_to_fill].quantile(0.95)

    for col in cols_to_fill:
        data[f"{col}_winsorized"] = data[col].clip(     # Clip all chemicals
            lower=lower_bounds[col], upper=upper_bounds[col]
        )

    # Standardize analytes with mean 0, sd 1
    scaler = StandardScaler()
    winsorized_cols = [f"{col}_winsorized" for col in cols_to_fill]
    data[winsorized_cols] = scaler.fit_transform(data[winsorized_cols])


    # Crop years to most consistent data
    data = data[(data["sample_year"] <= 2019) & (data["sample_year"] >= 2005)]

    if filter_for == "GW":
        data.to_csv("data/gw-data.csv", index=False)
    elif filter_for == "SW":
        data.to_csv("data/sw-data.csv", index=False)
    else:
        data.to_csv("data/upd-data.csv", index=False)
    
    return data

def treatment_assignment(df, gw_or_sw):
    """Assign treatment and control groups based on PDSI thresholds and create event study structure
    from pre-processed data."""

    analytes = [
        "IOC_winsorized",
        "SOC_winsorized",
        "VOC_winsorized",
        "arsenic_winsorized",
        "copper_winsorized",
        "haa5_winsorized",
        "lead_winsorized",
        "nitrate_winsorized",
        "tthm_winsorized",
    ]
    features = [
        "total_population",
        "hispanic_latino_pop_prop",
        "black_pop_prop",
        "bachelors_or_higher",
        "median_household_income",
    ]
    
    # Filter for Gw or SW
    df = df[df["gw_sw_code"] == gw_or_sw].copy()

    # Find treat and control events
    df.sort_values(by=["FIPS", "sample_year"], inplace=True)


    df["PDSI_lag1"] = df.groupby("FIPS")["PDSI"].shift(1)
    df["PDSI_lag2"] = df.groupby("FIPS")["PDSI"].shift(2)

    df["Treat_year"] = np.where(
        (df["PDSI"] <= -3)
        & (df["PDSI_lag1"] <= -3)
        & (df["PDSI_lag2"] >= -2)
        & (df["PDSI_lag2"] <= 2),
        df["sample_year"],
        np.nan,
    )

    df["Control_year"] = np.where(
        (df["PDSI"] >= -2)
        & (df["PDSI"] <= 2)
        & (df["PDSI_lag1"] >= -2)
        & (df["PDSI_lag1"] <= 2)
        & (df["PDSI_lag2"] >= -2)
        & (df["PDSI_lag2"] <= 2),
        df["sample_year"],
        np.nan,
    )

    # Get all event years (treat or control) for each row
    df["ref_year"] = df["Treat_year"].fillna(df["Control_year"])
    event_years = df[df["ref_year"].notna()][["FIPS", "ref_year"]].drop_duplicates()

    # Merge event_years so each row gets matched to its specific event
    # This will explode the data where each county will now has  (all years * number of events) rows
    df = df.merge(event_years, on="FIPS", suffixes=("", "_event"))

    # Keep only rows within the event window, cuts down observations to 7 per event (5 pre, event year, 1 post)
    df["relative_year"] = df["sample_year"] - df["ref_year_event"]
    df = df[df["relative_year"].isin([-5, -4, -3, -2, -1, 0, 1, 2, 3])]

    # Use event-specific ref_year
    df["ref_year"] = df["ref_year_event"]
    df = df.drop(columns=["ref_year_event"])

    # Create unique event_id
    df["event_id"] = df["FIPS"].astype(str) + "_" + df["ref_year"].astype(str)

    # Assign treat and control
    df["group"] = np.where(
        df.groupby("event_id")["Treat_year"].transform(lambda x: x.notna().any()),
        "treat",
        np.where(
            df.groupby("event_id")["Control_year"].transform(lambda x: x.notna().any()),
            "control",
            None,
        ),
    )
    df = df[df["group"].notna()]

    # Remap relative years to treatment for more intuitive x_axis
    df["x_axis"] = (df["sample_year"] - df["ref_year"]).map(
        {-5: -3, -4: -2, -3: -1, -2: 0, -1: 1, 0: 2, 1: 3, 2: 4, 3: 5}
    )

    df["Treat"] = (df["group"] == "treat").astype(int)  # 1 if treat, 0 if control

    # IHS transform analytes for percent interpretation
    for chemical in analytes:
        df[f"{chemical}_ihs"] = np.log(df[chemical] + np.sqrt(df[chemical] ** 2 + 1))

    # Get FIPS that ever appear as treated
    ever_treated = df[df["Treat_year"].notna()]["FIPS"].unique()

    # Only use never-treated counties as controls
    df = df[
        (df["group"] == "treat")
        | ((df["group"] == "control") & (~df["FIPS"].isin(ever_treated)))
    ].copy()

    return df
    

if __name__ == "__main__":
    print("Loading data with extra counties")
    samples = pd.read_parquet("data/samples_with_counties.parquet")
    print("Pre Processing...")
    data = pre_process(cleaned_samples=samples)
    final_gw_data = treatment_assignment(data, gw_or_sw="GW")
    final_sw_data = treatment_assignment(data, gw_or_sw="SW")
    print("Saving data...")
    final_gw_data.to_csv("data/final-gw-data.csv", index=False)
    final_sw_data.to_csv("data/final-sw-data.csv", index=False)
    print("Data saved to final-gw-data.csv")
    print("Data saved to final-sw-data.csv")
    