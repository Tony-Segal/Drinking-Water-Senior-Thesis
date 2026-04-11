"""
Contains a collection of functions to clean and merge datasets.
"""

# Load Packages
import pandas as pd
import numpy as np
import re
from rapidfuzz import process, fuzz


def clean_county(value):
    """Cleans and formats county values"""
    if pd.isna(value):
        return value

    s = str(value).lower()

    s = re.sub(r" county| borough| census area| municipality| and| municipio| city", "", s)

    # if s == 'aleutian west':
    #     s = 'aleutians west'
    s = s.replace("aleutian ", "aleutians ")

    # Remove periods
    s = s.replace(".", "")

    # Standardize dashes
    s = s.replace("-", " ")

    # Remove tabs and slashes
    s = re.sub(r"[/\t]+", " ", s)

    # Remove parentheses and everything inside them
    s = re.sub(r"\([^)]*\)", "", s)

    # Collapse multiple spaces
    s = re.sub(r"\s+", " ", s)

    # Strip and title case
    return s.strip().title()

    
def expand_year_ranges(df, year_col="source_year"):
    """Function to expand rows for year ranges"""
    expanded_rows = []
    for _, row in df.iterrows():
        val = row[year_col]

        # Skip 2010 and 2020 single-year census entries
        if val in ["2010", "2020"]:
            continue

        if "-" in val:
            start, end = map(int, val.split("-"))
            for year in range(start, end + 1):
                new_row = row.copy()
                new_row["new_year"] = year
                expanded_rows.append(new_row)
        else:
            # Keep single-year census data (only 2000)
            new_row = row.copy()
            new_row["new_year"] = int(val)
            expanded_rows.append(new_row)

    expanded_df = pd.DataFrame(expanded_rows)
    return expanded_df



def expand_year_range(year_str):
    """
    Takes '2006-2010' -> [2006, 2007, 2008, 2009, 2010]
    Takes '2000' -> [2000]
    """
    if "-" in year_str:
        start, end = year_str.split("-")
        return list(range(int(start), int(end) + 1))
    else:
        return [2000, 2001, 2002, 2003, 2004, 2005]


def add_demographics(pivoted_samples, how="left", data=None, time="sample_year"):
    """
    Adds demographic data to samples data
    """
    if data is None:
        demographic = pd.read_csv(
            "data/county_demographic_data.csv",
        )
    else:
        demographic = data

    demographic["FIPS"] = demographic["STATEFP"].astype(str).str.zfill(2) + demographic[
        "COUNTYFP"
    ].astype(str).str.zfill(3)
    demographic["FIPS"] = demographic["FIPS"].apply(clean_fips)

    print(f"demographic data has {demographic['FIPS'].nunique()} unique FIPS codes")
    
    # Drop columns containing 'Margin of Error' or 'MOE' in their names (case insensitive)
    demographic = demographic.drop(columns=drop_list)

    # rename with dict in functions.py
    demographic = demographic.rename(columns=rename_dict)
    demographic["county"] = demographic["county"].apply(clean_county)

    # Find all columns that end with "_population" but exclude total_population
    race_cols = [
        col
        for col in demographic.columns
        if col.endswith("_population") and col != "total_population"
    ]

    keep_list = ["total_population", "median_household_income"]
    for col in race_cols:
        race = col.replace("_population", "")
        new_col = f"{race}_pop_prop"
        keep_list.append(new_col)
        demographic[new_col] = demographic[col] / demographic["total_population"]
        demographic.drop(columns=col, inplace=True)

    prop_cols = [
        "less_than_9th_grade",
        "some_college_or_assoc",
        "bachelors_or_higher",
        "pop_65_plus_households",
    ]
    for col in prop_cols:
        demographic[col] = demographic[col] / demographic["total_population"]
        keep_list.append(col)

    demographic["median_household_income"] = demographic["median_household_income"] / 1000
    
    df = demographic.copy()
    df["expanded_years"] = df["year"].apply(expand_year_range)

    exploded = df.explode("expanded_years")
    exploded = exploded.rename(columns={"expanded_years": "sample_year"})

    # Average over all ranges that include that year
    result = (
        exploded.groupby(["FIPS", "sample_year"])[keep_list]
        .mean()
        .reset_index()
    )
    
    # Track FIPS before merge
    unique_fips_before = pivoted_samples['FIPS'].nunique()
    counties_before = pivoted_samples[['state', 'county']].drop_duplicates().shape[0]

    # Merge on FIPS and sample_year
    demo = pivoted_samples.merge(
        result, 
        on=["FIPS", "sample_year"],
        how=how,
        suffixes=('', '_demo'),
        indicator=True
    )
    
    # Track matching statistics
    matched = (demo['_merge'] == 'both').sum()
    unmatched = (demo['_merge'] == 'left_only').sum()
    unique_matched_fips = demo[demo['_merge'] == 'both']['FIPS'].nunique()
    unique_unmatched_fips = demo[demo['_merge'] == 'left_only']['FIPS'].nunique()
    
    print(f"\n{'='*60}")
    print("DEMOGRAPHIC MERGE SUMMARY")
    print(f"{'='*60}")
    print(f"Total unique counties in data: {counties_before}")
    print(f"Total unique FIPS in data: {unique_fips_before}")
    print(f"\nRows matched: {matched:,}")
    print(f"Rows unmatched: {unmatched:,}")
    print(f"\nUnique FIPS matched: {unique_matched_fips}")
    print(f"Unique FIPS unmatched: {unique_unmatched_fips}")
    print(f"Match rate: {unique_matched_fips/unique_fips_before*100:.1f}%")
    print(f"{'='*60}\n")
    
    # Drop merge indicator
    demo.drop(columns=['_merge'], inplace=True)

    demo["gw_sw_code"] = np.where(demo["gw_sw_code"].isin(["SW", "SWP"]), "SW", "GW")
    demo["hispanic_is_largest"] = demo["hispanic_latino_pop_prop"] > 0.3

    return demo


def add_characteristics(samples):
    pws_char = pd.read_excel(
        "data/pws_characteristics.xlsx",
        header=4,
    )

    pws_char = pws_char[
        [
            "PWS ID",
            "Owner Type",
            "PWS Activity Type",
            "Outstanding Performer",
            "Service Connections Count",
        ]
    ]

    pws_char["Owner Type"] = np.where(
        pws_char["Owner Type"].isin(
            ["Federal government", "Local government", "State government"]
        ),
        "Gov",
        "Prv",
    )

    updated_samples = samples.merge(
        pws_char, left_on="pwsid", right_on="PWS ID", how="left"
    )
    

    return updated_samples


def add_drought(df):
    """Merging PDSI (Drought) Data"""
    pdsi_all = pd.read_csv("data/PDSI/pdsi_all_years.csv")
    print(f"PDSI data has {pdsi_all['ID'].nunique()} unique county IDs")

    # Convert county ID to FIPS
    pdsi_all['FIPS'] = (pdsi_all['ID'].str[:2].map(state_fips) + pdsi_all['ID'].str[3:]).astype(str)
    pdsi_all["FIPS"] = pdsi_all["FIPS"].apply(clean_fips)

    df["sample_year"] = df["sample_year"].astype(int)

    data = df.merge(
        pdsi_all,
        left_on=["FIPS", "sample_year"],
        right_on=["FIPS", "year"],
        how="left",
        indicator=True
    )
    
    # Print merge statistics
    matched = (data['_merge'] == 'both').sum()
    total = len(data)
    print(f"\nDROUGHT MERGE: {matched:,}/{total:,} rows matched ({matched/total*100:.1f}%)")
    
    data = data.drop(columns=["ID", "Name", "State", "year", "_merge"])
    data = data.rename(
        columns={
            "Value": "PDSI",
            "Rank": "pdsi_rank",
            "Anomaly (1901-2000 base period)": "pdsi_deviation_mean",
            "1901-2000 Mean": "mean_pdsi",
        }
    )

    return data


def get_season(date):
    month = date.month

    if month in [12, 1, 2]:
        return f"1Winter"  # Winter
    elif month in [3, 4, 5]:
        return f"2Spring"  # Spring
    elif month in [6, 7, 8]:
        return f"3Summer"  # Summer
    else:
        return f"4Fall"  # Fall



def fuzzy_match_fips(data):
    """
    Fuzzy match counties to FIPS codes for rows with missing FIPS values
    Optimized: aggregates to county level, matches, then expands back
    """
    
    # Load Census FIPS data
    fips = pd.read_csv(
        "https://www2.census.gov/geo/docs/reference/codes/files/national_county.txt",
        header=None,
        names=["state_abbr", "state_fips", "county_fips", "county_name", "class_code"],
        encoding="latin1",
    )
    
    fips["fips"] = fips["state_fips"].astype(str).str.zfill(2) + fips["county_fips"].astype(
        str
    ).str.zfill(3)
    
    fips["county_clean"] = (
        fips["county_name"]
        .str.replace(" County", "", regex=False)
        .str.replace(" Parish", "", regex=False)
        .str.replace(" Borough", "", regex=False)
        .str.replace(" Census Area", "", regex=False)
        .str.replace(" Municipality", "", regex=False)
        .str.replace(" City", "", regex=False)
        .str.replace(" municipio", "", regex=False)
        .str.replace(" and", "", regex=False)
        .str.replace(" city", "", regex=False)
        .str.strip()
    )
    
    # State abbreviation mapping
    state_abbr_map = {
        "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
        "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
        "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
        "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
        "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
        "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
        "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
        "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
        "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
        "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
        "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
        "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
        "Wisconsin": "WI", "Wyoming": "WY",
    }
    
    # STEP 1: For counties that already have some valid FIPS rows, propagate
    # that FIPS to their NaN rows so they are never fuzzy-matched.
    county_fips = (
        data.dropna(subset=["FIPS"])
        .groupby(["state", "county"])["FIPS"]
        .agg(lambda x: x.mode().iloc[0])
        .reset_index()
        .rename(columns={"FIPS": "FIPS_existing"})
    )
    data = data.merge(county_fips, on=["state", "county"], how="left")
    data["FIPS"] = data["FIPS"].fillna(data["FIPS_existing"])
    data.drop(columns=["FIPS_existing"], inplace=True)

    # STEP 2: Aggregate to county level for processing
    # Only need unique state-county combinations that still have missing FIPS
    county_level = data[data["FIPS"].isna()][["state", "county"]].drop_duplicates().copy()

    if len(county_level) == 0:
        print("No counties with missing FIPS")
        return data

    print(f"Counties with missing FIPS after propagation: {len(county_level)}")

    # Build set of FIPS already claimed in the data to avoid reassigning them
    used_fips = set(data.dropna(subset=["FIPS"])["FIPS"].unique())
    
    # Clean county names
    county_level["county_clean"] = (
        county_level["county"]
        .str.replace(" County", "", regex=False)
        .str.replace(" Parish", "", regex=False)
        .str.replace(" Borough", "", regex=False)
        .str.replace(" Census Area", "", regex=False)
        .str.replace(" Municipality", "", regex=False)
        .str.replace(" City", "", regex=False)
        .str.replace(" municipio", "", regex=False)
        .str.replace(" and", "", regex=False)
        .str.replace(" city", "", regex=False)
        .str.strip()
    )
    
    # STEP 2: Fuzzy match at county level
    fuzzy_matches = []
    for _, row in county_level.iterrows():
        state_abbr = state_abbr_map.get(row["state"])
        if not state_abbr:
            continue
        
        state_fips_df = fips[fips["state_abbr"] == state_abbr]
        if len(state_fips_df) == 0:
            continue
            
        match = process.extractOne(
            row["county_clean"],
            state_fips_df["county_clean"].tolist(),
            scorer=fuzz.token_sort_ratio,
        )
        
        if match and match[1] >= 80:
            matched_fips = state_fips_df[state_fips_df["county_clean"] == match[0]].iloc[0]["fips"]
            if matched_fips in used_fips:
                continue
            fuzzy_matches.append({
                "state": row["state"],
                "county": row["county"],
                "FIPS": matched_fips,
                "match_score": match[1],
            })
            used_fips.add(matched_fips)
    
    # STEP 3: Expand back to sample level
    if len(fuzzy_matches) > 0:
        fuzzy_df = pd.DataFrame(fuzzy_matches)
        print(f"Successfully matched: {len(fuzzy_df)} counties")
        print(f"Average match score: {fuzzy_df['match_score'].mean():.1f}")
        
        # Merge the matched FIPS back to full dataset
        data = data.merge(
            fuzzy_df[["state", "county", "FIPS"]],
            on=["state", "county"],
            how="left",
            suffixes=("", "_matched")
        )
        
        # Fill FIPS only where it was NA and we found a match
        data["FIPS"] = data["FIPS"].fillna(data["FIPS_matched"])
        data.drop(columns=["FIPS_matched"], inplace=True)
    else:
        print("No fuzzy matches found")
    
    return data


def clean_fips(x):
    if pd.isna(x):
        return x
    try:
        # Convert to float first (handles string floats like "1001.0")
        # Then to int (removes decimal), then to string with zero-padding
        return str(int(float(x))).zfill(5)  # Pad to 5 digits
    except:
        return x

data_folder = "data"

SOC_CHEMICALS = [
    "alachlor",
    "atrazine",
    "benzo(a)pyrene",
    "carbofuran",
    "chlordane",
    "dalapon",
    "1,2-dibromo-3-chloropropane",
    "di(2-ethylhexyl) adipate",
    "di(2-ethylhexyl) phthalate",
    "dioxin (2,3,7,8-tcdd)",
    "dinoseb",
    "diquat",
    "endothall",
    "endrin",
    "ethylene dibromide (edb)",
    "glyphosate",
    "heptachlor",
    "heptachlor epoxide",
    "hexachlorobenzene",
    "hexachlorocyclopentadiene",
    "lindane",
    "methoxychlor",
    "oxamyl (vydate)",
    "pcbs (polychlorinated biphenyls)",
    "pentachlorophenol",
    "picloram",
    "simazine",
    "toxaphene",
]


VOC_CHEMICALS = [
    "benzene",
    "carbon tetrachloride",
    "chlorobenzene",
    "1,2-dichloroethane",
    "1,1-dichloroethylene",
    "cis-1,2-dichloroethylene",
    "trans-1,2-dichloroethylene",
    "dichloromethane",
    "1,2-dichloropropane",
    "ethylbenzene",
    "styrene",
    "tetrachloroethylene",
    "toluene",
    "1,2,4-trichlorobenzene",
    "1,1,1-trichloroethane",
    "1,1,2-trichloroethane",
    "trichloroethylene",
    "vinyl chloride",
    "xylenes",
]

IOC_CHEMICALS = [
    "antimony",
    "barium",
    "beryllium",
    "cadmium",
    "chromium",
    "cyanide",
    "fluoride",
    "mercury",
    "nickel",
    "selenium",
    "thallium",
]

cols_to_fill = [
    "IOC",
    "SOC",
    "VOC",
    "arsenic",
    "copper",
    "haa5",
    "lead",
    "nitrate",
    "tthm",
]

ANALYTES_TO_DROP = [
    "2,4-d",
    "zinc",
    "silver",
    "manganese",
    "chlorine dioxide",
    "chlorine",
    "asbestos",
    "o-xylene",
    "p-xylene",
    "m-xylene",
    "chromium-6",
    "nitrite",
    "nitrate-nitrite"
]

drop_list = [
    # ID fields to drop
    "GISJOIN",
    "STATENH",
    "COUNTYNH",
    "NAME",
    # Margin of Error columns
    "AV0AAM",
    "CR1AAM",
    "AR5AAM",
    "B69AAM",
    "B69ABM",
    "B69ACM",
    "B79AAM",
    "A41AAM",
    # If Hispanic variable also has an MOE field, add it here:
    "A35AAM",
    # B18AAM:      Margin of error: Persons: White (single race)
    #     B18ABM:      Margin of error: Persons: Black or African American (single race)
    #     B18ACM:      Margin of error: Persons: American Indian and Alaska Native (single race)
    #     B18ADM:      Margin of error: Persons: Asian and Pacific Islander and Other Race (single
]

rename_dict = {
    "YEAR": "year",
    "STATE": "state",
    "COUNTY": "county",
    # Totals
    "AV0AA": "total_population",
    # Race categories
    "B18AA": "white_population",
    "B18AB": "black_population",
    "A35AA": "hispanic_latino_population",
    "B18AC": "native_american_population",
    "B18AD": "asian_pacific_other_population",
    "B18AE": "two_or_more_race_population",
    # Seniors
    "CR1AA": "pop_65_plus_households",
    # Households
    "AR5AA": "households_total",
    # Education
    "B69AA": "less_than_9th_grade",
    "B69AB": "some_college_or_assoc",
    "B69AC": "bachelors_or_higher",
    # Median income
    "B79AA": "median_household_income",
    # Housing units
    "A41AA": "housing_units_total",
    # NEW Hispanic/Latino proportion variable (replace XXXXX with real NHGIS code)
}

# State FIPS mapping
state_fips = {
    "AL": "01",
    "AK": "02",
    "AZ": "04",
    "AR": "05",
    "CA": "06",
    "CO": "08",
    "CT": "09",
    "DE": "10",
    "FL": "12",
    "GA": "13",
    "HI": "15",
    "ID": "16",
    "IL": "17",
    "IN": "18",
    "IA": "19",
    "KS": "20",
    "KY": "21",
    "LA": "22",
    "ME": "23",
    "MD": "24",
    "MA": "25",
    "MI": "26",
    "MN": "27",
    "MS": "28",
    "MO": "29",
    "MT": "30",
    "NE": "31",
    "NV": "32",
    "NH": "33",
    "NJ": "34",
    "NM": "35",
    "NY": "36",
    "NC": "37",
    "ND": "38",
    "OH": "39",
    "OK": "40",
    "OR": "41",
    "PA": "42",
    "RI": "44",
    "SC": "45",
    "SD": "46",
    "TN": "47",
    "TX": "48",
    "UT": "49",
    "VT": "50",
    "VA": "51",
    "WA": "53",
    "WV": "54",
    "WI": "55",
    "WY": "56",
    "DC": "11",
}
