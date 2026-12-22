"""
Process tertiary education data by ISCED field.
Pivot from (indicatorId, geoUnit, year) format to (geoUnit, 10 indicator columns).
For each country-indicator pair, use the most recent year available.
"""

import pandas as pd
import os

# Get the directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))
input_file = os.path.join(script_dir, "percentage_of_graduates_tert_ed_by_isced.csv")
indicators_file = os.path.join(script_dir, "indicators.csv")
output_file = os.path.join(script_dir, "graduates_by_country_and_field.csv")

# 1. Load the data
print("Loading data...")
df = pd.read_csv(input_file)
indicators_df = pd.read_csv(indicators_file)

# 2. Create a mapping of indicatorId to a readable name
# Extract from indicators.csv - take just indicatorId and name
indicator_map = {}
for _, row in indicators_df.iterrows():
    ind_id = row['indicatorId'].strip()
    name = row['name'].strip()
    # Keep it short - extract just the field name (e.g., "Education" from the full description)
    # We'll use indicatorId as the column name since it's concise
    indicator_map[ind_id] = name

print(f"Found {len(indicator_map)} indicators")

# 3. For each (geoUnit, indicatorId), get the most recent year's value
print("Processing data - selecting most recent year per country-indicator...")

result_data = []

for geounit in df['geoUnit'].unique():
    country_data = {'geoUnit': geounit}
    
    for indicator_id in sorted(df['indicatorId'].unique()):
        # Filter for this country and indicator
        subset = df[(df['geoUnit'] == geounit) & (df['indicatorId'] == indicator_id)]
        
        if len(subset) > 0:
            # Sort by year descending (most recent first)
            subset_sorted = subset.sort_values('year', ascending=False)
            # Take the first (most recent) row with a non-null value
            valid_rows = subset_sorted[subset_sorted['value'].notna()]
            
            if len(valid_rows) > 0:
                value = valid_rows.iloc[0]['value']
                year = valid_rows.iloc[0]['year']
                country_data[indicator_id] = value
                # Optionally store year info as well (can be removed if not needed)
            else:
                country_data[indicator_id] = None
        else:
            country_data[indicator_id] = None
    
    result_data.append(country_data)

# 4. Create output DataFrame
result_df = pd.DataFrame(result_data)

# Reorder columns: geoUnit first, then indicators sorted
indicator_cols = sorted([col for col in result_df.columns if col != 'geoUnit'])
result_df = result_df[['geoUnit'] + indicator_cols]

print(f"Generated dataframe with {len(result_df)} countries and {len(indicator_cols)} indicators")

# 5. Save to CSV
result_df.to_csv(output_file, index=False)
print(f"Saved to {output_file}")

# 6. Show summary
print("\nSummary:")
print(f"  Countries: {len(result_df)}")
print(f"  Indicators: {len(indicator_cols)}")
print(f"  Total cells: {len(result_df) * len(indicator_cols)}")
print(f"  Non-empty cells: {result_df[indicator_cols].notna().sum().sum()}")
print(f"  Sparsity: {(1 - result_df[indicator_cols].notna().sum().sum() / (len(result_df) * len(indicator_cols))) * 100:.1f}%")

# Show first few rows
print("\nFirst 10 rows:")
print(result_df.head(10))
