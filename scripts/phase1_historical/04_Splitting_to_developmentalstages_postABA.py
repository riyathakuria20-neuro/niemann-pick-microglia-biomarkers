
import pandas as pd
from pathlib import Path

# Define project and file paths
ROOT = Path(__file__).resolve().parents[2]

SCRIPT_DIR = Path(__file__).resolve().parent

file_path = (
    SCRIPT_DIR / "outputs"
    / "Spatiotemporal_PPI_candidates.csv"
)

output_path = (
    SCRIPT_DIR / "outputs"
    / "summarized_expression_by_stage_no_lineage.csv"
)

# Check input file
if not file_path.exists():
    raise FileNotFoundError(
        f"Input dataset not found: {file_path}"
    )

# Load the dataset
df = pd.read_csv(file_path)


# Function to map Age strings to developmental stages
def map_age_to_stage(age_str):

    if 'pcw' in age_str:
        return 'Prenatal'

    elif 'mos' in age_str:
        return 'Postnatal'

    elif 'yrs' in age_str:

        # Extract the numeric year
        years = int(age_str.split(' ')[0])

        if years <= 4:
            return 'Early Childhood'
        else:
            return 'Late Childhood'

    return 'Unknown'


# 1. Apply the stage mapping
df['Stage'] = df['Age'].apply(map_age_to_stage)


# 2. Group by Gene and Stage only (removing Lineage)
# Calculate average expression
summary_df = (
    df.groupby(['Gene', 'Stage'])['Expression']
    .mean()
    .reset_index()
)


# 3. Create the summarized table (Pivot)
pivot_df = summary_df.pivot_table(
    index='Gene',
    columns='Stage',
    values='Expression'
).reset_index()


# 4. Reorder columns for chronological progression
ordered_stages = [
    'Prenatal',
    'Postnatal',
    'Early Childhood',
    'Late Childhood'
]

existing_stages = [
    stage for stage in ordered_stages
    if stage in pivot_df.columns
]

final_columns = ['Gene'] + existing_stages

pivot_df = pivot_df[final_columns]


# 5. Save the summarized result
pivot_df.to_csv(output_path, index=False)

print(
    "Processing complete. Summarized table "
    "(no lineages) saved."
)

print(f"Output file: {output_path}")

print("\nFirst five records:")
print(pivot_df.head())
