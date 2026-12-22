
import pandas as pd
import requests
import time
from pathlib import Path

# 1. Define file paths
ROOT = Path(__file__).resolve().parents[2]

input_csv = (
    ROOT / "Raw data 2"
    / "Mapped_LSD_MicrogliaBLA_Overlap_Deduplicated.csv"
)

output_csv = (
    Path(__file__).resolve().parent
    / "outputs"
    / "MusiteDeep_Palmitoylation_Predictions.csv"
)

# Create output directory if it does not exist
output_csv.parent.mkdir(parents=True, exist_ok=True)


def get_uniprot_sequence(uniprot_id):
    """Fetches the canonical FASTA sequence from UniProt."""
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"

    response = requests.get(url, timeout=30)

    if response.status_code == 200:
        return "".join(response.text.splitlines()[1:])

    return None


def predict_palmitoylation_sites(sequence):
    """
    Identifies candidate Cysteine (C) sites.
    (Note: Plug in your local MusiteDeep CLI command here
    if running the deep learning model locally).
    """
    candidates = []

    for i, amino_acid in enumerate(sequence):
        if amino_acid == 'C':
            candidates.append(f"C{i + 1}")

    return candidates


# --- MAIN PIPELINE EXECUTION ---

print("1. Loading deduplicated dataset from 'Raw data 2' folder...")

df = pd.read_csv(input_csv)
results = []

print("\n2. Fetching sequences and predicting sites...")
print("(This will process one gene per row and compile all sites into a single cell)")

# Iterate through the dataset
for index, row in df.iterrows():

    # Safely extract the UniProt ID
    uniprot_str = str(row['UniProtIds'])

    if uniprot_str == 'nan':
        continue

    uniprot_id = uniprot_str.split(';')[0]

    # Standardize gene name to UPPERCASE for later Allen Brain Atlas mapping
    gene = str(row['Genes']).upper()

    print(f"Processing {gene} ({uniprot_id})...")

    # Fetch sequence
    seq = get_uniprot_sequence(uniprot_id)

    if seq:

        # Enumerate cysteine sites
        sites = predict_palmitoylation_sites(seq)

        if sites:
            # Append as a single row per gene
            results.append({
                'Gene': gene,
                'UniProtID': uniprot_id,
                'Total_Predicted_Sites': len(sites),
                'Cysteine_Positions': ", ".join(sites)
            })

    # Politeness delay to prevent UniProt from blocking your IP
    time.sleep(0.5)


# --- SAVE RESULTS ---

print("\n3. Saving final results...")

final_df = pd.DataFrame(results)

if not final_df.empty:
    final_df.to_csv(output_csv, index=False)

    print(
        f"Success! {len(final_df)} genes processed and saved to:\n"
        f"{output_csv}"
    )
else:
    print("No sites found.")
