
#!/usr/bin/env python3
"""
Script 01: Map manually curated LSD-associated genes
to the Brain Lysosome Atlas.

Preserves the original matching intent:
case-insensitive, fixed-string, whole-word matching
across complete atlas rows.

All matching atlas rows are retained.
Deduplication is handled separately.
"""

import argparse
import csv
import re
from pathlib import Path


# ---------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ATLAS = (
    ROOT / "Raw data 2" /
    "Brain_lysosome_atlas_28_LysoIP_Fcrls_Microglia_candidates.tsv"
)

DEFAULT_LSD_LIST = (
    Path.home() / "Downloads" / "Raw data files" /
    "LSD unique proteins.csv"
)

DEFAULT_OUTPUT = (
    ROOT / "Scripts 2" / "Phase1_Discovery" / "outputs" /
    "Mapped_LSD_MicrogliaBLA_Overlap_Optimized.csv"
)


# ---------------------------------------------------------
# 2. Load and validate curated LSD gene list
# ---------------------------------------------------------

def load_lsd_genes(csv_path):
    genes = []
    seen = set()

    with csv_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:

        reader = csv.DictReader(handle)

        if not reader.fieldnames or "Gene" not in reader.fieldnames:
            raise ValueError(
                "Input LSD CSV must contain a column named 'Gene'."
            )

        for row in reader:
            gene = (row.get("Gene") or "").strip()

            if not gene or gene.casefold() == "x":
                continue

            if gene.casefold() not in seen:
                genes.append(gene)
                seen.add(gene.casefold())

    if not genes:
        raise ValueError("No valid LSD gene symbols were found.")

    return genes


# ---------------------------------------------------------
# 3. Compile equivalent whole-word search pattern
# ---------------------------------------------------------

def compile_gene_pattern(genes):
    # Escape symbols so punctuation, including hyphens,
    # is treated literally.
    alternatives = sorted(
        (re.escape(gene) for gene in genes),
        key=len,
        reverse=True
    )

    # grep -w uses word boundaries around the complete
    # pattern. Gene symbols use ASCII letters, digits,
    # and underscores as word characters.
    expression = (
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(alternatives)
        + r")(?![A-Za-z0-9_])"
    )

    return re.compile(expression, re.IGNORECASE)


# ---------------------------------------------------------
# 4. Map genes across complete atlas rows
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Map curated LSD genes to the Brain Lysosome Atlas."
    )

    parser.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--lsd-list", type=Path, default=DEFAULT_LSD_LIST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output file."
    )

    args = parser.parse_args()

    atlas_path = args.atlas.expanduser()
    lsd_path = args.lsd_list.expanduser()
    output_path = args.output.expanduser()

    for path in (atlas_path, lsd_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Use --overwrite to replace it."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("1. Loading curated LSD gene list...")
    genes = load_lsd_genes(lsd_path)
    print(f"   Unique LSD gene symbols: {len(genes)}")

    print("2. Compiling optimized whole-word search...")
    pattern = compile_gene_pattern(genes)

    print("3. Scanning atlas and writing matching rows...")

    matched_rows = 0
    unique_genes = set()

    with atlas_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as atlas_handle:

        reader = csv.reader(atlas_handle, delimiter="\t")

        header = next(reader, None)

        if not header:
            raise ValueError("The atlas TSV has no valid header.")

        if "Genes" not in header:
            raise ValueError("The atlas TSV has no 'Genes' column.")

        genes_index = header.index("Genes")

        with output_path.open(
            "w", encoding="utf-8", newline=""
        ) as output_handle:

            writer = csv.writer(output_handle)
            writer.writerow(header)

            for row in reader:

                # Search across the complete row, preserving
                # the original whole-row matching behavior.
                complete_row = "\t".join(row)

                if pattern.search(complete_row):

                    writer.writerow([
    "" if value == "NaN" else value
    for value in row
])
                    matched_rows += 1

                    if (
                        genes_index < len(row)
                        and row[genes_index].strip()
                    ):
                        unique_genes.add(
                            row[genes_index].strip()
                        )

    print("\nSuccessfully completed.")
    print(f"Matching atlas rows: {matched_rows}")
    print(f"Unique Genes field entries: {len(unique_genes)}")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"\nERROR: {error}")
