
#!/usr/bin/env python3
"""
Phase 1 — Count unique Brain Lysosome Atlas gene symbols.

Extracts the 10th column (Genes), skips the header,
removes empty entries and counts unique gene symbols.

Uses streaming shell commands to avoid loading the
entire dataset into memory.
"""

import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Count unique Brain Lysosome Atlas gene symbols."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the Brain Lysosome Atlas TSV file."
    )
    args = parser.parse_args()

    input_file = Path(args.input).expanduser().resolve()

    if not input_file.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_file}")

    awk_script = (
        'NR > 1 { gene=$10; sub(/\\r$/, "", gene); '
        'if (gene != "") print gene }'
    )

    print(f"Scanning: {input_file}")
    print("Counting unique gene symbols...")

    awk = subprocess.Popen(
        ["awk", "-F", "\t", awk_script, str(input_file)],
        stdout=subprocess.PIPE
    )

    sort = subprocess.Popen(
        ["sort", "-u"],
        stdin=awk.stdout,
        stdout=subprocess.PIPE
    )

    awk.stdout.close()

    result = subprocess.run(
        ["wc", "-l"],
        stdin=sort.stdout,
        capture_output=True,
        text=True
    )

    sort.stdout.close()

    awk_status = awk.wait()
    sort_status = sort.wait()

    if awk_status != 0 or sort_status != 0 or result.returncode != 0:
        raise RuntimeError(
            "Counting pipeline failed. "
            f"awk={awk_status}, sort={sort_status}, "
            f"wc={result.returncode}"
        )

    unique_count = int(result.stdout.strip())

    print("\nSuccessfully completed.")
    print(f"Unique gene symbols: {unique_count}")


if __name__ == "__main__":
    main()
