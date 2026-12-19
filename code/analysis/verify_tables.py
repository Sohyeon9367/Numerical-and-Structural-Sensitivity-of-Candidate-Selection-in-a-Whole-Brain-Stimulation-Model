"""Compare reruns with D4 and D7, without writing to the reference tables."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main():
    comparisons = []
    for source in sorted((ROOT / "data/D4_clinical_transfer").glob("*.csv")):
        if source.name == "multicenter_participant_table.csv":
            continue
        if source.name.startswith("multicenter_"):
            target = ROOT / "results/multicenter" / source.name.removeprefix("multicenter_")
        elif source.name.startswith("AD_"):
            target = ROOT / "results/AD" / source.name
        else:
            target = ROOT / "results/score_interpretability" / source.name
        comparisons.append((source, target))
    for source in sorted((ROOT / "data/D7_benchmark_evaluation/results").glob("*.csv")):
        comparisons.append((source, ROOT / "results/D7" / source.name))
    if len(comparisons) != 21:
        raise ValueError("Expected 12 D4 tables and 9 D7 tables")
    for source, target in comparisons:
        if not target.is_file():
            raise FileNotFoundError(f"Run the README analysis commands before checking {target.name}")
        expected, result = pd.read_csv(source), pd.read_csv(target)
        pd.testing.assert_frame_equal(expected, result, check_dtype=False,
                                      atol=1e-9, rtol=1e-10, obj=source.name)
    print(f"Verified {len(comparisons)} D4 and D7 tables.")


if __name__ == "__main__":
    main()
