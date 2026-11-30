"""Group neutralisation of local and network features in the fixed relations, with the canonical colocation labels for
Pi_col. It writes neutralisation_ablation.csv, the data of Supplementary Fig. 4a (common.DATA key group_neutralisation).
The steps are those of relation_terms.py except that Pi_col is scored against the canonical labels
(true_binary_label == co_located, baseline BACC 0.923, the value quoted in the main text), so the ablation losses
share the baseline of the main metric. Only the two group ablations are run.
Reads the replay data of ../spinel_relations/colocation_relation. Output: one CSV, archived here as
neutralisation_ablation.csv.
usage: python neutralisation_ablation.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import relation_terms as terms

CANONICAL_LABELS = {**terms.LABELS, "sp": terms.saved.true_binary_label.eq("co_located").to_numpy(int)}
EXPECTED_BACC = {**terms.EXPECTED_BACC, "sp": 0.9231219252758942}


def main():
    """Write neutralisation_ablation.csv (the two group ablations with the canonical labels for Pi_col)."""
    abl, _, _, _, _, base_refit = terms.neutralisation_table(CANONICAL_LABELS, EXPECTED_BACC, False)
    abl.to_csv(HERE / "neutralisation_ablation.csv", index=False)
    print(abl.T.to_string())
    print("baseline refit", base_refit)


if __name__ == "__main__":
    main()
