"""Three-channel closure for the six other leverage systems.
prepare: r_aff +- 0.25|u_A| d_A POSCARs (u_A = non-network part of u_c), INCAR/KPOINTS/POTCAR from the system's bp run.
eval   : g_A from the two statics (lev_common.Lambda, same margin rule), predicted shares b/n/A vs measured
         (b, n from the four states, A = Lambda(state00) - Lambda(r_aff), four_state_leverage/evaluation.json);
         agreement flags T0-T3.
Reads and writes the leverage folders on the cluster ($WORK/spinel): not deposited.
usage: python three_channel_all_network.py prepare|eval
Labels: state ab is the four-state structure with the bending part (a) and the complement part (b) added, 00 the
start and 11 the relaxed structure; a static is a single-point calculation at a fixed structure."""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "four_state_leverage" / "scripts"))
from lev_common import LEVERAGE_DIR, read_poscar, write_poscar, Lambda

OUTPUT_DIR = Path(__file__).resolve().parent
A_SITE_SPECIES = {"k08": "Mg", "CaTiO3": "Ca", "CaSnO3": "Ca", "Layered_NaScInO2": "Na", "Ca2SnTiO6_rs": "Ca",
                  "Ca8Sn6Ti2O24": "Ca"}
prepare_report = json.loads((LEVERAGE_DIR / "prepare_report.json").read_text())


def prepare():
    """Write the r_aff +/- 0.25 |u_A| d_A structures (u_A: A-cation part of u_c, d_A its direction) of every system
    with their
    inputs, and a_channel_steps.json."""
    info = {}
    for name, a_species in A_SITE_SPECIES.items():
        run_dir = LEVERAGE_DIR / "runs" / name
        lat, sp, cnt, f1 = read_poscar(run_dir / "raff" / "POSCAR")
        specs = sum([[s] * c for s, c in zip(sp, cnt)], [])
        # A-site atoms and the A-cation part u_A of the displacement u_c
        A = [i for i, s in enumerate(specs) if s == a_species]
        assert len(A) == prepare_report[name]["N"] - prepare_report[name]["n_network"], name
        uc = np.load(run_dir / "u_c.npy").reshape(-1, 3)
        uA = np.zeros_like(uc)
        uA[A] = uc[A]
        nA = float(np.linalg.norm(uA))
        assert abs(nA - prepare_report[name]["uc_A_cation_norm_A"]) < 1e-9, (name, nA)
        dA = uA / nA
        inv = np.linalg.inv(lat)
        info[name] = {"A_species": a_species, "uA_norm_A": nA, "delta_A_A": 0.25 * nA, "A_idx": A}
        # Structures displaced by +/- 0.25 |u_A| along d_A, with the INCAR, KPOINTS and POTCAR of the bp run
        for tag, sgn in (("ap", 1), ("am", -1)):
            d = OUTPUT_DIR / "runs" / name / tag
            d.mkdir(parents=True, exist_ok=True)
            write_poscar(d / "POSCAR", f"{name} threechannel-allnet {tag}", lat, sp, cnt,
                         f1 + (sgn * 0.25 * nA * dA) @ inv)
            for filename in ("INCAR", "KPOINTS", "POTCAR"):
                shutil.copy(run_dir / "bp" / filename, d / filename)
            info[name][tag + "_sha256"] = hashlib.sha256((d / "POSCAR").read_bytes()).hexdigest()
    # Record the steps
    (OUTPUT_DIR / "a_channel_steps.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def evaluate():
    """Predict the A-cation share of the margin change from the two statics, compare predicted and measured shares of
    the
    b, n and A channels and write the agreement flags T0-T3 to tca_result.json."""
    # Four-state evaluation of the leverage run and the steps written by prepare
    evaluation_rows = json.loads((LEVERAGE_DIR / "evaluation.json").read_text())["rows"]
    a_channel_steps = json.loads((OUTPUT_DIR / "a_channel_steps.json").read_text())
    results = {}
    for name in A_SITE_SPECIES:
        evaluation, steps = evaluation_rows[name], a_channel_steps[name]
        margin = prepare_report[name]["margin"]
        # Derivative g_A of the margin along the A-cation direction from the two statics
        lambda_ap, _ = Lambda(OUTPUT_DIR / "runs" / name / "ap", margin)
        lambda_am, _ = Lambda(OUTPUT_DIR / "runs" / name / "am", margin)
        gA = (lambda_ap - lambda_am) / (2 * steps["delta_A_A"])
        pA = gA * steps["uA_norm_A"]
        # Predicted and measured channel changes (meV) and their shares
        pred = {"b": evaluation["dLambda_b_pred_meV"], "n": evaluation["dLambda_c_pred_meV"] - pA, "A": pA}
        meas = {"b": evaluation["dLambda_b_actual_meV"], "n": evaluation["dLambda_c_actual_meV"],
                "A": evaluation["diag_Lambda_state00_minus_raff_meV"]}
        pred_share = {k: v / sum(pred.values()) for k, v in pred.items()}
        meas_share = {k: v / sum(meas.values()) for k, v in meas.items()}
        result = {"Lambda_ap_meV": lambda_ap, "Lambda_am_meV": lambda_am, "g_A_meV_per_A": gA, "pred_meV": pred,
                  "meas_meV": meas, "pred_share": pred_share, "meas_share": meas_share,
                  "total_pred_meV": sum(pred.values()), "total_meas_meV": sum(meas.values())}
        results[name] = result
    (OUTPUT_DIR / "tca_result.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    {"prepare": prepare, "eval": evaluate}[sys.argv[1]]()
