"""Predicted and four-state phi, margin changes and energy shares of the eight compressions -> evaluation.json.
phi_actual: four-state phi in the convention of the published read-outs (spinel/layered: phi_readout.py
|d10|/(|d10|+|d01|); corner: signed d10/(d10+d01) with the published fixed valleys). Group B: phi_readout.py on the
re-built four states.
phi_pred: signed g.P H^-1 f / g.H^-1 f; the |.| form is reported alongside.
DFT four-state energy share = E10 / (E10 + E01) with E relative to state00.
Diagnostic: Lambda(state00) - Lambda(r_aff) = margin change carried by the A-cation motion
(+ network centroid shift) that the four-state construction puts into the baseline but u_c contains.
Reads LEVERAGE_DIR on the cluster (not deposited; ../evaluation.json is the result).
Labels: state ab is the four-state structure with the bending part (a) and the complement part (b) added, 00 the
start and 11 the relaxed structure."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lev_common import CORNER_MARGIN, LEVERAGE_DIR, SYSTEMS, Lambda

SYSTEM_ORDER = ["k12_t45", "k12_05", "k08", "Layered_NaScInO2", "CaTiO3", "CaSnO3", "Ca2SnTiO6_rs", "Ca8Sn6Ti2O24"]
prepare_report = json.loads((LEVERAGE_DIR / "prepare_report.json").read_text())
rows = {}
for name in SYSTEM_ORDER:
    leverage = json.loads((LEVERAGE_DIR / "runs" / name / "leverage.json").read_text())
    margin = leverage["margin"]
    if name in CORNER_MARGIN:
        fourstate_dir = LEVERAGE_DIR / "A_fourstate_copy" / name
        lam = {state: Lambda(fourstate_dir / state, margin) for state in ("state00", "state10", "state01", "state11")}
        d10 = lam["state10"][0] - lam["state00"][0]
        d01 = lam["state01"][0] - lam["state00"][0]
        d11 = lam["state11"][0] - lam["state00"][0]
        E = {state: 1000 * (lam[state][1] - lam["state00"][1]) for state in lam}
        L00 = lam["state00"][0]
        phi = d10 / (d10 + d01)
        phi_abs = abs(d10) / (abs(d10) + abs(d01))
        src = "A_fourstate_copy (readout_fs margin, signed)"
    else:
        phi_data = json.loads(
            ((LEVERAGE_DIR / "runs" / name / "fourstate") if name.startswith("Ca2") or name.startswith("Ca8")
             else (LEVERAGE_DIR / "A_fourstate_copy" / name)).joinpath("phi.json").read_text())
        assert (phi_data["edge"] == margin["edge"] and np.allclose(phi_data["k_edge"], margin["k_edge"])
                and np.allclose(phi_data["k_rival"], margin["k_rival"]))
        d10, d01, d11 = phi_data["dLambda_perp_meV"], phi_data["dLambda_par_meV"], phi_data["dLambda_total_meV"]
        E = phi_data["E_rel_meV"]
        L00 = phi_data["Lambda_meV"]["state00"]
        phi_abs = phi_data["phi"]
        phi = d10 / (d10 + d01)
        src = "phi_readout.py"
    phi_ref = phi_abs if name not in CORNER_MARGIN else phi  # convention of the published read-outs
    eshare = E["state10"] / (E["state10"] + E["state01"])
    row = {"group": SYSTEMS[name][3], "margin": margin.get("label", margin["edge"]), "phi_actual": phi_ref,
           "phi_actual_signed": phi, "phi_actual_abs": phi_abs,
           "dLambda_b_actual_meV": d10, "dLambda_c_actual_meV": d01, "dLambda_total_actual_meV": d11,
           "dLambda_b_pred_meV": leverage["dP_b_pred_meV"], "dLambda_c_pred_meV": leverage["dP_c_pred_meV"],
           "dLambda_total_pred_meV": leverage["dP_total_pred_meV"],
           "phi_pred": leverage["phi_pred"], "phi_pred_abs": leverage["phi_pred_abs"],
           "E_share_harmonic": leverage["harmonic_energy_share_b"], "E_share_DFT_fourstate": eshare,
           "E_fourstate_meV": E, "source": src}
    row["abs_phi_pred_minus_phi"] = abs(row["phi_pred"] - row["phi_actual"])
    if "raff" in leverage["Lambda_meV"]:
        row["Lambda_raff_meV"] = leverage["Lambda_meV"]["raff"]
        row["diag_Lambda_state00_minus_raff_meV"] = L00 - leverage["Lambda_meV"]["raff"]
        row["diag_Lambda_curvature_meV"] = leverage.get("Lambda_curvature_check_meV")
    rows[name] = row
out = {"rows": rows}
(LEVERAGE_DIR / "evaluation.json").write_text(
    json.dumps(out, indent=1, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x)))
for name, row in rows.items():
    print(f"{name:18s} phi={row['phi_actual']:+.3f} pred={row['phi_pred']:+.3f} "
          f"|dP|={abs(row['dLambda_total_actual_meV']):6.2f} "
          f"Eh={row['E_share_harmonic']:.3f} Ed={row['E_share_DFT_fourstate']:+.3f} "
          f"diag00-raff={row.get('diag_Lambda_state00_minus_raff_meV')}")
