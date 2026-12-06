"""Build the standalone v_11 submission from the reviewed v_10 policy."""
from __future__ import annotations

import argparse
from pathlib import Path

from ml import ML_SUBMISSIONS_DIR
from ml.build_submission import check_ast_imports


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ML_SUBMISSIONS_DIR / "v_10.py"
DEFAULT_OUT = ML_SUBMISSIONS_DIR / "v_11.py"


def build_v11(base_policy: Path = DEFAULT_BASE, out_path: Path = DEFAULT_OUT) -> Path:
    src = base_policy.read_text(encoding="utf-8")
    src = src.replace('V10_TUNE', 'V11_TUNE')
    src = src.replace('"use_shoulder_opt": 0,  # Extra shoulder anti-fight T_sup grid points',
                      '"use_shoulder_opt": 1,  # v11: test shoulder anti-fight candidates')
    src = src.replace('"use_fine_p": 0,        # Extra static-pressure grid points',
                      '"use_fine_p": 0,        # Extra static-pressure grid points\n'
                      '    "preheat_delay": 0,    # Keep v10 wake-up until delayed-start ablation wins broadly.\n'
                      '    "occupancy_prob": 0,   # Candidate startup probability weighting; enable only after ablation.\n'
                      '    "preheat_gate_530": 0, # Candidate hard AHU start floor at 05:30.\n'
                      '    "occupancy_zero": 0,   # Candidate zero-occupancy comfort gate.\n')
    src = src.replace('"use_shoulder_opt": 1,  # v11: test shoulder anti-fight candidates',
                      '"use_shoulder_opt": 0,  # Candidate anti-fight search; enable only after ablation')
    src = src.replace('Deep-Freeze Thaw EMPC (v10)', 'Deep-Freeze Thaw EMPC (v11)')
    src = src.replace('    name = "v_10"', '    name = "v_11"')
    old_unocc = '            unocc_steps = max(0, steps_to_6am - 2)'
    new_unocc = ('            unocc_steps = max(0, steps_to_6am - (0 if int(_TUNE["preheat_delay"]) else 2))')
    if src.count(old_unocc) != 1:
        raise ValueError("Could not find unique v10 preheat lookahead anchor")
    src = src.replace(old_unocc, new_unocc)
    old_force = '''                            force_cold = (cold_def > 7.0) and (
                                steps_to_6am <= max(6, int(math.ceil(cold_def * 0.90)))
                            )
                            should_start = (j_start <= j_wait) or force_cold'''
    new_force = '''                            force_cold = (not int(_TUNE["preheat_delay"])) and (cold_def > 7.0) and (
                                steps_to_6am <= max(6, int(math.ceil(cold_def * 0.90)))
                            )
                            should_start = (j_start <= j_wait) or force_cold'''
    if src.count(old_force) != 1:
        raise ValueError("Could not find unique force_cold anchor")
    src = src.replace(old_force, new_force)
    old_thaw_gate = '                if (cold_def > 16.0) and (150.0 < mins_to_thaw_m <= thaw_win):'
    new_thaw_gate = '''                if (
                    (cold_def > 16.0)
                    and (150.0 < mins_to_thaw_m <= thaw_win)
                    and (not int(_TUNE["preheat_gate_530"]) or mins_to_thaw_m <= 30.0)
                ):'''
    if src.count(old_thaw_gate) != 1:
        raise ValueError("Could not find unique deep-freeze preheat gate anchor")
    src = src.replace(old_thaw_gate, new_thaw_gate)
    old_pre_gate = '                if (mins_to_morning <= eff_max_win) and (ahu_has_heat or cool_mask[zi].any()):'
    new_pre_gate = '''                if (
                    (mins_to_morning <= eff_max_win)
                    and (ahu_has_heat or cool_mask[zi].any())
                    and (not int(_TUNE["preheat_gate_530"]) or mins_to_morning <= 30.0)
                ):'''
    if src.count(old_pre_gate) != 1:
        raise ValueError("Could not find unique standard preheat gate anchor")
    src = src.replace(old_pre_gate, new_pre_gate)
    old_occ = '''        occ_weight = np.full(self.num_zones, w_occ, dtype=np.float64)
        h_steps = min(int(_TUNE["horizon"]), rem_occ_steps)'''
    new_occ = '''        occ_weight = np.full(self.num_zones, w_occ, dtype=np.float64)
        if (
            int(_TUNE["occupancy_prob"])
            and not has_people
            and not self.workday_seen_occ
            and self.workday_zero_occ_steps <= 2
            and hour_f < self.morning_start_hour + 0.25
        ):
            # Each estimated occupant independently transitions from away to work
            # with the simulator's measured per-step arrival probability.
            p_any = 1.0 - (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** max(1, self.est_total_occ)
            occ_weight *= float(np.clip(p_any, 0.0, 1.0))
        h_steps = min(int(_TUNE["horizon"]), rem_occ_steps)'''
    if src.count(old_occ) != 1:
        raise ValueError("Could not find unique occupancy weighting anchor")
    new_occ += '''
        if int(_TUNE["occupancy_zero"]) and not has_people and not self.workday_seen_occ:
            # No comfort regret is charged at this step when the occupancy observation is zero.
            occ_weight.fill(0.0)'''
    src = src.replace(old_occ, new_occ)
    if '"preheat_delay": 0' not in src or '"occupancy_prob": 0' not in src or '"occupancy_zero": 0' not in src:
        raise ValueError("v11 tune controls were not inserted")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    imports = check_ast_imports(out_path)
    print(f"[BUILD] Wrote {out_path} ({out_path.stat().st_size} bytes; {len(src.splitlines())} lines); imports={imports}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-policy", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build_v11(args.base_policy, args.out)


if __name__ == "__main__":
    main()
