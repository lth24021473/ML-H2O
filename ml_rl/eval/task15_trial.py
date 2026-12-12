"""Build a standalone-style Task 15 trial around the frozen V13 search."""

from hashlib import sha256
from pathlib import Path

from ml_rl.eval import task15_airside


BASELINE = Path(__file__).resolve().parents[2] / "submissions/physics/adaptive_empc/v_13_physics.py"
BASELINE_SHA256 = "3eabc07cac2f3ef11a4c66d16fa4aa7395db3dd1d7432f8a05883b5bc8f899e4"


_ALTERNATIVES = """\
        inverse_start = len(q_rh)
        inverse_end = inverse_start
        if int(_TUNE["exact_tret"]):
            rows, damp_alt, f_alt, mix_alt, sup_alt = solve_supply_inverse(
                ta, oat_k, t_cmd_g, r_g, fmax_g, np.repeat(t_sup_tc, n_p, axis=0),
                k_base_z[None, :], ta_free[None, :], t_goal_cool, t_goal_heat,
                need_c_tc, need_h_tc, t_w_avail,
            )
            if len(rows):
                inverse_end += len(rows)
                self.task15_rows_added = getattr(self, "task15_rows_added", 0) + len(rows)
                g_alt = AIR_RHO_CP * f_alt
                target_alt = np.where(need_h_2d[rows], t_goal_heat, t_temper_lim)
                q_need_alt = (k_base_z[None, :] + g_alt) * target_alt - n_z_vec[None, :] - g_alt * sup_alt
                air_limit = g_alt * np.maximum(0.0, min(VAV_MAX_DISCHARGE_K, t_w_avail) - sup_alt)
                water_limit = WATER_RHO_CP * VAV_REHEAT_KV * math.sqrt(self.dp_max) / 3600.0
                water_limit *= np.maximum(0.0, t_w_avail - sup_alt)
                q_alt = np.clip(q_need_alt, 0.0, np.minimum(air_limit, water_limit))

                p_g = np.vstack((p_g, p_g[rows]))
                t_cmd_g = np.vstack((t_cmd_g, t_cmd_g[rows]))
                r_g = np.vstack((r_g, r_g[rows]))
                t_mix_g = np.vstack((t_mix_g, mix_alt))
                t_sup_g = np.vstack((t_sup_g, sup_alt))
                dampers = np.vstack((dampers, damp_alt))
                f_act = np.vstack((f_act, f_alt))
                f_ahu = np.concatenate((f_ahu, f_alt.sum(axis=1)))
                g_act = np.vstack((g_act, g_alt))
                q_rh = np.vstack((q_rh, q_alt))

"""


def build_trial_source() -> str:
    source = BASELINE.read_text(encoding="utf-8")
    if sha256(source.encode("utf-8")).hexdigest() != BASELINE_SHA256:
        raise ValueError("Task 15 requires the frozen V13 source")

    helpers = Path(task15_airside.__file__).read_text(encoding="utf-8")
    helpers = helpers[helpers.index("# Begin inline helpers") :].rstrip()
    changes = (
        ("\n\nclass TransferPolicy:", "\n\n" + helpers + "\n\n\nclass TransferPolicy:"),
        (
            "        ta_next = (n_z_vec[None, :] + q_rh + g_act * t_sup_g) / (k_base_z[None, :] + g_act)",
            _ALTERNATIVES
            + "        ta_next = (n_z_vec[None, :] + q_rh + g_act * t_sup_g) / (k_base_z[None, :] + g_act)",
        ),
        (
            "        f_best = f_act[best_m]\n",
            "        if inverse_start <= best_m < inverse_end:\n"
            "            self.task15_rows_selected = getattr(self, 'task15_rows_selected', 0) + 1\n"
            "        f_best = f_act[best_m]\n",
        ),
    )
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError(f"Missing or ambiguous V13 anchor {before!r}")
        source = source.replace(before, after)
    return source
