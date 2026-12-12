"""Isolate the effect of candidate membership on V13's terminal credit."""

from hashlib import sha256

from ml_rl.eval import task15_trial


_PATH = task15_trial.BASELINE
_SHA256 = task15_trial.BASELINE_SHA256

_TRACE_BANK = """\
            if _TASK16_TRACE is not None:
                cool_mass = d_tm_c if int(_TUNE["sym_bank_v9"]) else bank_tm_c
                cooling_capacity_w = (
                    (eta_air_c * ca_dt)[None, :] * bank_c
                    + (eta_mass_c * cm_dt_z)[None, :] * cool_mass
                ).sum(axis=1)
                bank_trace.update(
                    terminal_active=True, shared_flag=bool(shared_free),
                    row_flags=row_free.tolist(), row_mean_return_k=row_return.tolist(),
                    oat_end_k=oat_end, cooling_credit=(c_cool_fut * cooling_capacity_w).tolist(),
                    terminal_credit=val_bank.tolist(),
                )
"""

_TRACE_CHOICE = """\
        if _TASK16_TRACE is not None:
            _TASK16_TRACE[-1].update(
                ahu_idx=a_idx, mode=ahu_mode, preprune_rows=m_all,
                candidate_idx=cand_idx.tolist(), scores_on=total_cost_cand.tolist(),
                score_off=cost_off, winner_index=best_m, selected_on=bool(choose_on),
                future_cost=roll_fut.tolist(),
            )

"""


def build_trial_source(*, instrument=True, hvac_inverse=False) -> str:
    """Use the V13 equal-zone return approximation separately for every row."""
    source = _PATH.read_text(encoding="utf-8")
    if sha256(source.encode("utf-8")).hexdigest() != _SHA256:
        raise ValueError("Task 16 requires the frozen V13 source")
    if hvac_inverse:
        source = task15_trial.build_trial_source()

    legacy = (
        "            t_ret_end = float(ta.sum() / (m_cnt * n_z))\n"
        "            t_mix_end = MAX_RECIRCULATION * t_ret_end + (1.0 - MAX_RECIRCULATION) * oat_end\n"
        "            cool_free = (t_ret_end - oat_end) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA) and (t_mix_end <= 286.15)\n"
    )
    rowwise = (
        "            row_return = ta.mean(axis=1)\n"
        "            row_mix = MAX_RECIRCULATION * row_return + (1.0 - MAX_RECIRCULATION) * oat_end\n"
        "            row_free = ((row_return - oat_end) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)) & (row_mix <= 286.15)\n"
    )
    flags = rowwise + "            cool_free = row_free\n"
    if instrument:
        flags = rowwise + legacy + (
            "            shared_free = cool_free\n"
            "            if _TASK16_VARIANT == 'rowwise':\n"
            "                cool_free = row_free\n"
        )

    cold = "c_cool_fut = 0.0 if cool_free else (we_end / COOLING_COP)"
    mild = (
        "                    c_cool_fut = (\n"
        "                        ((0.18 if oat_day_max > float(hi.mean()) - 2.0 else 0.05) * (we_end / COOLING_COP))\n"
        "                        if cool_free\n"
        "                        else 0.85 * (we_end / COOLING_COP)\n"
        "                    )"
    )
    mild_rowwise = (
        "                    econ_fraction = 0.18 if oat_day_max > float(hi.mean()) - 2.0 else 0.05\n"
        "                    c_cool_fut = np.where(cool_free, econ_fraction, 0.85) * (we_end / COOLING_COP)"
    )
    changes = [
        (legacy, flags, 1),
        (cold, "c_cool_fut = np.where(cool_free, 0.0, we_end / COOLING_COP)", 2),
        (mild, mild_rowwise, 2),
    ]
    if instrument:
        changes.extend((
            ("\n\nclass TransferPolicy:",
             "\n\n_TASK16_VARIANT = 'baseline'\n_TASK16_TRACE = []\n\n\nclass TransferPolicy:", 1),
            ("        m_cnt = ta_start.shape[0]\n        if n_roll <= 0:",
             "        m_cnt = ta_start.shape[0]\n"
             "        if _TASK16_TRACE is not None:\n"
             "            bank_trace = dict(terminal_active=False, shared_flag=None, row_flags=[],\n"
             "                              row_mean_return_k=[], oat_end_k=None, cooling_credit=[], terminal_credit=[])\n"
             "            _TASK16_TRACE.append(bank_trace)\n"
             "        if n_roll <= 0:", 1),
            ("            total_fut -= val_bank", _TRACE_BANK + "            total_fut -= val_bank", 1),
            ("        if not choose_on:\n            return {",
             _TRACE_CHOICE + "        if not choose_on:\n            return {", 1),
        ))
    for before, after, count in changes:
        if source.count(before) != count:
            raise ValueError(f"Missing or ambiguous Task 16 source anchor {before!r}")
        source = source.replace(before, after)
    return source
