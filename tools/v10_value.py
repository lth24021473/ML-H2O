"""Add the optional terminal slab value model to the standalone V10 source."""

from __future__ import annotations


_SLAB_BENEFIT_METHOD = '''    def _learned_slab_benefit(
        self,
        ta: np.ndarray,
        tm: np.ndarray,
        tm_ref_z: np.ndarray,
        ca_dt: np.ndarray,
        u_ext_z: np.ndarray,
        oat_end: float,
        oat_day_max: float,
        w_elec: float,
        w_heat: float,
        remaining_steps: int,
        terminal_value_context: tuple[float, float, float],
        model: dict[str, Any],
    ) -> np.ndarray:
        """Estimate remaining-cost savings from changing only the slab state."""
        envelope_mean, oat_in_2h, oat_in_6h = terminal_value_context
        comfort_lo, comfort_hi = self.comfort_window
        air_heating = (ca_dt * np.clip(ta - comfort_lo, 0.0, 2.5)).sum(axis=1)
        air_cooling = (ca_dt * np.clip(comfort_hi - ta, 0.0, 2.5)).sum(axis=1)

        # Match ml.features.extract_value_features and the collector's labels.
        # Each row compares the same air and weather context at two slab states.
        features = np.empty((ta.shape[0], 18), dtype=np.float64)
        features[:, 0] = (ta.mean(axis=1) - comfort_lo) / 5.0
        features[:, 1] = (ta.min(axis=1) - comfort_lo) / 5.0
        features[:, 2] = (ta.max(axis=1) - comfort_hi) / 5.0
        features[:, 3] = (tm.mean(axis=1) - comfort_lo) / 5.0
        features[:, 4] = (envelope_mean - comfort_lo) / 10.0
        features[:, 5] = (oat_end - comfort_lo) / 20.0
        features[:, 6] = (oat_in_2h - oat_end) / 10.0
        features[:, 7] = (oat_in_6h - oat_end) / 10.0
        features[:, 8] = (oat_day_max - comfort_lo) / 20.0
        features[:, 9] = min(156, remaining_steps) / 156.0
        features[:, 10:12] = 0.0  # This term is used only in occupied hours.
        features[:, 12] = w_elec * 1e6
        features[:, 13] = w_heat * 1e6
        features[:, 14] = np.mean(u_ext_z / np.maximum(ca_dt, 1.0))
        features[:, 15] = air_heating * w_heat
        features[:, 16] = air_cooling * (w_elec / COOLING_COP)
        features[:, 17] = self._k_ahus

        candidate_cost = _ml_predict(features, model, clip_min=0.0)
        features[:, 3] = (tm_ref_z.mean() - comfort_lo) / 5.0
        reference_cost = _ml_predict(features, model, clip_min=0.0)
        return np.clip(reference_cost - candidate_cost, -0.06, 0.06)

'''


_VALUE_ARGUMENT = '''        terminal_value_context: tuple[float, float, float] | None = None,
'''


_VALUE_BLEND = '''            if terminal_value_context is not None:
                value_model = _ML_MODELS["value"]
                value_alpha = min(1.0, float(_TUNE["val_alpha"]))
                physical_slab_benefit = (
                    wh_bank * ((eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                    + c_cool_fut * ((eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
                )
                learned_slab_benefit = self._learned_slab_benefit(
                    ta, tm, tm_ref_z, ca_dt, u_ext_z,
                    oat_end, oat_day_max, we_end, wh_end,
                    rem_occ_steps - n_roll, terminal_value_context, value_model,
                )
                # Replace part of the physical slab benefit to avoid rewarding it twice.
                val_bank += value_alpha * (learned_slab_benefit - physical_slab_benefit)
'''


_VALUE_CONTEXT = '''        terminal_value_context = None
        if (
            int(_TUNE["use_ml_val"])
            and float(_TUNE["val_alpha"]) > 0.0
            and _ML_MODELS.get("value", {}).get("kind", "none") != "none"
            and ctx["mode"] == "COMFORT"
            and comfort_end
            and h_roll > 0
            and ctx["rem_occ_steps"] > h_roll + 2
            and self.step_count >= 60
        ):
            outdoor_forecast = self._forecast_oat_seq(oat_k, h_roll + 72, max_delta=12.0)
            terminal_value_context = (
                float(self._ml_envelope_temp[z_idx].mean()),
                float(outdoor_forecast[h_roll + 23]),
                float(outdoor_forecast[h_roll + 71]),
            )
'''


def _replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"V10 value source anchor must occur once: {old!r}")
    return source.replace(old, new, 1)


def transform(source: str) -> str:
    """Wire the learned slab term into V9's occupied-hours candidate rollout."""
    rollout_start = "    def _rollout_future_closed_loop(\n"
    source = _replace_once(source, rollout_start, _SLAB_BENEFIT_METHOD + rollout_start)
    argument_anchor = "        oat_day_max: float = 290.0,\n"
    source = _replace_once(source, argument_anchor, argument_anchor + _VALUE_ARGUMENT)
    bank_anchor = "            total_fut -= val_bank\n"
    source = _replace_once(source, bank_anchor, _VALUE_BLEND + bank_anchor)
    call_anchor = "        roll_fut, roll_tw = self._rollout_future_closed_loop(\n"
    source = _replace_once(source, call_anchor, _VALUE_CONTEXT + call_anchor)
    keyword_anchor = "            is_cold_all_day=is_cold_all_day, oat_day_max=oat_day_max,\n"
    return _replace_once(
        source,
        keyword_anchor,
        keyword_anchor + "            terminal_value_context=terminal_value_context,\n",
    )
