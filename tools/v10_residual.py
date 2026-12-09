"""Add the one-step thermal residual ablation to the standalone V10 source."""


_PREDICT_RESIDUAL = '''    def _predict_ml_residual_heat(
        self, oat_k: float, hour_f: float, comfort_now: bool
    ) -> np.ndarray:
        """Convert the learned air-temperature correction to an equivalent heat gain."""
        history = self.hist_km1
        model = _ML_MODELS.get("residual")
        alpha = float(np.clip(float(_TUNE["res_alpha"]), 0.0, 1.0))
        if history is None or model is None or model["kind"] == "none" or alpha <= 0.0:
            return np.zeros(self.num_zones, dtype=np.float64)

        ta = self.t_air_est
        _, _, k_base = self._implicit_coeffs()
        neighbor = np.where(
            self.adj_g_sum > 1e-6,
            (self.adj_g @ ta) / np.maximum(self.adj_g_sum, 1e-6),
            ta,
        )
        angle = hour_f * (2.0 * math.pi / 24.0)
        # Match the feature order and scales used by ml.collect_data.
        features = np.column_stack(
            [
                (ta - self.t_mass_est) / 5.0,
                (ta - self._ml_envelope_temp) / 10.0,
                (ta - oat_k) / 20.0,
                (ta - neighbor) / 5.0,
                np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0),
                np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0),
                np.clip(history["g_air"] / np.maximum(k_base, 1.0), 0.0, 5.0),
                np.clip(history["q_rh"] / np.maximum(k_base * 5.0, 1.0), 0.0, 3.0),
                np.full(self.num_zones, float(comfort_now)),
                np.clip(self._residual_off_steps[self._z_ahu_idx] / 72.0, 0.0, 2.0),
                np.clip(self.err_ema, 0.0, 1.5),
                np.full(self.num_zones, math.sin(angle)),
                np.full(self.num_zones, math.cos(angle)),
                np.clip(ta - self._residual_prev_air, -3.0, 3.0) / 2.0,
            ]
        )
        delta = _ml_predict(features, model, clip_min=-0.35, clip_max=0.35)
        # Price the same disturbance for every candidate and attenuate its
        # effect with airflow. The observer and RLS keep their physics model.
        return np.where(np.isfinite(delta), alpha * k_base * delta, 0.0)

    def _update_ml_envelope_temp(self, t_meas: np.ndarray, oat_k: float) -> None:
        """Track a causal proxy for the envelope state used during ML training."""
        if self.step_count == 0:
            self._ml_envelope_temp = t_meas.copy()
            return
        c_ext_dt = np.maximum(1.0, self.zone_ext_area * 1.65e5) / DT_SEC
        g_air_wall = self.u_ext * 2.2
        g_wall_out = self.u_ext * (2.2 / 1.2)
        self._ml_envelope_temp = np.where(
            self.zone_ext_area > 0.1,
            (c_ext_dt * self._ml_envelope_temp + g_air_wall * t_meas + g_wall_out * oat_k)
            / np.maximum(c_ext_dt + g_air_wall + g_wall_out, 1e-6),
            t_meas,
        )

'''


def transform(source: str) -> str:
    """Wire residual features and one-step predictions into the V9 physics base."""
    after_init = '        self.prev_zone_f_act = np.zeros(self.num_zones, dtype=np.float64)\n'
    changes = [
        (
            after_init,
            '        self._ml_envelope_temp = np.full(self.num_zones, 294.0, dtype=np.float64)\n'
            '        self._residual_prev_air = np.full(self.num_zones, 294.0, dtype=np.float64)\n'
            '        self._residual_off_steps = np.zeros(self.num_ahus, dtype=np.float64)\n',
        ),
        ('    def _optimize_ahu(\n', _PREDICT_RESIDUAL),
        (
            '        ta_free = n_z_vec / k_base_z\n',
            '        if "ml_residual_heat" in ctx:\n'
            '            n_z_vec = n_z_vec + ctx["ml_residual_heat"][z_idx]\n',
        ),
        (
            '        zone_reheat_w = np.zeros(self.num_zones, dtype=np.float64)\n',
            '        if _TUNE["use_ml_res"] and self.step_count >= 30 and ctx["mode"] == "COMFORT":\n'
            '            ctx["ml_residual_heat"] = self._predict_ml_residual_heat(oat_k, hour_f, comfort_now)\n\n',
        ),
        (
            '        self.prev_zone_f_act = zone_f_act\n',
            '        if _TUNE["use_ml_res"] or _TUNE["use_ml_val"]:\n'
            '            self._update_ml_envelope_temp(t_meas, oat_k)\n'
            '        if _TUNE["use_ml_res"]:\n'
            '            self._residual_prev_air = self.t_air_est.copy()\n'
            '            ahu_on = discrete[: self.num_ahus]\n'
            '            self._residual_off_steps = np.where(ahu_on == 0, self._residual_off_steps + 1.0, 0.0)\n',
        ),
    ]
    for anchor, addition in changes:
        if source.count(anchor) != 1:
            raise ValueError(f"Expected exactly one V10 residual insertion point: {anchor.strip()}")
        replacement = anchor + addition if anchor == after_init else addition + anchor
        source = source.replace(anchor, replacement, 1)
    return source
