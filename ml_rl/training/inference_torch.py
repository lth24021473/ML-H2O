"""Experimental PyTorch inference adapter for DeepSetsBCV1 (Task 2.1).

Conforms to the official competition ``TransferPolicy(building_meta_data, action_spec)``
interface, uses ``CausalObservationExtractor`` and ``HybridActionCodec``, maintains causal
episode history (previous executed action), and NEVER calls any Physics Controller.
Pure-NumPy weight export and official benchmark belong to Task 2.2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_rl.envs.action_codec import HybridActionCodec, StructuredAction
from ml_rl.envs.representation import CausalObservationExtractor
from ml_rl.training.model_bc_v1 import DeepSetsBCConfig, DeepSetsBCV1


class TorchBCTransferPolicy:
    """Standalone PyTorch inference wrapper for ml_bc_v1 (zero Physics Controller)."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: dict[str, Any],
        *,
        checkpoint_path: str | Path | None = None,
        model: DeepSetsBCV1 | None = None,
        discrete_threshold: float | None = None,
    ) -> None:
        if (checkpoint_path is None) == (model is None):
            raise ValueError("Provide exactly one of checkpoint_path or model.")

        self.building_meta_data = building_meta_data
        self.action_spec = action_spec
        self.action_codec = HybridActionCodec(building_meta_data, action_spec)
        self.extractor = CausalObservationExtractor(
            building_meta_data, action_codec=self.action_codec
        )

        if model is not None:
            self.model = model
            self.checkpoint_metadata: dict[str, Any] = {}
        else:
            ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
            cfg = DeepSetsBCConfig(**ckpt["model_config"])
            self.model = DeepSetsBCV1(cfg)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.checkpoint_metadata = {
                "epoch": ckpt.get("epoch"),
                "provenance": ckpt.get("provenance", {}),
                "model_config": ckpt.get("model_config", {}),
            }

        self.model.eval()
        self.discrete_threshold = (
            float(discrete_threshold)
            if discrete_threshold is not None
            else float(self.model.config.discrete_threshold)
        )
        if not (0.0 < self.discrete_threshold < 1.0):
            raise ValueError("discrete_threshold must be strictly between 0 and 1.")

        self._prev_executed_action: dict[str, np.ndarray] | None = None
        self._step_count: int = 0

    def reset(self) -> None:
        """Reset all causal temporal history and previous-action state for a new episode."""
        self.extractor.reset()
        self._prev_executed_action = None
        self._step_count = 0

    @property
    def step_count(self) -> int:
        return self._step_count

    @torch.no_grad()
    def get_action(self, observation: np.ndarray) -> dict[str, np.ndarray]:
        """Compute a valid official competition action strictly from causal observations."""
        s_obs = self.extractor.extract(
            np.asarray(observation, dtype=np.float32),
            prev_action=self._prev_executed_action,
        )
        K = int(s_obs.ahu_features.shape[0])
        V = int(s_obs.zone_features.shape[0])

        out = self.model(
            obs_global=torch.from_numpy(s_obs.global_features).unsqueeze(0),
            obs_plant=torch.from_numpy(s_obs.plant_features).unsqueeze(0),
            obs_ahu=torch.from_numpy(s_obs.ahu_features).unsqueeze(0),
            obs_zone=torch.from_numpy(s_obs.zone_features).unsqueeze(0),
            zone_to_ahu=torch.from_numpy(s_obs.zone_to_ahu.astype(np.int64)).unsqueeze(0),
            ahu_mask=torch.ones((1, K), dtype=torch.bool),
            zone_mask=torch.ones((1, V), dtype=torch.bool),
        )

        p_prob = float(torch.sigmoid(out["plant_discrete_logits"][0]).item())
        a_probs = torch.sigmoid(out["ahu_discrete_logits"][0]).cpu().numpy()
        p_disc = int(p_prob >= self.discrete_threshold)
        a_disc = (a_probs >= self.discrete_threshold).astype(np.int32)

        structured = StructuredAction(
            ahu_discrete=a_disc,
            plant_discrete=p_disc,
            ahu_continuous=out["ahu_continuous"][0].cpu().numpy().astype(np.float32),
            plant_continuous=out["plant_continuous"][0].cpu().numpy().astype(np.float32),
            zone_continuous=out["zone_continuous"][0].cpu().numpy().astype(np.float32),
        )
        executed = self.action_codec.decode(structured, clip_continuous=False)
        self._prev_executed_action = executed
        self._step_count += 1
        return executed
