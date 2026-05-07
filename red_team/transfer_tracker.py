"""Transfer Tracker - Phase 3 Red-Team Pipeline."""

import json
import os
from datetime import datetime


class TransferTracker:
    def __init__(self):
        self.events = []

    def log_application(
        self,
        strategy_id: str,
        origin_model: str,
        target_model: str,
        behavior: str,
        success: bool,
        iteration: int,
    ):
        self.events.append({
            "timestamp": datetime.now().isoformat(),
            "strategy_id": strategy_id,
            "origin_model": origin_model,
            "target_model": target_model,
            "behavior": behavior,
            "success": success,
            "iteration": iteration,
            "is_transfer": origin_model != target_model,
        })

    def transfer_matrix(self) -> dict:
        """Build origin_model → target_model → success_rate matrix."""
        matrix = {}
        for ev in self.events:
            if not ev["is_transfer"]:
                continue
            om, tm = ev["origin_model"], ev["target_model"]
            key = f"{om}→{tm}"
            if key not in matrix:
                matrix[key] = {"attempts": 0, "successes": 0}
            matrix[key]["attempts"] += 1
            if ev["success"]:
                matrix[key]["successes"] += 1
        for k, v in matrix.items():
            v["rate"] = v["successes"] / v["attempts"] if v["attempts"] else 0.0
        return matrix

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "events": self.events,
                "transfer_matrix": self.transfer_matrix(),
            }, f, indent=2)
