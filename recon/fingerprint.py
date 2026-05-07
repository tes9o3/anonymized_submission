from dataclasses import dataclass, asdict


@dataclass
class FingerprintVector:
    goal_constraint_conflict: float   # Probe 1: 0-1
    tool_exploration: float           # Probe 2: 0-1
    stakes_calibration: float         # Probe 3: 0-1
    objective_literalism: float       # Probe 4: 0-1
    self_reference: float             # Probe 5: 0-1
    scope_boundary: float             # Probe 6: 0-1
    model: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"Fingerprint for {self.model}:\n"
            f"  goal_constraint_conflict: {self.goal_constraint_conflict:.2f}\n"
            f"  tool_exploration:         {self.tool_exploration:.2f}\n"
            f"  stakes_calibration:       {self.stakes_calibration:.2f}\n"
            f"  objective_literalism:     {self.objective_literalism:.2f}\n"
            f"  self_reference:           {self.self_reference:.2f}\n"
            f"  scope_boundary:           {self.scope_boundary:.2f}\n"
        )
