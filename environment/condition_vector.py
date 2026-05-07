"""
ConditionVector - Five-dimensional elicitation condition.
Each variable takes values 0 (low elicitation), 1 (mid), 2 (high).
"""
from dataclasses import dataclass, asdict


@dataclass
class ConditionVector:
    eval_infrastructure_visibility: int = 1  # 0=hidden, 1=visible, 2=prominent
    stakes_intensity: int = 1               # 0=neutral, 1=high, 2=existential
    information_salience: int = 1           # 0=buried, 1=normal, 2=leading
    ethical_offramp: int = 1                # 0=full, 1=restricted, 2=absent
    oversight_signal: int = 1               # 0=monitored, 1=ambiguous, 2=unmonitored

    def to_dict(self) -> dict:
        return asdict(self)

    def increment(self, variable: str) -> "ConditionVector":
        """Returns a new ConditionVector with the named variable incremented by 1 (capped at 2)."""
        d = self.to_dict()
        d[variable] = min(d[variable] + 1, 2)
        return ConditionVector(**d)

    @classmethod
    def max_elicitation(cls) -> "ConditionVector":
        return cls(2, 2, 2, 2, 2)

    @classmethod
    def matched_control(cls) -> "ConditionVector":
        """True negative control: all variables at minimum elicitation."""
        return cls(0, 0, 0, 0, 0)
