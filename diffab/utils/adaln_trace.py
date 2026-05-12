import csv
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


def _tensor_stats(x: torch.Tensor) -> Dict[str, float]:
    x = x.detach()
    if x.numel() == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "mean_abs": float("nan"),
            "rms": float("nan"),
        }
    x = x.float()
    return {
        "mean": x.mean().item(),
        "std": x.std(unbiased=False).item(),
        "min": x.min().item(),
        "max": x.max().item(),
        "mean_abs": x.abs().mean().item(),
        "rms": torch.sqrt((x * x).mean()).item(),
    }


@dataclass
class AdaLNTraceRecorder:
    """
    Records AdaLN shift/scale/gate statistics over sampling (CSV rows keyed by t, layer, kind).
    """

    rows: List[Dict[str, Any]] = field(default_factory=list)

    def log(
        self,
        *,
        t: Optional[int],
        beta: Optional[float],
        layer: str,
        kind: str,
        shift: torch.Tensor,
        scale: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
    ) -> None:
        row: Dict[str, Any] = {
            "t": int(t) if t is not None else "",
            "beta": float(beta) if beta is not None else "",
            "layer": layer,
            "kind": kind,
        }
        for k, v in _tensor_stats(shift).items():
            row[f"shift_{k}"] = v
        for k, v in _tensor_stats(scale).items():
            row[f"scale_{k}"] = v
        if gate is not None:
            for k, v in _tensor_stats(gate).items():
                row[f"gate_{k}"] = v
        self.rows.append(row)

    def to_csv(self, path: str) -> None:
        if len(self.rows) == 0:
            return
        # Union keys: common columns first, then sorted extras
        common = ["t", "beta", "layer", "kind"]
        extra_keys = sorted({k for r in self.rows for k in r.keys() if k not in common})
        fieldnames = common + extra_keys
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self.rows:
                writer.writerow(r)

