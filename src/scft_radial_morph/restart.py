"""Explicit host I/O for restart fields."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import numpy as np

from .problem import Problem
from .solver import Solution


def save_restart(path: str | Path, solution: Solution) -> None:
    """Atomically save the final pressure and its radial mesh metadata."""
    path = Path(path)
    fields = solution.fields_kbt
    if not isinstance(fields, np.ndarray):
        raise TypeError("Download the fields explicitly with the producer stream before host I/O")
    if solution.status != "converged":
        raise ValueError("A restart requires a converged state")
    metadata = json.dumps({"schema": "scft-restart/1", "problem": solution.problem.to_dict()})
    with NamedTemporaryFile(mode="w+b", dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez_compressed(file, metadata=metadata, fields_kbt=fields)
            file.flush()
            os.fsync(file.fileno())
            restored, check = load_restart(temporary)
            if restored.to_dict() != Problem.from_dict(json.loads(metadata)["problem"]).to_dict():
                raise ValueError("Restart metadata changed on readback")
            np.testing.assert_array_equal(check, fields)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_restart(path: str | Path) -> tuple[Problem, np.ndarray]:
    """Read a CPU pressure array and physical metadata for a warm solve."""
    with np.load(path, allow_pickle=False) as file:
        meta = json.loads(file["metadata"].item())
        if meta.get("schema") != "scft-restart/1":
            raise ValueError("Unknown restart schema")
        problem = Problem.from_dict(meta["problem"])
        fields = file["fields_kbt"]
        if (fields.shape != (len(problem.species), problem.grid.cells) or fields.dtype != np.float64
                or not np.isfinite(fields).all()):
            raise ValueError("Invalid restart pressure field")
    return problem, fields
