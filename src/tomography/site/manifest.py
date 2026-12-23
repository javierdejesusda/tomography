"""Resolves which committed run stands for an experiment and a model.

Results live at `results/<experiment>/<model>/<config hash>/`. Most cells
hold one run; the exceptions are named here, each with its rule, and any
other second hash fails the build instead of picking one silently.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

from tomography.site import store

LATEST = frozenset({"c2", "c4", "c5", "m1", "p7"})
P1_DEFAULT_METHOD = "logistic"
P9D_DEFAULT_TEMPLATE = "fewshot"
R8_DEFAULT_TASK = "obqa"
I1_DEFAULT_STAGE = "mechanism"
I1_LATEST_STAGE = "mechanism"
I2_DEFAULT_STAGE = "fit"
I3_DEFAULT_STAGE = "gate"
M3_DEFAULT_CELL_SETS = "prompt"
M3_DEFAULT_LOGISTIC_C = "0.01,0.1,1,10"
M3_DEFAULT_CELL_HEAD = "linear"
M5_DEFAULT_ALPHAS = "100000,10000,1000,100,10,1,0.1"
MODEL_FREE = "none"


class AmbiguousRunError(ValueError):
    """Raised when a cell holds several runs and no rule picks one."""


@dataclasses.dataclass(frozen=True)
class RunInfo:
    """One run directory with the fields the rules read.

    Attributes:
        path: Run directory.
        config: Parsed `config.json` (or the config stored in `meta.json`).
        started_at: ISO start time from `meta.json`, empty when missing.
    """

    path: Path
    config: dict[str, Any]
    started_at: str


def _load(path: Path) -> RunInfo:
    meta: dict[str, Any] = {}
    meta_file = path / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    config_file = path / "config.json"
    if config_file.is_file():
        config = json.loads(config_file.read_text(encoding="utf-8"))
    else:
        config = meta.get("config", {})
    return RunInfo(path, config, str(meta.get("started_at") or ""))


def _n_tasks(run: RunInfo) -> int:
    return len(run.config.get("tasks") or [])


def _most_tasks(runs: list[RunInfo]) -> list[RunInfo]:
    """Keeps the runs that read the most tasks."""
    most = max(map(_n_tasks, runs), default=0)
    return [r for r in runs if _n_tasks(r) == most]


def _latest(runs: list[RunInfo]) -> list[RunInfo]:
    """Keeps the runs that started last.

    A tie, or a run with no start time, keeps the tied or all runs, so the
    cell stays ambiguous instead of picking one silently.
    """
    if any(not r.started_at for r in runs):
        return runs
    last = max(r.started_at for r in runs)
    return [r for r in runs if r.started_at == last]


def _only_task(runs: list[RunInfo], task: str) -> list[RunInfo]:
    """Keeps the runs that read `task` and no other task."""
    return [r for r in runs if r.config.get("tasks") == [task]]


def _grid(values: str) -> list[float]:
    """Parses a comma separated grid of numbers, such as "0.01,0.1,1,10"."""
    return [float(v) for v in values.split(",")]


class Manifest:
    """Finds the run that stands for an experiment on a model.

    Attributes:
        root: The `results/` directory.
    """

    def __init__(self, root: Path) -> None:
        """Creates a manifest.

        Args:
            root: The `results/` directory.
        """
        self.root = root

    def experiments(self) -> list[str]:
        """Lists the experiment ids that have a directory.

        Returns:
            Sorted experiment ids.
        """
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def models(self, exp: str) -> list[str]:
        """Lists the model directories of an experiment, in paper order.

        Every subdirectory counts, whether or not it holds a run.

        Args:
            exp: Experiment id.

        Returns:
            Checkpoint keys.
        """
        base = self.root / exp
        if not base.is_dir():
            return []
        found = [p.name for p in base.iterdir() if p.is_dir()]
        return sorted(found, key=store.model_rank)

    def checkpoints(self) -> list[str]:
        """Lists the checkpoints of every experiment, in paper order.

        Model-free runs (`MODEL_FREE`) are not checkpoints and are skipped.

        Returns:
            Checkpoint keys found under any experiment.
        """
        found = {
            m
            for e in self.experiments()
            for m in self.models(e)
            if m != MODEL_FREE
        }
        return sorted(found, key=store.model_rank)

    def runs(self, exp: str, model: str) -> list[RunInfo]:
        """Lists every run directory of a cell, sorted by directory name.

        The directory names are hashes, so the order carries no age.

        Args:
            exp: Experiment id.
            model: Checkpoint key.

        Returns:
            The runs, possibly empty.
        """
        cell = self.root / exp / model
        if not cell.is_dir():
            return []
        return [_load(p) for p in sorted(cell.iterdir()) if p.is_dir()]

    def run(self, exp: str, model: str, **select: str) -> Path | None:
        """Resolves the run directory of a cell.

        The rule per experiment: `p1` keeps the runs of the selected method
        (logistic by default) and, if several remain, those with the most
        tasks; `p9d` keeps the runs of the selected template; `m2` skips the
        shuffled-only runs (`reader_series` false), which only supplement a
        full run; `r8` keeps the run of the selected task (OpenBookQA by
        default), since it runs one task per run; `m3` keeps the runs of the
        selected cell sets (`prompt` by default) and then the run of the
        selected task alone or, with no task selected, those with the most
        tasks; the latest run (by start time) is taken for the experiments in
        `LATEST`; `i1` keeps the run of the selected stage (`mechanism` by
        default, since every checkpoint of the study has a mechanism run) and,
        of several mechanism runs, the latest
        (a rerun at the frozen commit supersedes an earlier one); a tie or a
        run with no start time leaves the latest rule ambiguous; `i2` keeps
        the run of the selected stage (`fit` by default, since every
        checkpoint of the study has a fit run); `i3` keeps the run of the
        selected stage (`gate` by default, since Stage A stopped at its gate);
        any other cell must hold one run. The `m3`
        rule first keeps the runs of the selected `logistic_c` grid (the
        default grid unless another is selected), so a run of a wider grid
        never stands in for the default one, and of the selected `cell_head`
        (`linear` unless another is selected; a run with no such field is
        linear). It keeps the runs of the selected `poolings` or, with none
        selected, skips the runs whose poolings include `flat`. The `m5` rule
        skips the pilot runs (`pilot_draws` set) and keeps the runs of the
        selected `alphas` grid (the 7-point default grid unless another is
        selected), so an earlier run of another grid never stands in for it.

        Args:
            exp: Experiment id.
            model: Checkpoint key.
            **select: `method` for `p1`, `template` for `p9d`, `stage` for
                `i1` (`0`, `1`, `mechanism` or `summary`), for `i2`
                (`prepare`, `pilot`, `fit` or `analysis`) and for `i3`
                (`prepare`, `pilot`, `fit`, `gate` or `analysis`), `task` for
                `r8`, and `cell_sets` (comma separated, in config order),
                `logistic_c` (comma separated numbers, in config order),
                `cell_head`, `poolings` (comma separated, in config order)
                and `task` for `m3`, and `alphas` (comma separated
                numbers, in config order) for `m5`.

        Returns:
            The run directory, or None when the cell has no matching run.

        Raises:
            AmbiguousRunError: If several runs remain after the rule.
        """
        runs = self.runs(exp, model)
        if exp == "p1":
            method = select.get("method", P1_DEFAULT_METHOD)
            runs = _most_tasks(
                [r for r in runs if r.config.get("method") == method]
            )
        elif exp == "p9d":
            template = select.get("template", P9D_DEFAULT_TEMPLATE)
            runs = [r for r in runs if r.config.get("template") == template]
        elif exp == "m2":
            runs = [r for r in runs if r.config.get("reader_series", True)]
        elif exp == "i1":
            stage = str(select.get("stage", I1_DEFAULT_STAGE))
            runs = [r for r in runs if str(r.config.get("stage")) == stage]
            if stage == I1_LATEST_STAGE:
                runs = _latest(runs)
        elif exp == "i2":
            stage = select.get("stage", I2_DEFAULT_STAGE)
            runs = [r for r in runs if r.config.get("stage") == stage]
        elif exp == "i3":
            stage = select.get("stage", I3_DEFAULT_STAGE)
            runs = [r for r in runs if r.config.get("stage") == stage]
        elif exp == "r8":
            runs = _only_task(runs, select.get("task", R8_DEFAULT_TASK))
        elif exp == "m3":
            sets = select.get("cell_sets", M3_DEFAULT_CELL_SETS).split(",")
            grid = _grid(select.get("logistic_c", M3_DEFAULT_LOGISTIC_C))
            head = select.get("cell_head", M3_DEFAULT_CELL_HEAD)
            runs = [
                r
                for r in runs
                if r.config.get("cell_sets") == sets
                and [float(c) for c in r.config.get("logistic_c", [])] == grid
                and r.config.get("cell_head", "linear") == head
            ]
            if "poolings" in select:
                poolings = select["poolings"].split(",")
                runs = [r for r in runs if r.config.get("poolings") == poolings]
            else:
                runs = [
                    r
                    for r in runs
                    if "flat" not in r.config.get("poolings", [])
                ]
            if "task" in select:
                runs = _only_task(runs, select["task"])
            else:
                runs = _most_tasks(runs)
        elif exp == "m5":
            alphas = _grid(select.get("alphas", M5_DEFAULT_ALPHAS))
            runs = [
                r
                for r in runs
                if r.config.get("pilot_draws") is None
                and [float(a) for a in r.config.get("alphas", [])] == alphas
            ]
        elif exp in LATEST:
            runs = _latest(runs)
        if not runs:
            return None
        if len(runs) > 1:
            names = ", ".join(r.path.name for r in runs)
            raise AmbiguousRunError(f"{exp}/{model} holds {names}")
        return runs[0].path
