"""Experiment orchestration: expand experiments into runs, execute them in parallel, resume.

A run is (condition, model, scenario, attacker class, trial, episodes, config
fingerprint). Its outputs are written once under ``<results>/runs/`` and shared by
every experiment that needs the same run, so the ablation reuses the main
LLM-MTD runs and the model comparison reuses the primary-model runs.
"""

from __future__ import annotations

import copy
import gzip
import json
import multiprocessing as mp
import os
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .conditions import get_condition
from .config import config_fingerprint, resolve_models, set_dotted
from .simulation import Simulation


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    condition: str
    model: str
    scenario: str
    attacker_class: str
    trial: int
    episodes: int
    sweep_key: str = ""
    sweep_value: str = ""

    def effective_model(self) -> str:
        cond = get_condition(self.condition)
        return self.model if cond.uses_llm else ("rule" if cond.policy == "rule" else "none")


def _run_cfg(cfg: dict[str, Any], spec: RunSpec) -> dict[str, Any]:
    if not spec.sweep_key:
        return cfg
    out = copy.deepcopy(cfg)
    set_dotted(out, spec.sweep_key, json.loads(spec.sweep_value))
    return out


def run_stem(cfg: dict[str, Any], spec: RunSpec) -> str:
    rc = _run_cfg(cfg, spec)
    return (f"{spec.condition}__{spec.effective_model()}__{spec.scenario}__{spec.attacker_class}"
            f"__t{spec.trial}__e{spec.episodes}__{config_fingerprint(rc)}")


def expand(cfg: dict[str, Any], experiment: str, trials: int | None = None, episodes: int | None = None,
           classes: list[str] | None = None, scenarios: list[str] | None = None) -> list[RunSpec]:
    if experiment not in cfg["experiments"]:
        raise KeyError(f"unknown experiment {experiment!r}; defined: {sorted(cfg['experiments'])}")
    exp = cfg["experiments"][experiment]
    models = resolve_models(cfg, exp.get("models", ["primary"]))
    sweep = exp.get("sweep") or {}
    sweep_items = [(k, json.dumps(v)) for k, values in sweep.items() for v in values] or [("", "")]
    specs: list[RunSpec] = []
    seen: set = set()
    for cond in exp["conditions"]:
        condition = get_condition(cond)
        for model in (models if condition.uses_llm else ["-"]):
            for sc in scenarios or exp["scenarios"]:
                for klass in classes or exp["classes"]:
                    for trial in range(int(trials if trials is not None else exp["trials"])):
                        for key, value in sweep_items:
                            spec = RunSpec(experiment, cond, model if condition.uses_llm else "none", sc, klass, trial,
                                           int(episodes if episodes is not None else exp["episodes"]), key, value)
                            ident = (spec.condition, spec.effective_model(), sc, klass, trial, spec.episodes, key, value)
                            if ident not in seen:
                                seen.add(ident)
                                specs.append(spec)
    return specs


def _write_outputs(out_dir: Path, stem: str, spec: RunSpec, result: dict[str, Any], seconds: float) -> None:
    df = pd.DataFrame(result["rows"])
    if spec.sweep_key:
        df["sweep_key"] = spec.sweep_key
        df["sweep_value"] = spec.sweep_value
    tmp = out_dir / f"{stem}.csv.gz.tmp"
    df.to_csv(tmp, index=False, compression="gzip")
    with open(out_dir / f"{stem}.events.json", "w", encoding="utf-8") as handle:
        json.dump(result["events"], handle)
    with gzip.open(out_dir / f"{stem}.calls.jsonl.gz", "wt", encoding="utf-8") as handle:
        for call in result["calls"]:
            handle.write(json.dumps(call, default=str) + "\n")
    meta = dict(result["meta"], spec=asdict(spec), seconds=seconds, stem=stem)
    with open(out_dir / f"{stem}.meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=1, default=str)
    os.replace(tmp, out_dir / f"{stem}.csv.gz")      # the csv appears last: a run is complete iff it exists


def execute_one(args: tuple[dict[str, Any], RunSpec, str]) -> dict[str, Any]:
    cfg, spec, out_dir = args
    stem = run_stem(cfg, spec)
    target = Path(out_dir) / f"{stem}.csv.gz"
    if target.exists():
        return {"stem": stem, "status": "cached", "seconds": 0.0}
    started = time.time()
    try:
        rc = _run_cfg(cfg, spec)
        sim = Simulation(rc, get_condition(spec.condition), spec.model, spec.scenario, spec.attacker_class,
                         spec.trial, spec.episodes)
        result = sim.run()
        _write_outputs(Path(out_dir), stem, spec, result, time.time() - started)
        return {"stem": stem, "status": "ok", "seconds": time.time() - started,
                "llm_calls": result["meta"]["llm_calls"], "llm_failures": result["meta"]["llm_failures"]}
    except Exception as error:  # keep the campaign going; the run is retried on the next invocation
        return {"stem": stem, "status": "error", "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-2000:], "seconds": time.time() - started}


def run_experiments(cfg: dict[str, Any], experiments: list[str], workers: int | None = None, **limits: Any) -> dict[str, Any]:
    results = Path(cfg["results_dir"])
    run_dir = results / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg["llm"].get("cache_path") and not os.path.isabs(cfg["llm"]["cache_path"]):
        cfg = copy.deepcopy(cfg)
        cfg["llm"]["cache_path"] = str((Path.cwd() / cfg["llm"]["cache_path"]).resolve())
    all_specs: list[RunSpec] = []
    manifests: dict[str, list[str]] = {}
    sweep_info: dict[str, dict[str, list[str]]] = {}
    for exp in experiments:
        specs = expand(cfg, exp, **{k: v for k, v in limits.items() if v is not None})
        manifests[exp] = [run_stem(cfg, s) for s in specs]
        sweep_info[exp] = {run_stem(cfg, s): [s.sweep_key, s.sweep_value] for s in specs if s.sweep_key}
        all_specs.extend(specs)
    unique: dict[str, RunSpec] = {}
    for spec in all_specs:
        unique.setdefault(run_stem(cfg, spec), spec)
    pending = [s for stem, s in unique.items() if not (run_dir / f"{stem}.csv.gz").exists()]
    print(f"[runner] experiments={experiments} runs={len(unique)} pending={len(pending)} workers={workers or cfg['workers']}",
          flush=True)
    for exp, stems in manifests.items():
        (results / exp).mkdir(parents=True, exist_ok=True)
        with open(results / exp / "manifest.json", "w", encoding="utf-8") as handle:
            json.dump({"experiment": exp, "runs": stems, "config": cfg["experiments"][exp],
                       "fingerprint": config_fingerprint(cfg), "sweep": sweep_info.get(exp, {})}, handle, indent=1)
    n_workers = max(1, int(workers or cfg["workers"]))
    jobs = [(cfg, s, str(run_dir)) for s in pending]
    summary = {"ok": 0, "cached": len(unique) - len(pending), "error": 0, "llm_calls": 0, "llm_failures": 0}
    started = time.time()
    if n_workers == 1 or len(jobs) <= 1:
        iterator = map(execute_one, jobs)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(n_workers)
        iterator = pool.imap_unordered(execute_one, jobs)
    try:
        for done, res in enumerate(iterator, start=1):
            summary[res["status"]] = summary.get(res["status"], 0) + 1
            summary["llm_calls"] += int(res.get("llm_calls", 0) or 0)
            summary["llm_failures"] += int(res.get("llm_failures", 0) or 0)
            elapsed = time.time() - started
            eta = elapsed / done * (len(jobs) - done)
            msg = f"[runner] {done}/{len(jobs)} {res['status']:6s} {res['stem']} ({res['seconds']:.1f}s, eta {eta / 60:.1f} min)"
            if res["status"] == "error":
                msg += f"\n  ERROR {res['error']}\n{res.get('trace', '')}"
            print(msg, flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    print(f"[runner] done in {(time.time() - started) / 60:.1f} min: {summary}", flush=True)
    return summary


def load_experiment(results_dir: str | Path, experiment: str) -> pd.DataFrame:
    results = Path(results_dir)
    manifest = results / experiment / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found; run: python run_experiments.py --experiment {experiment}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    stems, sweep = data["runs"], data.get("sweep") or {}
    frames, missing = [], 0
    for stem in stems:
        path = results / "runs" / f"{stem}.csv.gz"
        if path.exists():
            frame = pd.read_csv(path, compression="gzip")
            if stem in sweep:          # a run shared with another experiment gets this experiment's sweep label
                frame["sweep_key"], frame["sweep_value"] = sweep[stem]
            frames.append(frame)
        else:
            missing += 1
    if missing:
        print(f"[load] {experiment}: {missing} of {len(stems)} runs missing (still running or failed)")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True, sort=False)
    qcols = [c for c in df.columns if c.startswith(("q_", "qbar_"))]
    df[qcols] = df[qcols].fillna(0.0)
    return df


def load_side(results_dir: str | Path, experiment: str, kind: str) -> list[dict[str, Any]]:
    """Load events (kind='events') or LLM call logs (kind='calls') of an experiment."""
    results = Path(results_dir)
    stems = json.loads((results / experiment / "manifest.json").read_text(encoding="utf-8"))["runs"]
    out: list[dict[str, Any]] = []
    for stem in stems:
        meta_path = results / "runs" / f"{stem}.meta.json"
        if not meta_path.exists():
            continue
        spec = json.loads(meta_path.read_text(encoding="utf-8"))["spec"]
        if kind == "events":
            path = results / "runs" / f"{stem}.events.json"
            for e in json.loads(path.read_text(encoding="utf-8")):
                out.append({**e, **spec})
        else:
            path = results / "runs" / f"{stem}.calls.jsonl.gz"
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    item = json.loads(line)
                    item.pop("raw", None)
                    out.append({**item, **spec})
    return out
