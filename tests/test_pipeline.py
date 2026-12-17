"""Tests of the LLM interface (parser, Claude CLI path via a test double), the simulation and the runner."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from llm_mtd.conditions import CONDITIONS, get_condition
from llm_mtd.config import load_config
from llm_mtd.llm.client import LLMClient, LLMError
from llm_mtd.llm.parser import extract_json, parse_decision
from llm_mtd.llm.prompts import output_schema
from llm_mtd.runner import expand, load_experiment, run_experiments
from llm_mtd.simulation import Simulation

ROOT = Path(__file__).resolve().parent.parent
FAKE = str(ROOT / "tests" / "fake_claude.py")


@pytest.fixture()
def fake_cli(monkeypatch):
    monkeypatch.setenv("CLAUDE_CLI_PATH", FAKE)
    monkeypatch.delenv("FAKE_CLAUDE_MODE", raising=False)
    return FAKE


# ------------------------------------------------------------------ parser
def test_parse_array_and_mapping_forms():
    active, pool = ["GD1", "GD2", "GD3"], ["GD4", "GD5"]
    raw = json.dumps({"macro_policy": [{"strategy": "GD1", "weight": 2}, {"strategy": "GD9", "weight": 5}],
                      "mutation": [{"from": "GD1", "to": "GD2", "rate": 0.05}, {"from": "GD1", "to": "GD4", "rate": 0.1}],
                      "promote": "GD4", "demote": "GD3", "context_tags": ["recon_lateral", "nonsense"], "rationale": "x"})
    d = parse_decision(raw, active, pool, trigger=True)
    assert d.sigma == {"GD1": 1.0, "GD2": 0.0, "GD3": 0.0}
    assert d.mutation == {("GD1", "GD2"): 0.05}
    assert (d.promote, d.demote, d.tags) == ("GD4", "GD3", ["recon_lateral"])
    d2 = parse_decision('{"macro_policy": {"GD2": 1, "GD3": 1}, "promote": "GD4"}', active, pool, trigger=False)
    assert d2.sigma["GD2"] == 0.5 and d2.promote is None


def test_extract_json_from_fenced_text():
    assert extract_json('Sure.\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('noise {"a": {"b": 2}} tail') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_schema_enums():
    schema = output_schema(["GD1", "GD2"], ["GD5"], trigger=False)
    assert schema["properties"]["promote"]["enum"] == ["none"]
    schema = output_schema(["GD1", "GD2"], ["GD5"], trigger=True, theta_mutation=True)
    assert "GD5" in schema["properties"]["promote"]["enum"] and "theta_mutation" in schema["required"]


# ------------------------------------------------------------------ Claude CLI path (test double)
def test_claude_cli_client_with_fake(fake_cli):
    client = LLMClient("claude_cli", "haiku", timeout_seconds=30)
    assert client.preflight()["ok"]
    cfg = load_config(overrides=["llm.provider=mock"])
    sim = Simulation(cfg, get_condition("rule_ctrl"), "haiku", "sc1_sensor_entry", "A1", 0, 3)
    sim.run()
    from llm_mtd import game
    from llm_mtd.strategies import ATTACK_IDS
    A, B, grid = game.payoff_matrices(sim.security, ATTACK_IDS, sim.dstate.defenses(), "P1.S1", 0.8)
    summary = sim._summary(4, "P1.S1", True, A, B, grid, sim.attacker.p @ B)
    active = [a["id"] for a in summary["active"]]
    pool = [p["id"] for p in summary["pool"]]
    client.json_schema = output_schema(active, pool, True)
    from llm_mtd.llm.prompts import SYSTEM_PROMPT, user_prompt
    response = client.complete(SYSTEM_PROMPT, user_prompt(summary))
    assert response.resolved_model == "claude-fake-haiku"
    d = parse_decision(response.raw_text, active, pool, True)
    assert d.sigma and abs(sum(d.sigma.values()) - 1) < 1e-9


def test_claude_cli_auth_error_raises(fake_cli, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "auth")
    client = LLMClient("claude_cli", "haiku", timeout_seconds=30, max_retries=0)
    with pytest.raises(LLMError):
        client.complete("s", "u")


def test_llm_run_end_to_end_with_cache(fake_cli, tmp_path):
    cfg = load_config(overrides=[f"llm.cache_path={tmp_path / 'cache.sqlite'}"])
    r1 = Simulation(cfg, get_condition("llm_mtd"), "haiku", "sc3_dual_path", "A2", 0, 25).run()
    df1 = pd.DataFrame(r1["rows"])
    assert r1["meta"]["llm_calls"] > 0 and r1["meta"]["llm_failures"] == 0
    assert set(df1.llm_source) <= {"llm", "cache"}
    r2 = Simulation(cfg, get_condition("llm_mtd"), "haiku", "sc3_dual_path", "A2", 0, 25).run()
    assert r2["meta"]["llm_calls"] == 0                    # identical run: every answer comes from the cache
    pd.testing.assert_frame_equal(df1.drop(columns=["llm_source", "llm_called", "llm_cache_hit", "llm_latency_ms"]),
                                  pd.DataFrame(r2["rows"]).drop(columns=["llm_source", "llm_called", "llm_cache_hit", "llm_latency_ms"]))


def test_garbage_answer_falls_back(fake_cli, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "garbage")
    cfg = load_config(overrides=["llm.cache=false", "llm.max_retries=0"])
    r = Simulation(cfg, get_condition("llm_mtd"), "haiku", "sc1_sensor_entry", "A1", 0, 8).run()
    df = pd.DataFrame(r["rows"])
    assert r["meta"]["llm_failures"] == 8 and (df.llm_ok == 0).all()
    assert (df.qbar_eq_q == 1).all()                       # a failed call never moves q_bar


# ------------------------------------------------------------------ simulation
def test_simulation_is_deterministic_and_paired():
    cfg = load_config(overrides=["llm.provider=mock"])
    a = pd.DataFrame(Simulation(cfg, get_condition("egt"), "x", "sc3_dual_path", "A3", 1, 30).run()["rows"])
    b = pd.DataFrame(Simulation(cfg, get_condition("egt"), "x", "sc3_dual_path", "A3", 1, 30).run()["rows"])
    pd.testing.assert_frame_equal(a, b)
    c = pd.DataFrame(Simulation(cfg, get_condition("static_uniform"), "x", "sc3_dual_path", "A3", 1, 30).run()["rows"])
    assert a.attack.iloc[0] == c.attack.iloc[0] and a.path.iloc[0] == c.path.iloc[0]   # common random numbers
    assert (a.qbar_eq_q == 1).all() and (a.active_size == 3).all()


@pytest.mark.parametrize("name", sorted(CONDITIONS))
def test_every_condition_runs(name):
    cfg = load_config(overrides=["llm.provider=mock"])
    out = Simulation(cfg, get_condition(name), "haiku", "sc3_dual_path", "A4", 0, 20).run()
    df = pd.DataFrame(out["rows"])
    assert len(df) == 20
    assert (df.active_size <= cfg["controller"]["max_active"]).all()
    q = df[[c for c in df.columns if c.startswith("q_")]].sum(axis=1)
    assert np.allclose(q, 1.0)
    for col in ("SAL", "SAP", "U_A", "U_D", "AC", "DC", "xi_total", "EA_mean", "ED_mean"):
        assert np.isfinite(df[col]).all()


def test_runner_and_loader(tmp_path):
    cfg = load_config(overrides=["llm.provider=mock", f"results_dir={tmp_path}"])
    specs = expand(cfg, "ablation", trials=1, episodes=10, classes=["A1"], scenarios=["sc1_sensor_entry"])
    assert len(specs) == len(cfg["experiments"]["ablation"]["conditions"])
    summary = run_experiments(cfg, ["ablation"], workers=1, trials=1, episodes=10, classes=["A1"], scenarios=["sc1_sensor_entry"])
    assert summary["error"] == 0
    again = run_experiments(cfg, ["ablation"], workers=1, trials=1, episodes=10, classes=["A1"], scenarios=["sc1_sensor_entry"])
    assert again["cached"] == len(specs)
    df = load_experiment(tmp_path, "ablation")
    assert set(df.condition) == set(cfg["experiments"]["ablation"]["conditions"]) and len(df) == 10 * len(specs)


def test_persistent_failures_abort_the_run(fake_cli, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "auth")
    cfg = load_config(overrides=["llm.cache=false", "llm.max_retries=0"])
    with pytest.raises(RuntimeError):
        Simulation(cfg, get_condition("llm_mtd"), "haiku", "sc1_sensor_entry", "A1", 0, 5).run()


def test_sweeps_share_default_runs_and_keep_labels(tmp_path):
    cfg = load_config(overrides=["llm.provider=mock", f"results_dir={tmp_path}"])
    lim = dict(trials=1, episodes=8, classes=["A1"], scenarios=["sc3_dual_path"])
    run_experiments(cfg, ["main"], workers=1, **lim)
    summary = run_experiments(cfg, ["sweep_mutation"], workers=1, **lim)
    assert summary["cached"] == 1                      # llm_mtd at mu_max=0.10 is the main run
    df = load_experiment(tmp_path, "sweep_mutation")
    assert set(df["sweep_key"]) == {"controller.mutation_max"}
    assert sorted(df.loc[df.condition == "llm_mtd", "sweep_value"].astype(float).unique()) == [0.0, 0.05, 0.1, 0.2, 0.35, 0.5]
    from llm_mtd.analysis.report import Report
    report = Report(cfg, tmp_path)
    report.build(["main", "sweep_mutation", "reframe"])
    assert (tmp_path / "report" / "tables" / "table11_sweep_mutation_max.csv").exists()
    assert (tmp_path / "report" / "tables" / "table12_bounded_guarantees.csv").exists()
    assert (tmp_path / "report" / "figures" / "fig17_cost_risk_frontier.pdf").exists()


def test_schema_rate_follows_mutation_budget():
    schema = output_schema(["GD1", "GD2"], [], trigger=False, rate_max=0.5)
    assert schema["properties"]["mutation"]["items"]["properties"]["rate"]["maximum"] == 0.5
    cfg = load_config(overrides=["llm.provider=mock", "controller.mutation_max=0.0"])
    df = pd.DataFrame(Simulation(cfg, get_condition("llm_mtd"), "haiku", "sc1_sensor_entry", "A1", 0, 12).run()["rows"])
    assert (df.mut_mass == 0).all()                    # mu_max = 0 switches mutation off
