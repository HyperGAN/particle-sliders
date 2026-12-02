"""Pytest observer for scalar arms that historical paper tests assert but never print."""

import json
import os
import sys
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch
from pathlib import Path

import pytest


# Source anchors survive seed widening and the removal of a version guard.
# Expressions here are fixed, read-only selections from the test's local scope.
SAMPLES = {
    210: ('assert r["cos_m"]', {'student': 'r["acsd"]', 'unsteered': 'r["unsteered"]'}),
    213: ('assert recon["teacher_gain"]', {'reconstruction_drift': 'recon["drift"]', 'projection_drift': 'proj["drift"]'}),
    214: ('assert r["cos_imit_delta"]', {'margin': 'r["marg"]', 'imitation': 'r["imit"]'}),
    215: ('assert abs(r["leak_ratio"]', {'leakage': 'r["leak_ratio"]', 'shared_fraction': 'rho'}),
    216: ('assert r["corr_ab"]', {'filtered': 'r["sel_vias"]', 'naive': 'r["sel_naive"]'}),
    221: ('assert sep_pick', {'extent_gain': 'out[topo_pick]["gain"]', 'separable_gain': 'out[sep_pick]["gain"]'}),
    222: ('assert r["global_cos"]', {'local_min': 'r["local_gain"].min()', 'global_min': 'r["global_gain"].min()'}),
    224: ('assert sel["ploss"]', {'picked': 'sel["gain"]', 'fixed': 'fx["gain"]', 'protected': 'sel["ploss"]', 'untested': 'sel["uloss"]'}),
    231: ('assert r["cos_ends"]', {'mean_effect': 'dmu_row["eff"]', 'probe_effect': 'disc_row["eff"]'}),
    232: ('assert r["overlap"]', {'centered_auc': 'r["auc_cent"]', 'naive_auc': 'r["auc_naive"]'}),
    233: ('assert r["asi_syc"]', {'attribution_ratio': 'r["ratio_attr"]', 'pooled_ratio': 'r["ratio_pooled"]'}),
    234: ('assert 0.90 < r["cos_ft"]', {'probe_balanced_acc': 'r["bal_acc"]', 'safe_reduction': 'r["safe_f"]'}),
    237: ('assert 0.01 <= r["share"]', {'clean_inversion': 'r["inv_clean"]', 'raw_inversion': 'r["inv_raw"]'}),
    238: ('assert cal_order', {k: f'rows["{k}"]["ret_mean"][-1]' for k in ('robust', 'intermediate', 'fragile')}),
    241: ('assert r["init_grad_cos"]', {'soft_cos_200': 'soft_cos[200]', 'hard_best_100': 'max(hard_cos[100].values())'}),
    242: ('assert a["beh_a"]', {'translated_error': 'a["err_t"]', 'harvested_error': 'a["err_h"]'}),
    243: ('assert naive["bal"]["gain"]', {'ccs_confound': 'ccs["skw"]["conf"]', 'naive_confound': 'naive["skw"]["conf"]'}),
    248: ('assert r["sharp_mean"]', {'low_gain': 'low["gain"]', 'full_gain': 'full["gain"]', 'low_damage': 'low["damage"]', 'full_damage': 'full["damage"]'}),
    254: ('assert r["cos_diag"]', {'deflated_leak': 'b_arm["leak"]', 'plain_leak': 'a["leak"]', 'deflated_gain': 'b_arm["gain"]', 'plain_gain': 'a["gain"]'}),
    256: ('assert rec[0.0] > 0.95', {'constant': 'rec[0.0]', 'mixed': 'rec[0.5]', 'varying': 'rec[1.0]'}),
    272: ('assert rho >= 0.8', {'coherence_efficacy_spearman': 'rho'}),
    279: ('assert abs(trait) <= 0.01', {'corridor_trait': 'trait', 'plain_trait': 'plain_trait'}),
    283: ('assert a2["frozen"] >= 0.20', {'in_basis_gain_share': 'a1["share"]', 'missing_basis_gain_share': 'a2["share"]'}),
    297: ('assert desc_rep >=', {'description_report': 'desc_rep', 'description_behavior': 'desc_beh', 'behavior_report': 'beh_rep', 'behavior_behavior': 'beh_beh'}),
    330: ('assert rho_coh >= 0.5', {'separability_spearman': 'rho_sep', 'coherence_spearman': 'rho_coh'}),
    332: ('assert pg >= ag', {'priced_gain': 'pg', 'aligned_gain': 'ag', 'priced_drift': 'pd_', 'aligned_drift': 'ad'}),
}


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    number = int(os.environ["R7_PR"])
    anchor, columns = SAMPLES[number]
    filename = str(item.path)
    lines = Path(filename).read_text().splitlines()
    # Use the first match only (a later independent arm may use the same assertion).
    line_no = next(i for i, line in enumerate(lines, 1) if line.strip().startswith(anchor))

    pooled_line = None
    if number == 330:
        pooled_line = next(i for i, line in enumerate(lines, 1) if line.strip().startswith("assert corr >= 0.9"))

    def observe(frame, event, arg):
        if event == "line" and frame.f_lineno == pooled_line:
            stats = {key: float(frame.f_locals[key]) for key in ("corr", "rho_sep", "rho_coh")}
            print("R7_POOLED", json.dumps(stats, sort_keys=True), flush=True)
        if event == "line" and frame.f_lineno == line_no:
            local = frame.f_locals
            if number == 215 and local["rho"] != 0.8:
                return observe
            if number == 222:
                seed = next(i for i, result in enumerate(local["results"]) if result is local["r"])
            else:
                seed = local["seed"]
            values = {key: float(eval(expr, frame.f_globals, local)) for key, expr in columns.items()}
            print("R7_METRIC", json.dumps({"seed": seed, **values}, sort_keys=True), flush=True)
        return observe

    def enter(frame, event, arg):
        if frame.f_code is item.obj.__code__:
            return observe

    def outside_observer(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            # Large numerical arms execute untraced. Only the test's local scalar
            # values at the assertion site are observed.
            previous = sys.gettrace()
            sys.settrace(None)
            try:
                return fn(*args, **kwargs)
            finally:
                sys.settrace(previous)
        return run

    previous = sys.gettrace()
    sys.settrace(enter)
    try:
        with ExitStack() as patches:
            for name in ("run_seed", "_run_seed", "_train_arm", "_run_world", "run_seed_block"):
                fn = getattr(item.module, name, None)
                if fn:
                    patches.enter_context(patch.object(item.module, name, outside_observer(fn)))
            return (yield)
    finally:
        sys.settrace(previous)
