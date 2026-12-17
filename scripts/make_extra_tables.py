# Builds <results>/report/extra/x1..x11 tables. Run from the project root:  python scripts/make_extra_tables.py [results]
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from llm_mtd.runner import load_experiment, load_side
from llm_mtd.analysis.stats import wilcoxon_signed_rank, bootstrap_ci, holm
from llm_mtd.analysis.tables import write_table
from pathlib import Path
R = sys.argv[1] if len(sys.argv) > 1 else 'results'
OUT = Path(R) / 'report' / 'extra'
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["static_uniform","egt","egt_pool","rule_ctrl","llm_macro","llm_mtd_noexp","llm_mtd_nomut","llm_mtd"]
LAB = {"static_uniform":"Static","egt":"EGT","egt_pool":"EGT+pool","rule_ctrl":"Rule ctrl","llm_macro":"LLM macro","llm_mtd_noexp":"LLM-MTD -exp","llm_mtd_nomut":"LLM-MTD -mut","llm_mtd":"LLM-MTD"}
ab = load_experiment(R, 'ablation'); mo = load_experiment(R, 'models'); ma = load_experiment(R, 'main'); lo = load_experiment(R, 'long')
def fmt(v,d=3): return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"
keys = ['scenario','attacker_class','trial']
# 1 security / accuracy per condition
rows=[]
for c in ORDER:
    g = ab[ab.condition==c]; r = g.groupby(keys)
    rows.append({"Condition":LAB[c], "defence success (1-stage success)": fmt(1-r.success.mean()),
      "attack attribute hit": fmt(r.attribute_hit.mean()), "attacker reach": fmt(r.reach.mean()),
      "detection rate": fmt(r.detected.mean()), "foothold eviction": fmt(r.evicted.mean()),
      "theta_xy": fmt(r.theta_xy.mean()), "beta_y": fmt(r.beta_y.mean()), "S2 share": fmt(r.stage.mean()-1)})
write_table(pd.DataFrame(rows), OUT, 'x1_security_accuracy_by_condition', 'Defence effectiveness by condition (mean ± std over 60 runs).')
# 2 cost and QoS
rows=[]
for c in ORDER:
    g = ab[ab.condition==c]; r = g.groupby(keys)
    nc = r.NC.mean()
    rows.append({"Condition":LAB[c], "DC": fmt(r.DC.mean()), "ASSC": fmt(r.ASSC.mean()), "NC (QoS impact)": fmt(nc),
      "AIC": fmt(r.AIC.mean()), "QoS retained 1-NC/SQ (%)": fmt(100*(1-nc/1.0),1),
      "P95 NC": f"{np.quantile(g.NC,0.95):.3f}", "U_D": fmt(r.U_D.mean()), "AC (attacker)": fmt(r.AC.mean())})
write_table(pd.DataFrame(rows), OUT, 'x2_cost_qos_by_condition', 'Defence cost components and service impact (NC) by condition.')
# 3 action mix by condition (all episodes)
mix = ab.groupby('condition')['defense'].value_counts(normalize=True).unstack(fill_value=0)*100
mix = mix.reindex(ORDER).rename(index=LAB).round(2).reset_index().rename(columns={'condition':'Condition'})
write_table(mix, OUT, 'x3_action_mix_by_condition', 'Executed defender strategies (%) by condition, all episodes.')
# 4 condition x scenario
t = ab.groupby(['condition','scenario']).agg(SAL=('SAL','mean'),U_D=('U_D','mean'),DC=('DC','mean'),NC=('NC','mean'),xi=('xi_total','mean'),success=('success','mean')).round(3).reset_index()
t['condition']=t.condition.map(LAB); write_table(t, OUT, 'x4_ablation_by_scenario', 'Baselines and ablations per scenario.')
# 5 per-episode curves per condition
cur = ab.groupby(['condition','episode'])[['SAL','DC','NC','U_D','xi_total','success']].mean().reset_index()
cur['condition']=cur.condition.map(LAB); cur.round(4).to_csv(OUT/'x5_curves_by_condition.csv', index=False)
# 6 LLM behaviour per model (models experiment)
calls = pd.DataFrame(load_side(R,'models','calls')); ev = pd.DataFrame(load_side(R,'models','events'))
rows=[]
for m,g in mo.groupby('model'):
    c = calls[calls.model==m]; real=c[c.cache_hit==False]; lat=real.latency_ms/1000
    e = ev[(ev.model==m)]; nr = g.groupby(keys).ngroups
    contrib = g[g.sigma_dist>1e-9]
    rows.append({"Model":m, "decisions": len(g), "real calls": len(real), "cache hit (%)": f"{100*c.cache_hit.mean():.1f}",
       "failures": int((~c.ok.fillna(False).astype(bool)).sum()), "latency mean (s)": f"{lat.mean():.2f}", "latency median (s)": f"{lat.median():.2f}",
       "latency P95 (s)": f"{lat.quantile(.95):.2f}", "lambda_hat": fmt(contrib.lambda_hat,3), "trust region active (%)": f"{100*contrib.tr_clipped.mean():.1f}",
       "override (%)": f"{100*g.override.mean():.2f}", "top strategy changed (%)": f"{100*g.top_changed.mean():.2f}",
       "mutation mass / ep": f"{g.mut_mass.mean():.3f}", "promotions / run": f"{(e.kind=='promote').sum()/nr:.2f}", "demotions / run": f"{(e.kind=='demote').sum()/nr:.2f}",
       "mean active size": f"{g.active_size.mean():.2f}"})
write_table(pd.DataFrame(rows), OUT, 'x6_llm_behaviour_by_model', 'LLM controller behaviour per model (models experiment).')
# 7 threat identification accuracy (context tags vs ground truth)
TAG = {'GA1':'availability_attack','GA2':'data_destruction','GA3':'recon_lateral'}
rows=[]
for m,g in mo.groupby('model'):
    g = g.copy(); tags = g.llm_tags.fillna('').str.split('|')
    dom = g[['p_GA1','p_GA2','p_GA3']].idxmax(axis=1).str[2:]
    hit_dom = [TAG[d] in t for d,t in zip(dom,tags)]
    hit_att = [TAG[a] in t for a,t in zip(g.attack,tags)]
    cred = np.array(['credential_threat' in t for t in tags]); p2 = (g.path=='P2').values
    prec = (cred & p2).sum()/max(cred.sum(),1); rec = (cred & p2).sum()/max(p2.sum(),1)
    n_tags = np.mean([len([x for x in t if x]) for t in tags])
    rows.append({"Model":m, "dominant attacker strategy tagged (%)": f"{100*np.mean(hit_dom):.1f}",
       "executed attack tagged (%)": f"{100*np.mean(hit_att):.1f}", "credential_threat precision vs P2 (%)": f"{100*prec:.1f}",
       "credential_threat recall vs P2 (%)": f"{100*rec:.1f}", "tags per decision": f"{n_tags:.2f}",
       "valid JSON decisions (%)": f"{100*g.llm_ok.mean():.2f}"})
write_table(pd.DataFrame(rows), OUT, 'x7_llm_threat_identification', 'Situation recognition of the LLM: context tags vs ground truth.')
# 8 haiku vs sonnet paired tests (per run)
pr = mo.groupby(['model']+keys)[['SAL','U_D','DC','NC','xi_total','success']].mean()
h, s = pr.loc['haiku'], pr.loc['sonnet']; idx = h.index.intersection(s.index); rows=[]
for met in ['SAL','U_D','DC','NC','xi_total','success']:
    d = (s.loc[idx,met]-h.loc[idx,met]).values; _,p = wilcoxon_signed_rank(s.loc[idx,met].values,h.loc[idx,met].values); lo_,hi_ = bootstrap_ci(d)
    rows.append({"metric":met,"haiku":f"{h.loc[idx,met].mean():.3f}","sonnet":f"{s.loc[idx,met].mean():.3f}","diff (sonnet-haiku)":f"{d.mean():+.4f}","CI95":f"[{lo_:+.4f}, {hi_:+.4f}]","p":p})
t = pd.DataFrame(rows); t['p_holm']=[f"{v:.2e}" for v in holm(t.p)]; t['p']=t.p.map(lambda v:f"{v:.2e}")
write_table(t, OUT, 'x8_models_paired_tests', 'Haiku vs Sonnet, paired over 60 runs (all 100 episodes).')
# 9 final mixture
fin = ab[ab.episode>80].groupby('condition')[[f'qbar_GD{i}' for i in range(1,9)]].mean().reindex(ORDER).rename(index=LAB).round(3).reset_index()
write_table(fin, OUT, 'x9_final_mixture_by_condition', 'Effective defender mixture q_bar in episodes 81-100.')
# 10 per attack strategy (main)
t = ma.groupby('attack').agg(episodes=('SAL','size'),SAL=('SAL','mean'),success=('success','mean'),detected=('detected','mean'),AC=('AC','mean'),U_A=('U_A','mean')).round(3).reset_index()
write_table(t, OUT, 'x10_main_by_attack_strategy', 'LLM-MTD outcomes per executed attacker strategy (main experiment).')
# 11 long run windows
w = lo.assign(window=(lo.episode-1)//100*100+1).groupby('window')[['SAL','xi_total','DC','NC','AC','U_D','active_size','success']].mean().round(3).reset_index()
w['window']=w.window.astype(str)+'-'+(w.window+99).astype(str); write_table(w, OUT, 'x11_long_run_windows', 'Long run (500 episodes) in 100-episode windows.')
# print all
for f in sorted(OUT.glob('*.csv')):
    if f.name.startswith('x5'): print('=== x5 rows', len(pd.read_csv(f))); continue
    print('===', f.name); print(open(f).read())
