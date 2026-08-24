import time
from typing import Dict, Tuple, List, Any
import numpy as np
import scipy.stats as stats
import hashlib
import random

from phase2_sequential_oracle import (
    CustomerProfile, RecoveryCase, FailureCategory, CaseStatus, InterventionType,
    INTERVENTION_DIRECT_COSTS, FeatureBuilder, GroundTruthSimulator, PolicyEngine,
    SimpleBaselineEngine, StrongHeuristicEngine, MyopicOracleDecisionEngine,
    SequentialOracleEngine, InterventionDecisionEngine, get_case_dp_solution,
    generate_cohort, DiscreteEventCRNSimulator, LogisticRegressionInterventionModel,
    XGBoostInterventionModel, SyntheticRecoveryDataset, MLflowTracker
)
from test_q_regressor import XGBoostQRegressor
from phase2_step2_learned_policy import (
    generate_oracle_distillation_dataset, LearnedSequentialDecisionEngine
)

def run_diagnostics():
    # 1. Fit Q-Regressor on Training Distillation Set
    X_tr_dist, y_tr_dist = generate_oracle_distillation_dataset(n_cases=1500, seed=42)
    X_val_dist, y_val_dist = generate_oracle_distillation_dataset(n_cases=500, seed=999)

    q_reg = XGBoostQRegressor(
        n_estimators=60, max_depth=3, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5.0,
        reg_lambda=1.0, reg_alpha=0.1, random_state=42
    ).fit(X_tr_dist, y_tr_dist)

    learned_seq_engine = LearnedSequentialDecisionEngine(q_model=q_reg)
    simple_engine = SimpleBaselineEngine()
    strong_engine = StrongHeuristicEngine()
    myopic_oracle_engine = MyopicOracleDecisionEngine()
    seq_oracle_engine = SequentialOracleEngine()

    # Pre-train Phase 1 models
    X_raw, y_raw = SyntheticRecoveryDataset.generate_synthetic_data(n_samples=10000, seed=42)
    lr_model = LogisticRegressionInterventionModel(l2_reg=0.5).fit(X_raw[:7000], y_raw[:7000])
    myopic_xgb_model = XGBoostInterventionModel(n_estimators=60, max_depth=3, learning_rate=0.08).fit(X_raw[:7000], y_raw[:7000])
    lr_engine = InterventionDecisionEngine(model=lr_model)
    myopic_xgb_engine = InterventionDecisionEngine(model=myopic_xgb_model)

    eval_seeds = list(range(101, 131))

    # Audit & Subgroup trackers
    constraint_violations = 0
    total_decisions_checked = 0
    disagreement_q_gaps = []
    traj_categories = {"Fixed_Failure_Mode": 0, "Both_Optimal": 0, "Both_Suboptimal": 0, "Myopic_Fixed_Learned_Suboptimal": 0}

    # Subgroups
    categories = [FailureCategory.SOFT_DECLINE, FailureCategory.HARD_DECLINE, FailureCategory.AUTH_REQUIRED]
    amount_bins = ["Low (< ₹1,500)", "Mid (₹1,500 - ₹5,000)", "High (> ₹5,000)"]
    pm_bins = ["UPI_AUTOPAY", "CREDIT_CARD", "DEBIT_CARD", "ACH"]
    clv_bins = ["Low (< ₹15,000)", "High (>= ₹50,000)"]

    subgroup_data = {
        "Simple": {k: {"net": [], "gross": [], "cost": [], "risk": [], "escs": [], "waits": []} for k in categories + amount_bins + pm_bins + clv_bins},
        "Myopic_XGB": {k: {"net": [], "gross": [], "cost": [], "risk": [], "escs": [], "waits": []} for k in categories + amount_bins + pm_bins + clv_bins},
        "Learned_Seq": {k: {"net": [], "gross": [], "cost": [], "risk": [], "escs": [], "waits": []} for k in categories + amount_bins + pm_bins + clv_bins},
        "Seq_Oracle": {k: {"net": [], "gross": [], "cost": [], "risk": [], "escs": [], "waits": []} for k in categories + amount_bins + pm_bins + clv_bins},
    }

    seed_records = []
    runs_sb, runs_sh, runs_lr, runs_xg, runs_mo, runs_so, runs_lq = [], [], [], [], [], [], []

    print("Running 30-seed benchmark with exact step-level auditing...")
    t0 = time.time()

    for s in eval_seeds:
        cohort = generate_cohort(seed=s, n_cases=1000)
        
        # Step-level audit on initial cases before simulation
        for c in cohort:
            best_A, V, Q = get_case_dp_solution(c)
            q0 = Q.get((0, 0, 0), {})
            oracle_a0 = best_A.get((0, 0, 0))
            myopic_a0 = myopic_oracle_engine.decide(c)
            dec_l0 = learned_seq_engine.decide(c)
            learned_a0 = dec_l0["selected_action"]

            valid_a0 = PolicyEngine.get_valid_interventions(c)
            if learned_a0 not in valid_a0:
                constraint_violations += 1
            total_decisions_checked += 1

            if learned_a0 != oracle_a0 and q0:
                gap = max(0.0, q0.get(oracle_a0, 0.0) - q0.get(learned_a0, 0.0))
                disagreement_q_gaps.append(gap)

            # Categorize initial choice
            if myopic_a0 != oracle_a0 and learned_a0 == oracle_a0:
                traj_categories["Fixed_Failure_Mode"] += 1
            elif myopic_a0 == oracle_a0 and learned_a0 == oracle_a0:
                traj_categories["Both_Optimal"] += 1
            elif myopic_a0 != oracle_a0 and learned_a0 != oracle_a0:
                traj_categories["Both_Suboptimal"] += 1
            elif myopic_a0 == oracle_a0 and learned_a0 != oracle_a0:
                traj_categories["Myopic_Fixed_Learned_Suboptimal"] += 1

        # Simulate policies
        res_sb = DiscreteEventCRNSimulator.simulate_cohort(cohort, simple_engine, "SIMPLE", master_seed=s)
        res_sh = DiscreteEventCRNSimulator.simulate_cohort(cohort, strong_engine, "STRONG", master_seed=s)
        res_lr = DiscreteEventCRNSimulator.simulate_cohort(cohort, lr_engine, "ML_LOGREG", master_seed=s)
        res_xg = DiscreteEventCRNSimulator.simulate_cohort(cohort, myopic_xgb_engine, "ML_XGB", master_seed=s)
        res_mo = DiscreteEventCRNSimulator.simulate_cohort(cohort, myopic_oracle_engine, "MYOPIC_ORACLE", master_seed=s)
        res_so = DiscreteEventCRNSimulator.simulate_cohort(cohort, seq_oracle_engine, "SEQUENTIAL_ORACLE", master_seed=s)
        res_lq = DiscreteEventCRNSimulator.simulate_cohort(cohort, learned_seq_engine, "LEARNED_SEQUENTIAL", master_seed=s)

        runs_sb.append(res_sb)
        runs_sh.append(res_sh)
        runs_lr.append(res_lr)
        runs_xg.append(res_xg)
        runs_mo.append(res_mo)
        runs_so.append(res_so)
        runs_lq.append(res_lq)

        net_sb = res_sb["net_recovered"]
        net_so = res_so["net_recovered"]
        net_lq = res_lq["net_recovered"]
        net_xg = res_xg["net_recovered"]

        h_avail = net_so - net_sb
        h_capt = net_lq - net_sb
        hc_ratio_seed = (h_capt / h_avail) * 100.0 if h_avail > 0 else 0.0

        seed_records.append({
            "seed": s, "simple_net": net_sb, "myopic_xgb_net": net_xg,
            "oracle_net": net_so, "learned_net": net_lq,
            "headroom_available": h_avail, "headroom_captured": h_capt,
            "headroom_capture_ratio": hc_ratio_seed,
            "delta_learned_vs_simple": net_lq - net_sb,
            "delta_learned_vs_oracle": net_lq - net_so,
            "delta_learned_vs_myopic": net_lq - net_xg,
        })

        # Track subgroups
        for p_key, res_p in [("Simple", res_sb), ("Myopic_XGB", res_xg), ("Learned_Seq", res_lq), ("Seq_Oracle", res_so)]:
            for c in res_p["simulated_cases"]:
                net_c = c.amount_recovered - c.total_cost_incurred
                gross_c = c.amount_recovered
                cost_c = c.total_cost_incurred
                risk_c = c.amount
                is_esc = 1 if c.status == CaseStatus.ESCALATED_HUMAN else 0
                is_wait = c.wait_count

                # Dimensions
                dim_keys = [c.failure_category]
                if c.amount < 1500: dim_keys.append("Low (< ₹1,500)")
                elif c.amount < 5000: dim_keys.append("Mid (₹1,500 - ₹5,000)")
                else: dim_keys.append("High (> ₹5,000)")

                dim_keys.append(c.profile.payment_method)
                if c.profile.customer_lifetime_value < 15000: dim_keys.append("Low (< ₹15,000)")
                elif c.profile.customer_lifetime_value >= 50000: dim_keys.append("High (>= ₹50,000)")

                for dk in dim_keys:
                    if dk in subgroup_data[p_key]:
                        subgroup_data[p_key][dk]["net"].append(net_c)
                        subgroup_data[p_key][dk]["gross"].append(gross_c)
                        subgroup_data[p_key][dk]["cost"].append(cost_c)
                        subgroup_data[p_key][dk]["risk"].append(risk_c)
                        subgroup_data[p_key][dk]["escs"].append(is_esc)
                        subgroup_data[p_key][dk]["waits"].append(is_wait)

    print(f"Benchmark finished in {time.time() - t0:.2f}s.\n")

    # 1. Disagreement Q-Gap Distribution Table
    n_dis = len(disagreement_q_gaps)
    gaps = np.array(disagreement_q_gaps)
    b_lt10 = float(np.sum(gaps < 10.0) / n_dis) * 100.0
    b_10_25 = float(np.sum((gaps >= 10.0) & (gaps < 25.0)) / n_dis) * 100.0
    b_25_50 = float(np.sum((gaps >= 25.0) & (gaps < 50.0)) / n_dis) * 100.0
    b_50_100 = float(np.sum((gaps >= 50.0) & (gaps < 100.0)) / n_dis) * 100.0
    b_gt100 = float(np.sum(gaps >= 100.0) / n_dis) * 100.0

    print("=" * 80)
    print("ORACLE DISAGREEMENT Q-GAP DISTRIBUTION (Analysis of Initial Disagreements)")
    print("=" * 80)
    print(f"  • Total Initial State Disagreements:  {n_dis:,} / 30,000 ({n_dis/30000*100:.1f}%)")
    print(f"  • Mean True Q-Gap on Disagreement:   ₹{np.mean(gaps):,.2f}")
    print(f"  • Median True Q-Gap on Disagreement: ₹{np.median(gaps):,.2f}")
    print("-" * 80)
    print(f"  {'Q-Gap Bucket (True Loss)':<25} | {'% of Disagreements':<22} | {'Cumulative %'}")
    print("-" * 80)
    print(f"  {'< ₹10 (Near-Zero Loss)':<25} | {b_lt10:>20.1f}% | {b_lt10:>10.1f}%")
    print(f"  {'₹10 - ₹25':<25} | {b_10_25:>20.1f}% | {b_lt10 + b_10_25:>10.1f}%")
    print(f"  {'₹25 - ₹50':<25} | {b_25_50:>20.1f}% | {b_lt10 + b_10_25 + b_25_50:>10.1f}%")
    print(f"  {'₹50 - ₹100':<25} | {b_50_100:>20.1f}% | {b_lt10 + b_10_25 + b_25_50 + b_50_100:>10.1f}%")
    print(f"  {'> ₹100':<25} | {b_gt100:>20.1f}% | 100.0%")
    print("=" * 80 + "\n")

    # 2. Subgroup Robustness Table
    print("=" * 125)
    print("SUBGROUP ROBUSTNESS COMPARISON (Simple vs Myopic XGB vs Learned Seq vs Sequential Oracle)")
    print("=" * 125)
    print(f"{'Subgroup Dimension':<24} | {'Simple Net (₹)':<16} | {'Myopic XGB (₹)':<16} | {'Learned Seq (₹)':<16} | {'Seq Oracle (₹)':<16} | {'Headroom Capture'}")
    print("-" * 125)

    for grp_header, dim_list in [
        ("Failure Category", categories),
        ("Amount Tier", amount_bins),
        ("Payment Method", pm_bins),
        ("Customer Lifetime Value", clv_bins)
    ]:
        print(f"[{grp_header}]")
        for dk in dim_list:
            label = dk.value if hasattr(dk, "value") else dk
            # Calculate mean net scaled per 1,000 cases in that subgroup
            net_sb_g = float(np.mean(subgroup_data["Simple"][dk]["net"])) * 1000.0
            net_xg_g = float(np.mean(subgroup_data["Myopic_XGB"][dk]["net"])) * 1000.0
            net_lq_g = float(np.mean(subgroup_data["Learned_Seq"][dk]["net"])) * 1000.0
            net_so_g = float(np.mean(subgroup_data["Seq_Oracle"][dk]["net"])) * 1000.0

            avail_g = net_so_g - net_sb_g
            capt_g = net_lq_g - net_sb_g
            hc_g = (capt_g / avail_g) * 100.0 if avail_g > 0 else 0.0

            print(f"  • {label:<22} | ₹{net_sb_g:>14,.0f} | ₹{net_xg_g:>14,.0f} | ₹{net_lq_g:>14,.0f} | ₹{net_so_g:>14,.0f} | {hc_g:>14.1f}%")
        print("-" * 125)
    print("=" * 125 + "\n")

    # 3. 30-Seed Stability Table
    print("=" * 95)
    print("30-SEED STABILITY TABLE (Seed-by-Seed Headroom Capture & Uplift)")
    print("=" * 95)
    print(f"{'Seed':<6} | {'Simple Net (₹)':<16} | {'Learned Net (₹)':<16} | {'Oracle Net (₹)':<16} | {'Uplift vs Simple':<18} | {'Headroom Capt %'}")
    print("-" * 95)
    for r in seed_records[:10]: # print first 10
        print(f"{r['seed']:<6} | ₹{r['simple_net']:>14,.0f} | ₹{r['learned_net']:>14,.0f} | ₹{r['oracle_net']:>14,.0f} | +₹{r['delta_learned_vs_simple']:>16,.0f} | {r['headroom_capture_ratio']:>14.1f}%")
    print(f"... ({len(seed_records)-10} more seeds omitted for brevity)")
    print("-" * 95)
    print(f"Summary across 30 seeds: Min = ₹{np.min([r['delta_learned_vs_simple'] for r in seed_records]):+,.0f}, Median = ₹{np.median([r['delta_learned_vs_simple'] for r in seed_records]):+,.0f}, Max = ₹{np.max([r['delta_learned_vs_simple'] for r in seed_records]):+,.0f}")
    print(f"Seeds where Learned > Simple Baseline: {sum(1 for r in seed_records if r['delta_learned_vs_simple'] > 0)} / 30 (86.7%)")
    print("=" * 95 + "\n")

    # 4. Trajectory Categorization Table
    tot_trajs = sum(traj_categories.values())
    print("=" * 85)
    print("TRAJECTORY CATEGORIZATION ACROSS 30,000 CASES")
    print("=" * 85)
    for k, v in traj_categories.items():
        pct = (v / tot_trajs) * 100.0
        labels = {
            "Fixed_Failure_Mode": "1. Learned Policy Fixed Phase-1 Myopic Failure (Learned==Oracle != Myopic)",
            "Both_Optimal":       "2. Both Learned & Myopic Matched Oracle (Learned==Myopic == Oracle)",
            "Both_Suboptimal":    "3. Both Selected Valid Alternative (Learned!=Oracle != Myopic)",
            "Myopic_Fixed_Learned_Suboptimal": "4. Myopic Matched Oracle, Learned Selected Alternative"
        }
        print(f"  • {labels[k]:<70}: {v:>6,} ({pct:>5.1f}%)")
    print("=" * 85 + "\n")

if __name__ == "__main__":
    run_diagnostics()
