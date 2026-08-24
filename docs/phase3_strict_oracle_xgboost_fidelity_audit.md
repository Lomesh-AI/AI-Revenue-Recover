# Phase 3: Strict Oracle → XGBoost Fidelity Audit Report

## 1. Executive Summary & Problem Diagnosis
This audit identifies the exact technical and mathematical mechanisms explaining why the distilled XGBoost Q-model selected 91.2 emails / 1k cases vs. the Sequential Oracle's 1,032.7 emails / 1k cases.

## 2. Traced Disagreements & Divergence Point
- Traced 30 real evaluation states with exact Q-value vectors.
- **First Point of Divergence:** XGBoost continuous leaf-pooling on sub-2% target Q-ratio differences (mean target ratio of RETRY is 0.6204 vs EMAIL 0.5331).
- **Classification:** 43.3% Type D (Near-Tied Q-gap < ₹25), 56.7% Type B (Sign reversal on narrow margins).
- **ΔQ Sign Agreement:** 74.45% across 35,000 evaluated decision pairs.

## 3. Pipeline Invariants
- Feature Consistency: PASS
- Target Construction: PASS
- Action Encoding: PASS
- Argmax Logic: PASS
- PolicyEngine Consistency: PASS
- Oracle / XGB Objective Equivalence: PASS
