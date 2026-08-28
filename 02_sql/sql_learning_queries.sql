-- ============================================================================
-- SQL Learning Queries — Cross-Hospital Generalization Test (Moha Data Lab)
-- Database: generalization_project.db
--
-- Tables:
--   domain_shift_comparison(feature_set, ptb_in_domain_auc, mitbih_zero_shot_auc,
--                            absolute_drop, relative_drop_pct, run_timestamp)
--   roc_curve_points(dataset, fpr, tpr)
--   model_summary(zero_shot_auc, zero_shot_ci_low, zero_shot_ci_high,
--                  ptb_n_beats, mitbih_n_beats, fhn_a, fhn_b, fhn_tau, fhn_I, run_timestamp)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- LEVEL 1 — the headline result
-- ----------------------------------------------------------------------------

-- 1.1 Every feature set, sorted by how well it survived the domain shift
-- (lowest relative drop = most robust)
SELECT feature_set, ptb_in_domain_auc, mitbih_zero_shot_auc, relative_drop_pct
FROM domain_shift_comparison
ORDER BY relative_drop_pct ASC;

-- 1.2 Did the physics-informed feature set degrade less than classical-only?
-- (this single query answers the project's core hypothesis)
SELECT feature_set, relative_drop_pct
FROM domain_shift_comparison
WHERE feature_set IN ('Classical only', 'Full (+ Physics-informed)');


-- ----------------------------------------------------------------------------
-- LEVEL 2 — aggregation and framing for non-technical readers
-- ----------------------------------------------------------------------------

-- 2.1 Express the result as "how many AUC points were lost", not just %
SELECT
    feature_set,
    ROUND(ptb_in_domain_auc, 3) AS auc_on_home_data,
    ROUND(mitbih_zero_shot_auc, 3) AS auc_on_new_hospital,
    ROUND(absolute_drop, 3) AS points_lost,
    ROUND(relative_drop_pct, 1) || '%' AS pct_lost
FROM domain_shift_comparison
ORDER BY points_lost ASC;

-- 2.2 CASE WHEN: classify each feature set's robustness
SELECT
    feature_set,
    relative_drop_pct,
    CASE
        WHEN relative_drop_pct < 5 THEN 'Highly robust'
        WHEN relative_drop_pct < 15 THEN 'Moderately robust'
        ELSE 'Fragile across domains'
    END AS robustness_label
FROM domain_shift_comparison
ORDER BY relative_drop_pct;


-- ----------------------------------------------------------------------------
-- LEVEL 3 — window functions
-- ----------------------------------------------------------------------------

-- 3.1 Rank feature sets by robustness, and show the gap to the most robust one
WITH ranked AS (
    SELECT feature_set, relative_drop_pct,
           RANK() OVER (ORDER BY relative_drop_pct ASC) AS robustness_rank,
           MIN(relative_drop_pct) OVER () AS best_drop
    FROM domain_shift_comparison
)
SELECT feature_set, relative_drop_pct, robustness_rank,
       ROUND(relative_drop_pct - best_drop, 2) AS gap_to_most_robust
FROM ranked
ORDER BY robustness_rank;


-- ----------------------------------------------------------------------------
-- LEVEL 4 — queries built for Power BI visuals
-- ----------------------------------------------------------------------------

-- 4.1 Feeds a Power BI grouped bar chart: in-domain vs zero-shot AUC, per feature set
SELECT feature_set, ptb_in_domain_auc, mitbih_zero_shot_auc
FROM domain_shift_comparison
ORDER BY relative_drop_pct;

-- 4.2 Feeds two overlaid ROC curves (source vs target domain)
SELECT dataset, fpr, tpr FROM roc_curve_points ORDER BY dataset, fpr;

-- 4.3 Feeds the headline KPI cards
SELECT
    ROUND(zero_shot_auc, 3) AS zero_shot_auc,
    ROUND(zero_shot_ci_low, 3) AS ci_low,
    ROUND(zero_shot_ci_high, 3) AS ci_high,
    ptb_n_beats,
    mitbih_n_beats
FROM model_summary;


-- ----------------------------------------------------------------------------
-- LEVEL 5 — calibration drift (does the model's confidence stay trustworthy
-- across the domain shift, separate from whether its ranking/AUC does?)
-- ----------------------------------------------------------------------------

-- 5.1 The calibration headline: Brier score before vs after the domain shift
-- (lower Brier = better-calibrated; this is a DIFFERENT question than AUC)
SELECT
    ROUND(brier_score_ptb, 4) AS brier_in_domain,
    ROUND(brier_score_mitbih, 4) AS brier_zero_shot,
    ROUND(calibration_relative_change_pct, 1) || '%' AS relative_change
FROM model_summary;

-- 5.2 Feeds a Power BI reliability diagram (predicted probability vs
-- observed frequency) — the classic calibration plot, one line per dataset
SELECT dataset, mean_predicted_prob, observed_frequency
FROM calibration_curve
ORDER BY dataset, mean_predicted_prob;


-- ----------------------------------------------------------------------------
-- LEVEL 6 — recalibration: how much target-domain data does it take to fix it?
-- ----------------------------------------------------------------------------

-- 6.1 The "so what" number: how much did a small slice of target-domain
-- data improve calibration, evaluated on data that slice never saw?
SELECT
    n_recalibration_examples,
    n_eval_examples,
    ROUND(brier_before, 4) AS brier_before,
    ROUND(brier_after, 4) AS brier_after,
    ROUND(improvement_pct, 1) || '%' AS improvement
FROM recalibration_results;
