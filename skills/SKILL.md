---
name: k-means-clustering
description: K-means analysis. Use only when explicitly invoked.
disable-model-invocation: true
---

# K-means Clustering

## 0. Establish analysis specification (required)

Before preprocessing, record:

- Objective, clustering unit, population, time window and inclusion rules. Never assume raw rows are intended units.
- Feature allowlist, identifiers, excluded variables, and outcomes/labels reserved for post hoc interpretation.
- Aggregation, feature formulas, missing-value rules, transformation order, scaling, PCA, tuning and selection criteria.
- Follow supplied reference designs/settings; distinguish reproduction from exploration. Never silently change settings or force expected results. Clarify missing/conflicting essential choices before fitting. Use defaults only for nonessential settings. Supply dataset details at invocation.

## 1. Inspect data

Check dimensions, coverage, numeric suitability, missing/non-finite values, duplicates, constants, outliers and redundancy. Distinguish repeated observations from duplicates. Exclude identifiers, outcomes and external labels from all feature preparation, fitting, tuning and selection. Log exclusions/counts; never silently drop rows.

## 2. Engineer and clean features

Follow specified aggregation/formulas; distinguish entity-level from observation-level clustering. Choose absolute values or ratios/rates by objective; check denominators and redundant weighting. Justify imputation/filtering. Verify unit uniqueness, sample size, feature list and matrix dimensions before fitting; resolve discrepancies.

## 3. Decide on transformations

Inspect distributions, skewness, extremes and distance meaning. K-means does not require normality. Consider log (positive), log1p (nonnegative with meaningful zeros), square root or power transforms. Check domains; justify shifts. Justify transforming or retaining each relevant feature; preserve original values. If plausible, compare transformed and raw pipelines on identical units/equivalent features; justify exceptions. Respect the specified order of aggregation, imputation and transformation.

## 4. Scale and consider PCA

Justify scaling or retaining units; consider standard or robust scaling and avoid amplifying noise. Verify finite values. Justify fitting PCA by redundancy, dimension or noise unless specified. Inspect scree, cumulative variance and loadings; 80-90% variance is a guide, not proof of cluster relevance. Record components, retained variance and loss. Distinguish fitting from display PCA. Refit scaling and PCA separately for each pipeline; use matched component counts for controlled sensitivity checks when appropriate.

## 5. Fit and tune

Use squared Euclidean distance and K-means++. Unless specified, use seed 42, 50 starts and k=2-8, adjusted for sample size, distinct points and useful group sizes. Use k=1 inertia baseline if useful. Retain minimum-WCSS converged fits; verify distinct cluster counts. Tune k independently for each plausible pipeline. Other algorithms optional if requested or needed.

## 6. Evaluate and select

Inspect WCSS/elbow, silhouette (higher), and optionally Calinski-Harabasz (higher) or Davies-Bouldin (lower) in fitting space; omit undefined metrics. Test independent seeds and feasible resampling/perturbations, refitting preprocessing. Use adjusted Rand index (ARI) on shared units for stability and transformation sensitivity, even across k. Respect dependence when resampling repeated data. Never compare raw WCSS across spaces; cross-space silhouette depends on geometry. Use a justified common evaluation space when meaningful. Prioritize objective, distance meaning, stability, useful sizes, interpretability and metrics. Avoid degenerate groups unless justified; prefer simplicity when evidence is similar. Do not select solely by maximum silhouette or use external outcomes. Explain trade-offs/weak evidence.

## 7. Present and interpret

Report selected partition only: k, counts/percentages, key metrics, original-unit feature profiles and one readable cluster-colored plot (usually PC1/PC2 with explained variance). Explain projection limits. Name alternatives and rationale, not their results. Compare external outcomes only after selection; call this post hoc, not independent validation. Discuss sensitivity, distance/compact-cluster assumptions, information loss and uncertainty; avoid causal or objectively true cluster claims.

## 8. Reproducibility and report

Save runnable code and separate log: features, formulas, counts, preprocessing order, settings, seeds, versions and diagnostics. Log reference deviations and reasons. Limit the analysis report to ONE PRINTED PAGE TOTAL, including all text, figures and tables. Include selected clustering results, design, preprocessing/transformation and selection rationale, plot, profiles and limits. No alternative clustering results. Verify page count and legibility. Skill appendix, if required, is outside the limit.
