# Food Plant Experiment & Causal Analysis

## Quick start
1. Install Python 3.10+.
2. Run `pip install -r requirements.txt`.
3. Run `python food_plant_analysis.py`.

The script creates synthetic data with 300,000 batch records across three production lines, a stratified 30,000-row randomized experiment, and daily historical treatment/control region data. It then performs cleaning, power analysis, randomization checks, A/B estimation, segment analysis, regression/CUPED-style adjustment, and difference-in-differences.

## Important
The assignment refers to a provided experiment dataset, but none was attached to this conversation. The included data are **synthetic demonstration data**, not company records. Replace the CSVs in `data/` with the actual files and preserve the column names, or adapt the loading/column mapping in the script.

## Metric definitions
- Primary: process yield (%) = output kg / input kg × 100.
- Guardrails: wastage (%) and quality rejection rate (%); downtime is a secondary operational guardrail.
- Randomization: 1:1 within line × shift strata at batch level.
- A/B estimator: treatment mean minus control mean; Welch t-test and bootstrap 95% CI.
- CUPED-style adjustment: regression of post-period yield on treatment, pre-treatment baseline yield, line and shift. Baseline yield must be measured before treatment.
- Historical DiD: treated region × post interaction, with a pre-period differential-trend diagnostic.

## Design assumptions and practical notes
Power calculation uses a two-sided 5% significance level, 80% power, standard deviation 2.8 percentage points and minimum detectable effect 0.45 percentage points. The calculation is for independent batch-level observations. If batches are clustered by production day, machine, or line, inflate the sample size using a design effect: `1 + (average_cluster_size - 1) * ICC`.

Duration assumes 1,000 eligible batches per day total. In a real test, account for ramp-up, weekends, maintenance, and enough full production cycles. Pre-register exclusions and do not stop early based on interim p-values.

A non-significant pre-trend test does not prove parallel trends. Use a plot, multiple pre-periods, placebo dates, and operational knowledge. With only one treated and one control region, conventional standard errors may be unreliable; add more regions or use an appropriate synthetic-control / randomization-inference design where feasible.

## Output files
- `outputs/power_analysis.csv`
- `outputs/randomization_balance.csv`
- `outputs/ab_effects.csv`
- `outputs/cuped_regression.csv`
- `outputs/cuped_duration_saving.csv`
- `outputs/segment_effects.csv`
- `outputs/difference_in_differences.csv`
- `outputs/did_trends.png`
- `outputs/one_page_decision_memo.txt`

  ## Project Visualizations

### Production Analysis
![Production Analysis](media/production_analysis.png)

### Yield Comparison
![Yield Comparison](media/yield_comparison.png)

### Wastage Analysis
![Wastage Analysis](media/wastage_analysis.png)

### Causal Impact
![Causal Impact](media/causal_impact.png)
