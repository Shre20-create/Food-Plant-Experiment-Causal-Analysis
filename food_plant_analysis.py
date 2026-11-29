"""
Food Plant Experiment & Causal Analysis
Run: pip install -r requirements.txt
     python food_plant_analysis.py
Creates synthetic input data (300,000 production rows), runs A/B and DiD analyses,
and saves tables/figures in outputs/. Replace synthetic CSVs with real records
using the column definitions in README.md.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
import statsmodels.formula.api as smf
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportions_ztest
import matplotlib.pyplot as plt

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)

def normalize_supplier(s):
    """Normalize common spelling/spacing/case variants."""
    x = str(s).strip().lower()
    mapping = {
        "fresh farms": "Fresh Farms", "freshfarm": "Fresh Farms",
        "fresh farms ltd": "Fresh Farms", "agri source": "Agri Source",
        "agrisource": "Agri Source", "green valley": "Green Valley",
        "greenvalley": "Green Valley"
    }
    return mapping.get(x, x.title())

def generate_data():
    # 300,000 batch-level operational records across 3 lines.
    n = 300_000
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 270, n), unit="D")
    line = rng.choice(["Line A", "Line B", "Line C"], n, p=[.36, .34, .30])
    shift = rng.choice(["Day", "Evening", "Night"], n, p=[.40, .35, .25])
    suppliers_raw = rng.choice(
        ["Fresh Farms", " fresh farms ", "FreshFarm", "FRESH FARMS LTD",
         "Agri Source", "agrisource", "AGRI SOURCE", "Green Valley", "greenvalley"], n)
    raw_kg = rng.normal(520, 65, n).clip(250, 850)
    # Store a mix of kg and grams to demonstrate unit normalization.
    unit = rng.choice(["kg", "g"], n, p=[.82, .18])
    raw_weight = np.where(unit == "kg", raw_kg, raw_kg * 1000)
    moisture = rng.normal(71, 4, n)
    moisture[(shift == "Night") & (rng.random(n) < .13)] = np.nan
    machine_age = rng.integers(1, 13, n)
    # Small realistic process-yield variation by line and night shift.
    line_effect = pd.Series(line).map({"Line A": .4, "Line B": 0, "Line C": -.35}).to_numpy()
    yield_pct = (92 + line_effect - .22*(shift == "Night")
                 - .045*(machine_age-6) + .08*(moisture-71)
                 + rng.normal(0, 2.7, n)).clip(75, 99.5)
    wastage_pct = (100-yield_pct) + rng.normal(0, .35, n)
    reject_rate = (2.5 + .12*(shift == "Night") + .08*(machine_age-6)
                   + rng.normal(0, .8, n)).clip(.1, 8)
    produced_kg = raw_kg * yield_pct / 100
    ops = pd.DataFrame({
        "batch_id": [f"B{i:06d}" for i in range(n)], "date": dates,
        "line": line, "shift": shift, "supplier_raw": suppliers_raw,
        "raw_weight": raw_weight, "weight_unit": unit,
        "moisture_pct": moisture, "machine_age_years": machine_age,
        "input_kg": raw_kg, "output_kg": produced_kg,
        "process_yield_pct": yield_pct, "wastage_pct": wastage_pct,
        "quality_rejection_rate_pct": reject_rate
    })
    ops.to_csv(DATA/"production_batches_300k.csv", index=False)

    # Balanced, stratified randomized experiment: 30,000 batches.
    m = 30_000
    exp_line = rng.choice(["Line A", "Line B", "Line C"], m)
    exp_shift = rng.choice(["Day", "Evening", "Night"], m)
    strata = pd.Series(exp_line + "|" + exp_shift)
    treatment = np.zeros(m, dtype=int)
    for _, idx in strata.groupby(strata).groups.items():
        idx = np.asarray(list(idx))
        rng.shuffle(idx)
        treatment[idx[:len(idx)//2]] = 1
    baseline = rng.normal(91.8, 2.8, m)
    # Intervention effect +0.45 percentage points.
    post_yield = baseline + .45*treatment + rng.normal(0, 1.8, m)
    exp = pd.DataFrame({
        "batch_id": [f"E{i:05d}" for i in range(m)],
        "treatment": treatment, "line": exp_line, "shift": exp_shift,
        "supplier": rng.choice(["Fresh Farms","Agri Source","Green Valley"], m),
        "baseline_yield_pct": baseline,
        "process_yield_pct": post_yield.clip(75, 100),
        "wastage_pct": (100-post_yield + rng.normal(0,.25,m)).clip(0,30),
        "quality_rejection_rate_pct": (2.5-.08*treatment+rng.normal(0,.65,m)).clip(0,10),
        "downtime_minutes": (18-0.5*treatment+rng.normal(0,5,m)).clip(0,60)
    })
    exp.to_csv(DATA/"ab_experiment.csv", index=False)

    # Historical non-randomized rollout: treatment region changed in post period.
    days = pd.date_range("2025-07-01", periods=180, freq="D")
    rows=[]
    for region, treated in [("Jaipur",1),("Ajmer_Control",0)]:
        for j, day in enumerate(days):
            post = int(j >= 90)
            seasonal = 0.012*np.sin(2*np.pi*j/90)
            common_trend = .002*j/30
            base = 91.5 + seasonal + common_trend + rng.normal(0,.18)
            effect = .55 if (treated and post) else 0
            rows.append([day, region, treated, post, base+effect])
    hist = pd.DataFrame(rows, columns=["date","region","treated_region","post","yield_pct"])
    hist.to_csv(DATA/"historical_region_daily.csv", index=False)

def clean_production():
    df = pd.read_csv(DATA/"production_batches_300k.csv", parse_dates=["date"])
    df["supplier"] = df["supplier_raw"].map(normalize_supplier)
    df["input_weight_kg"] = np.where(df["weight_unit"].eq("g"),
                                      df["raw_weight"]/1000, df["raw_weight"])
    # Impute moisture within line x shift using group median; retain missingness flag.
    df["moisture_missing"] = df["moisture_pct"].isna().astype(int)
    med = df.groupby(["line","shift"])["moisture_pct"].transform("median")
    df["moisture_pct"] = df["moisture_pct"].fillna(med)
    df.to_csv(OUT/"cleaned_production_sample.csv", index=False)
    print("Production rows:", len(df), "| standardized suppliers:", df.supplier.nunique())
    print("Night-shift moisture missing rate:", round(df.loc[df.shift=="Night","moisture_missing"].mean(),4))
    return df

def power_analysis():
    # Continuous primary outcome: process yield in percentage points.
    alpha, power, sigma, mde = .05, .80, 2.8, .45
    d = mde/sigma
    n = int(np.ceil(TTestIndPower().solve_power(effect_size=d, alpha=alpha,
                                                 power=power, ratio=1,
                                                 alternative="two-sided")))
    daily_batches = 1000
    duration = int(np.ceil((2*n)/daily_batches))
    result = pd.DataFrame([{
        "primary_metric":"Process yield (%)", "baseline_sd_pp":sigma,
        "minimum_detectable_effect_pp":mde, "alpha":alpha, "power":power,
        "required_n_per_arm":n, "total_n":2*n,
        "estimated_days_at_1000_batches_per_day":duration
    }])
    result.to_csv(OUT/"power_analysis.csv", index=False)
    print("\nPOWER ANALYSIS\n", result.to_string(index=False))
    return n

def ci_diff(a,b, reps=3000):
    """Bootstrap CI for mean(a)-mean(b)."""
    a=np.asarray(a); b=np.asarray(b)
    point=a.mean()-b.mean()
    boots=np.empty(reps)
    for i in range(reps):
        boots[i]=rng.choice(a,len(a),replace=True).mean()-rng.choice(b,len(b),replace=True).mean()
    return point, *np.quantile(boots,[.025,.975])

def ab_analysis():
    df=pd.read_csv(DATA/"ab_experiment.csv")
    # Sample ratio mismatch test against 50:50 allocation.
    counts=df.treatment.value_counts().reindex([0,1],fill_value=0)
    chi2,p_srm=stats.chisquare(counts.values, f_exp=[len(df)/2,len(df)/2])
    # Balance: standardized mean differences for numeric/categorical covariates.
    balance=[]
    for col in ["baseline_yield_pct"]:
        x=df.loc[df.treatment==1,col]; y=df.loc[df.treatment==0,col]
        pooled=np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2)
        balance.append([col,(x.mean()-y.mean())/pooled])
    for col in ["line","shift","supplier"]:
        levels=sorted(df[col].unique())
        for level in levels:
            p1=(df.loc[df.treatment==1,col]==level).mean()
            p0=(df.loc[df.treatment==0,col]==level).mean()
            denom=np.sqrt((p1*(1-p1)+p0*(1-p0))/2)
            balance.append([f"{col}={level}",(p1-p0)/denom if denom else 0])
    pd.DataFrame(balance,columns=["covariate","standardized_mean_difference"]).to_csv(OUT/"randomization_balance.csv",index=False)

    results=[]
    for metric in ["process_yield_pct","wastage_pct","quality_rejection_rate_pct","downtime_minutes"]:
        t=df.loc[df.treatment==1,metric].dropna()
        c=df.loc[df.treatment==0,metric].dropna()
        diff=t.mean()-c.mean()
        se=np.sqrt(t.var(ddof=1)/len(t)+c.var(ddof=1)/len(c))
        dof=(t.var(ddof=1)/len(t)+c.var(ddof=1)/len(c))**2/(
            (t.var(ddof=1)/len(t))**2/(len(t)-1)+(c.var(ddof=1)/len(c))**2/(len(c)-1))
        crit=stats.t.ppf(.975,dof)
        p=stats.ttest_ind(t,c,equal_var=False).pvalue
        boot,lo,hi=ci_diff(t,c)
        results.append([metric,len(t),len(c),diff,diff-crit*se,diff+crit*se,p,lo,hi])
    res=pd.DataFrame(results,columns=["metric","n_treatment","n_control","effect_treat_minus_control",
        "t_ci_low","t_ci_high","welch_p_value","bootstrap_ci_low","bootstrap_ci_high"])
    res.to_csv(OUT/"ab_effects.csv",index=False)

    # CUPED/regression adjustment for primary metric using pre-treatment baseline yield.
    model=smf.ols("process_yield_pct ~ treatment + baseline_yield_pct + C(line) + C(shift)",data=df).fit(cov_type="HC3")
    ci=model.conf_int().loc["treatment"]
    cuped=pd.DataFrame([{"adjusted_effect_pp":model.params["treatment"],"ci_low":ci.iloc[0],
                         "ci_high":ci.iloc[1],"p_value":model.pvalues["treatment"],
                         "r_squared":model.rsquared}])
    cuped.to_csv(OUT/"cuped_regression.csv",index=False)
    # Approximate variance reduction and duration ratio from raw vs adjusted SE.
    raw=smf.ols("process_yield_pct ~ treatment",data=df).fit()
    variance_reduction=max(0,1-(model.bse["treatment"]**2/raw.bse["treatment"]**2))
    pd.DataFrame([{"variance_reduction_fraction":variance_reduction,
                   "estimated_duration_reduction_fraction":variance_reduction,
                   "raw_se":raw.bse["treatment"],"adjusted_se":model.bse["treatment"]}]).to_csv(
                       OUT/"cuped_duration_saving.csv",index=False)

    # Segment effects, with confidence intervals; interpret cautiously.
    seg=[]
    for dimension in ["line","shift","supplier"]:
        for group,g in df.groupby(dimension):
            a=g.loc[g.treatment==1,"process_yield_pct"]
            b=g.loc[g.treatment==0,"process_yield_pct"]
            d,lo,hi=ci_diff(a,b,reps=1200)
            seg.append([dimension,group,len(a),len(b),d,lo,hi])
    pd.DataFrame(seg,columns=["segment_type","segment","n_treatment","n_control",
        "effect_pp","bootstrap_ci_low","bootstrap_ci_high"]).to_csv(OUT/"segment_effects.csv",index=False)

    print("\nSRM counts:", counts.to_dict(), "chi-square p:", round(p_srm,5))
    print("\nA/B EFFECTS\n",res.to_string(index=False))
    print("\nCUPED / REGRESSION\n",cuped.to_string(index=False))
    print("\nVariance reduction:",round(variance_reduction*100,1),"%")
    return res, p_srm

def did_analysis():
    df=pd.read_csv(DATA/"historical_region_daily.csv",parse_dates=["date"])
    # Plot pre-period trends and save.
    daily=df.groupby(["date","treated_region"],as_index=False).yield_pct.mean()
    for tr, g in daily.groupby("treated_region"):
        plt.plot(g.date,g.yield_pct,label="Jaipur treatment" if tr else "Ajmer control")
    plt.axvline(df.loc[df.post==1,"date"].min(),linestyle="--",label="Rollout")
    plt.xlabel("Date"); plt.ylabel("Yield (%)"); plt.title("Historical yield trends")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT/"did_trends.png",dpi=150); plt.close()

    # Parallel trends diagnostic: treatment x time slope in pre-period.
    pre=df[df.post==0].copy()
    pre["day_index"]=(pre.date-pre.date.min()).dt.days
    trend=smf.ols("yield_pct ~ treated_region * day_index",data=pre).fit(cov_type="HC3")
    trend_ci=trend.conf_int().loc["treated_region:day_index"]
    # Difference-in-differences regression.
    did=smf.ols("yield_pct ~ treated_region * post",data=df).fit(cov_type="HC3")
    ci=did.conf_int().loc["treated_region:post"]
    result=pd.DataFrame([{
        "did_effect_pp":did.params["treated_region:post"],"ci_low":ci.iloc[0],
        "ci_high":ci.iloc[1],"p_value":did.pvalues["treated_region:post"],
        "pretrend_interaction_slope":trend.params["treated_region:day_index"],
        "pretrend_ci_low":trend_ci.iloc[0],"pretrend_ci_high":trend_ci.iloc[1],
        "pretrend_p_value":trend.pvalues["treated_region:day_index"]
    }])
    result.to_csv(OUT/"difference_in_differences.csv",index=False)
    print("\nDID RESULT\n",result.to_string(index=False))
    return result

def main():
    if not (DATA/"production_batches_300k.csv").exists():
        generate_data()
    clean_production()
    power_analysis()
    ab, srm = ab_analysis()
    did = did_analysis()
    # Automated conservative recommendation: demonstrate decision logic, not a substitute for business thresholds.
    primary=ab.loc[ab.metric=="process_yield_pct"].iloc[0]
    guard=ab[ab.metric.isin(["wastage_pct","quality_rejection_rate_pct"])]
    positive=primary.bootstrap_ci_low>0
    guards_ok=all((r.effect_treat_minus_control <= .10) for _,r in guard.iterrows())
    recommendation="GO" if positive and guards_ok and srm>.001 else "EXTEND / INVESTIGATE"
    memo=f"""DECISION MEMO — FOOD PLANT INITIATIVE

Recommendation: {recommendation}

Randomized A/B test:
- Process-yield effect (treatment minus control): {primary.effect_treat_minus_control:.3f} percentage points.
- 95% bootstrap CI: [{primary.bootstrap_ci_low:.3f}, {primary.bootstrap_ci_high:.3f}].
- SRM p-value: {srm:.4g}.
- Guardrail effects are reported in outputs/ab_effects.csv. Review their confidence intervals against pre-agreed non-inferiority limits.

Historical rollout (DiD):
- Estimated effect: {did.iloc[0].did_effect_pp:.3f} pp; 95% CI [{did.iloc[0].ci_low:.3f}, {did.iloc[0].ci_high:.3f}].
- Pre-trend interaction p-value: {did.iloc[0].pretrend_p_value:.4g}. A non-significant test does not prove parallel trends; inspect the trend plot and use domain knowledge.

Decision caveats:
- Synthetic data are used for this demonstration; replace with the company's actual randomized and historical data.
- Confirm that randomization occurred at the batch level without spillovers between batches.
- Verify metric definitions, missingness mechanisms, supplier normalization and unit conversion.
- Do not launch if quality/safety guardrails breach pre-specified limits, even if yield improves.
"""
    (OUT/"one_page_decision_memo.txt").write_text(memo,encoding="utf-8")
    print("\n",memo)
    print("Outputs saved to:",OUT)

if __name__=="__main__":
    main()
