"""논문 <표 3>~<표 8>, <그림 3> 수치를 원자료에서 재현한다.

사용법:
    python analysis/run_analysis.py data/responses.xlsx
결과는 results/ 폴더에 CSV와 요약 로그로 저장된다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from preprocess import FACTORS, load

OUT = Path(__file__).resolve().parent.parent / "results"
SEED = 2026
N_BOOT = 10_000
CONTROLS = ["나이", "직급", "재직기간", "최종학력"]
IVS = ["보상", "감정", "자기합리화"]
M, Y = "보안넛지", "기술유출의도"


def cronbach_alpha(x):
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def ols(data, y, xs):
    return sm.OLS(data[y], sm.add_constant(data[xs])).fit()


def std_beta(fit, data, y, xs):
    return fit.params[xs] * data[xs].std() / data[y].std()


def reliability(items, scores):
    rows = []
    for f, q in FACTORS.items():
        rows.append({"하위요인": f, "문항수": len(q), "alpha": round(cronbach_alpha(items[q]), 3)})
    desc = scores.agg(["mean", "var", "std", "min", "max"]).T.round(3)
    return pd.DataFrame(rows), desc


def validity(items):
    x = items.drop(columns=FACTORS[Y])
    chi2, p = calculate_bartlett_sphericity(x)
    _, kmo = calculate_kmo(x)
    # 주성분추출 4요인의 누적설명분산은 회전(배리맥스)과 무관하게 상위 4개 고유값의 합 / 문항수
    eig = np.sort(np.linalg.eigvalsh(x.corr().values))[::-1]
    cum = eig[:4].sum() / x.shape[1]
    k = x.shape[1]
    return {"bartlett_chi2": round(chi2, 3), "df": k * (k - 1) // 2, "p": p,
            "KMO": round(kmo, 3), "고유값(상위5)": eig[:5].round(3).tolist(),
            "누적설명분산(%)": round(cum * 100, 2)}


def correlations(data):
    cols = CONTROLS + IVS + [M, Y]
    pear = data[cols].corr(method="pearson")
    spear = data[cols].corr(method="spearman")
    # 대각선 아래 Pearson, 위 Spearman (논문 <그림 3>과 같은 배치)
    mat = pear.where(np.tril(np.ones(pear.shape, bool)), spear)
    return mat.round(3)


def hierarchical(data):
    steps = [CONTROLS, CONTROLS + IVS, CONTROLS + IVS + [M]]
    fits = [ols(data, Y, xs) for xs in steps]
    summary, coefs = [], []
    for i, (fit, xs) in enumerate(zip(fits, steps), start=1):
        row = {"모형": i, "R2": fit.rsquared, "adjR2": fit.rsquared_adj, "F": fit.fvalue, "p": fit.f_pvalue}
        if i > 1:
            f_change, p_change, _ = fit.compare_f_test(fits[i - 2])
            row.update(dR2=fit.rsquared - fits[i - 2].rsquared, dF=f_change, dF_p=p_change)
        summary.append(row)
        beta = std_beta(fit, data, Y, xs)
        for x in xs:
            coefs.append({"모형": i, "변인": x, "B": fit.params[x], "beta": beta[x],
                          "t": fit.tvalues[x], "p": fit.pvalues[x]})
    X = sm.add_constant(data[steps[-1]])
    vif = {x: variance_inflation_factor(X.values, j) for j, x in enumerate(X.columns) if x != "const"}
    coefs = pd.DataFrame(coefs)
    coefs["VIF(모형3)"] = coefs["변인"].map(vif)
    return pd.DataFrame(summary).round(3), coefs.round(3)


def mediation(data):
    """PROCESS Model 4 방식: 세 독립변인 동시투입, 인구통계 통제, 백분위 부트스트랩 CI."""
    xs = CONTROLS + IVS

    def effects(d):
        a = ols(d, M, xs).params[IVS]
        full = ols(d, Y, xs + [M]).params
        total = ols(d, Y, xs).params[IVS]
        return a, full[M], full[IVS], total

    a, b, direct, total = effects(data)
    point = pd.DataFrame({"a": a, "b": b, "직접효과": direct, "간접효과": a * b, "총효과": total})

    rng = np.random.default_rng(SEED)
    n = len(data)
    boot = {k: [] for k in ["간접효과", "직접효과", "총효과"]}
    for _ in range(N_BOOT):
        d = data.iloc[rng.integers(0, n, n)].reset_index(drop=True)
        a_, b_, dir_, tot_ = effects(d)
        boot["간접효과"].append(a_ * b_)
        boot["직접효과"].append(dir_)
        boot["총효과"].append(tot_)
    for k, draws in boot.items():
        draws = pd.DataFrame(draws)
        point[f"{k}_CI_low"] = draws.quantile(0.025)
        point[f"{k}_CI_high"] = draws.quantile(0.975)
    return point.round(3)


def main(path):
    OUT.mkdir(exist_ok=True)
    items, scores, demo = load(path)
    data = pd.concat([scores, demo], axis=1)

    alpha, desc = reliability(items, scores)
    val = validity(items)
    corr = correlations(data)
    summary, coefs = hierarchical(data)
    med = mediation(data)

    alpha.to_csv(OUT / "table3_reliability.csv", index=False, encoding="utf-8-sig")
    desc.to_csv(OUT / "table4_descriptives.csv", encoding="utf-8-sig")
    corr.to_csv(OUT / "figure3_correlations.csv", encoding="utf-8-sig")
    summary.to_csv(OUT / "table6_model_summary.csv", index=False, encoding="utf-8-sig")
    coefs.to_csv(OUT / "table6_coefficients.csv", index=False, encoding="utf-8-sig")
    med.to_csv(OUT / "table7_8_mediation.csv", encoding="utf-8-sig")

    with open(OUT / "summary.txt", "w", encoding="utf-8") as f:
        for title, obj in [("N", len(data)), ("타당도", val), ("<표 3> 신뢰도", alpha),
                           ("<표 4> 기초통계", desc), ("<그림 3> 상관(하: Pearson, 상: Spearman)", corr),
                           ("<표 6> 모형 요약", summary), ("<표 6> 계수", coefs),
                           (f"<표 7·8> 매개효과 (bootstrap {N_BOOT}, seed {SEED})", med)]:
            f.write(f"## {title}\n{obj}\n\n")
    print((OUT / "summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    main(sys.argv[1] if len(sys.argv) > 1 else "data/responses.xlsx")
