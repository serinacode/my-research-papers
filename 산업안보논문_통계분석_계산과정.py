# -*- coding: utf-8 -*-
"""
내부자 기술 유출의 보안 넛지 매개 효과 연구 (2026 산업안보논문경진대회)
통계분석 계산과정 재현 코드

실행 방법
    pip install numpy pandas scipy statsmodels openpyxl
    python 산업안보논문_통계분석_계산과정.py "워크시트(응답).xlsx"

자료
    - 원자료: 워크시트(응답).xlsx (Google Forms 응답, 120명)
    - 2~15행(사전조사 14명, 5점 척도)은 제외 → 16~121행 106명(4점 척도)이 분석 표본
    - 개인을 특정할 수 있는 정보는 없음(타임스탬프·인구통계 범주만 존재)

분석 순서
    0. 자료 불러오기 및 부호화
    1. 역채점
    2. 하위요인 점수 산출
    3. 신뢰도(Cronbach's α, 문항-총점 상관)
    4. 타당도(KMO, Bartlett, 주성분 추출 + 배리맥스 회전)
    5. 기초통계(<표 4>)
    6. 인구통계 빈도 및 집단별 유출의도 평균(<표 5>)
    7. 상관분석(Pearson / Spearman, <그림 3>)
    8. 위계적 회귀분석(<표 6>)
    9. 매개효과 분석(PROCESS Model 4 방식, 10,000회 부트스트랩, <표 7>·<표 8>)
   10. 보충: 보안 넛지 제시 전(Q1)·후(Q24) 대응표본 검정
"""

import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

np.set_printoptions(suppress=True)
PATH = sys.argv[1] if len(sys.argv) > 1 else "워크시트(응답).xlsx"
SEED = 2026          # 부트스트랩 재현을 위한 난수 시드
N_BOOT = 10000       # 부트스트랩 반복 횟수

# ---------------------------------------------------------------------------
# 0. 자료 불러오기 및 부호화
# ---------------------------------------------------------------------------
raw = pd.read_excel(PATH, header=0)                 # 1행 = 문항 제목
raw = raw.iloc[14:].reset_index(drop=True)          # 엑셀 2~15행(사전조사 14명) 제외 → 106명
assert len(raw) == 106

# 엑셀 열 위치(0부터): 1 나이, 2 성별, 3 업종, 4 직급, 5 직무, 6 재직기간, 7 최종학력, 8 결혼
# 9~30 = Q1~Q22, 31 = 빈 열("32열"), 32 = Q23, 33 = Q24
qcols = list(range(9, 31)) + [32, 33]
likert = {"전혀 그렇지 않다": 1, "그렇지 않다": 2, "그렇다": 3, "매우 그렇다": 4}   # 4점 척도
df = pd.DataFrame({f"Q{i+1}": raw.iloc[:, c].map(likert) for i, c in enumerate(qcols)})
assert df.notna().all().all()                        # '보통이다'나 결측이 없는지 확인

# 나이: 20대=1, 30대=2, 40대=3, 50대 이상(50대·60대 이상)=4
df["나이"] = raw.iloc[:, 1].map({"20대": 1, "30대": 2, "40대": 3, "50대": 4, "60대 이상": 4})

# 직급: 사원/주임급=1, 대리/과장급·기타=2, 차장/부장급·학계 및 연구직=3, 임원 및 경영진=4 (공동저자 합의)
rank_map = {
    "인턴": 1, "사원": 1, "주임": 1, "매니저": 1, "직원": 1, "기사": 1,
    "대리": 2, "과장": 2, "선임연구원": 2, "프리랜서": 2, "교사": 2, "소장": 2,
    "부장": 3, "차장": 3, "책임": 3, "팀장": 3,
    "대학원생": 3, "교수": 3, "조교수": 3, "석사 연구원": 3, "석사": 3,
    "대표": 4, "상무": 4, "이사": 4, "대표이사": 4, "사장": 4,
}
df["직급"] = raw.iloc[:, 4].str.strip().map(rank_map)
assert df["직급"].notna().all()

# 재직기간: 자유기술("1년 6개월")을 연 단위로 바꾼 뒤 5구간으로 부호화
def to_years(s):
    s = str(s)
    y = re.search(r"(\d+)\s*년", s)
    m = re.search(r"(\d+)\s*개월", s)
    return (int(y.group(1)) if y else 0) + (int(m.group(1)) / 12 if m else 0)

years = raw.iloc[:, 6].map(to_years)
# 3년 미만=1, 3~7년 미만=2, 7~12년 미만=3, 12~20년 미만=4, 20년 이상=5
df["재직기간"] = pd.cut(years, [-1, 3, 7, 12, 20, 100], right=False, labels=[1, 2, 3, 4, 5]).astype(int)

# 최종학력: 고등학교=1, 전문대=2, 대학교(4년제)=3, 석사=4, 박사=5
df["최종학력"] = raw.iloc[:, 7].map({"고등학교": 1, "전문대학(2·3년제) 졸업": 2, "대학교(4년제 이상)": 3,
                                     "대학원 석사": 4, "대학원 박사": 5})

# ---------------------------------------------------------------------------
# 1. 역채점: 4점 척도이므로 역채점 점수 = 5 - 원점수
#    Q8(장기 경력이 더 중요)과 Q11(조직 피해가 마음에 걸림)은 '보상' 요인 안에서
#    점수가 높을수록 보상 인식이 '낮은' 방향이므로 뒤집는다.
# ---------------------------------------------------------------------------
for q in ["Q8", "Q11"]:
    df[q] = 5 - df[q]

# ---------------------------------------------------------------------------
# 2. 하위요인 점수 = 요인에 속한 문항의 산술평균 (1~4점)
# ---------------------------------------------------------------------------
FACTORS = {
    "보상": ["Q2", "Q8", "Q11", "Q12"],
    "감정": ["Q3", "Q5", "Q7", "Q9", "Q10"],
    "자기합리화": ["Q4", "Q13", "Q14", "Q15", "Q16"],
    "보안넛지": ["Q17", "Q18", "Q19", "Q20", "Q21", "Q22"],
    "유출의도": ["Q1", "Q6", "Q23", "Q24"],
}
for f, items in FACTORS.items():
    df[f] = df[items].mean(axis=1)

# ---------------------------------------------------------------------------
# 3. 신뢰도
#    Cronbach's α = k/(k-1) × (1 - Σ문항분산 / 총점분산)
#    수정된 문항-총점 상관 = 해당 문항과 '그 문항을 뺀 나머지 문항 합' 사이의 Pearson r
# ---------------------------------------------------------------------------
def cronbach_alpha(x):
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))

print("\n[3] 신뢰도")
itc_all = []
for f, items in FACTORS.items():
    x = df[items]
    itc = [np.corrcoef(x[i], x.drop(columns=i).sum(axis=1))[0, 1] for i in items]
    itc_all += itc
    print(f"  {f:6s} k={len(items)} α={cronbach_alpha(x):.3f}  문항-총점 r 범위 {min(itc):.2f}~{max(itc):.2f}")
print(f"  전체 문항-총점 r 범위: {min(itc_all):.2f} ~ {max(itc_all):.2f}")

# ---------------------------------------------------------------------------
# 4. 타당도: 독립·매개변인 20문항(유출의도 4문항 제외)
# ---------------------------------------------------------------------------
efa_items = FACTORS["보상"] + FACTORS["감정"] + FACTORS["자기합리화"] + FACTORS["보안넛지"]
X = df[efa_items].values.astype(float)
n, p = X.shape
R = np.corrcoef(X, rowvar=False)                     # 20×20 상관행렬

# 4-1. Bartlett 구형성 검정: χ² = -(n-1-(2p+5)/6) × ln|R|,  자유도 = p(p-1)/2
chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
dof = p * (p - 1) // 2
print(f"\n[4] Bartlett χ²({dof}) = {chi2:.3f}, p = {stats.chi2.sf(chi2, dof):.2e}")

# 4-2. KMO = Σr² / (Σr² + Σ편상관²)   (대각선 제외)
Rinv = np.linalg.inv(R)
partial = -Rinv / np.sqrt(np.outer(np.diag(Rinv), np.diag(Rinv)))
off = ~np.eye(p, dtype=bool)
kmo = (R[off] ** 2).sum() / ((R[off] ** 2).sum() + (partial[off] ** 2).sum())
print(f"    KMO = {kmo:.3f}")

# 4-3. 주성분 추출: 상관행렬의 고유값 분해, 부하량 = 고유벡터 × √고유값
eigval, eigvec = np.linalg.eigh(R)
order = np.argsort(eigval)[::-1]
eigval, eigvec = eigval[order], eigvec[:, order]
k = 4
loadings = eigvec[:, :k] * np.sqrt(eigval[:k])
print(f"    고유값 상위 6개: {np.round(eigval[:6], 3)}")
print(f"    4요인 누적 설명분산 = {eigval[:k].sum() / p * 100:.2f}%")

# 4-4. 배리맥스 회전(Kaiser, 1958) - 회전해도 누적 설명분산은 변하지 않는다
def varimax(L, gamma=1.0, q=100, tol=1e-6):
    pp, kk = L.shape
    Rm = np.eye(kk)
    d = 0
    for _ in range(q):
        d_old = d
        Lam = L @ Rm
        u, s, vh = np.linalg.svd(L.T @ (Lam ** 3 - (gamma / pp) * Lam @ np.diag(np.diag(Lam.T @ Lam))))
        Rm = u @ vh
        d = s.sum()
        if d_old != 0 and d / d_old < 1 + tol:
            break
    return L @ Rm

rot = varimax(loadings)
print("    회전 후 요인부하량(|λ|≥.40만 표시)")
for name, row in zip(efa_items, rot):
    print("     ", name, " ".join(f"{v:6.2f}" if abs(v) >= .40 else "     ." for v in row))

# ---------------------------------------------------------------------------
# 5. 기초통계 (<표 4>): 평균, 분산(n-1), 표준편차(n-1), 최솟값, 최댓값
# ---------------------------------------------------------------------------
print("\n[5] 기초통계")
for f in FACTORS:
    s = df[f]
    print(f"  {f:6s} M={s.mean():.3f} Var={s.var(ddof=1):.3f} SD={s.std(ddof=1):.3f} "
          f"min={s.min():.2f} max={s.max():.2f} 왜도={stats.skew(s, bias=False):.3f} "
          f"첨도={stats.kurtosis(s, bias=False):.3f} Shapiro p={stats.shapiro(s).pvalue:.4f}")

# ---------------------------------------------------------------------------
# 6. 인구통계 빈도, 비율(%), 집단별 유출의도 평균·표준편차 (<표 5>)
# ---------------------------------------------------------------------------
print("\n[6] 인구통계 (빈도 / % / 유출의도 M / SD)")
demo_cols = {"성별": 2, "결혼여부": 8, "나이": 1, "직급원문": 4, "최종학력": 7}
for label, c in demo_cols.items():
    g = df["유출의도"].groupby(raw.iloc[:, c].astype(str).str.strip())
    print(f"  <{label}>")
    for key, s in g:
        print(f"    {key:14s} {len(s):3d} {len(s)/len(df)*100:6.2f}% {s.mean():.2f} {s.std(ddof=1):.2f}")
g = df["유출의도"].groupby(df["재직기간"])
print("  <재직기간 구간 1~5>")
for key, s in g:
    print(f"    {key} {len(s):3d} {len(s)/len(df)*100:6.2f}% {s.mean():.2f} {s.std(ddof=1):.2f}")

# ---------------------------------------------------------------------------
# 7. 상관분석: Pearson r(선형관계)과 Spearman ρ(순위관계)를 모두 산출
#    유의확률은 t = r√(n-2)/√(1-r²), 자유도 n-2 로 계산(scipy 기본)
# ---------------------------------------------------------------------------
V = ["나이", "직급", "재직기간", "최종학력", "보상", "감정", "자기합리화", "보안넛지", "유출의도"]
print("\n[7] 상관행렬 (대각선 아래 Pearson, 위 Spearman)")
for i, a in enumerate(V):
    cells = []
    for j, b in enumerate(V):
        if i == j:
            cells.append("   1   ")
        else:
            r, pv = (stats.pearsonr if i > j else stats.spearmanr)(df[a], df[b])
            star = "***" if pv < .001 else "**" if pv < .01 else "*" if pv < .05 else ""
            cells.append(f"{r:6.3f}{star:3s}")
    print(f"  {a:6s}", " ".join(cells))

# ---------------------------------------------------------------------------
# 8. 위계적 회귀분석 (<표 6>)
#    β(표준화 계수) = 모든 변수를 z점수로 바꾼 뒤 OLS를 적합한 계수
#    ΔF = [(R²₂ - R²₁)/Δk] / [(1 - R²₂)/(n - k₂ - 1)]
#    VIF_j = 1 / (1 - R²_j),  R²_j = 변수 j를 나머지 설명변수로 회귀한 결정계수
# ---------------------------------------------------------------------------
Z = (df[V] - df[V].mean()) / df[V].std(ddof=1)
steps = [["나이", "직급", "재직기간", "최종학력"],
         ["보상", "감정", "자기합리화"],
         ["보안넛지"]]
print("\n[8] 위계적 회귀 (종속: 유출의도)")
prev, cols = None, []
for s_i, add in enumerate(steps, 1):
    cols = cols + add
    m = sm.OLS(Z["유출의도"], sm.add_constant(Z[cols])).fit()
    line = f"  모형{s_i}: R²={m.rsquared:.3f} adjR²={m.rsquared_adj:.3f} F({int(m.df_model)},{int(m.df_resid)})={m.fvalue:.2f} p={m.f_pvalue:.4f}"
    if prev is not None:
        dR2 = m.rsquared - prev.rsquared
        dF = (dR2 / len(add)) / ((1 - m.rsquared) / m.df_resid)
        line += f"  ΔR²={dR2:.3f} ΔF={dF:.2f} p={stats.f.sf(dF, len(add), m.df_resid):.4f}"
    print(line)
    for c in cols:
        print(f"     {c:6s} β={m.params[c]:7.3f} t={m.tvalues[c]:6.2f} p={m.pvalues[c]:.3f}")
    prev = m
Xv = Z[cols].values
for j, c in enumerate(cols):
    r2j = sm.OLS(Xv[:, j], sm.add_constant(np.delete(Xv, j, axis=1))).fit().rsquared
    print(f"     VIF {c:6s} = {1 / (1 - r2j):.2f}")
# 강건성 확인: 이분산에 강건한 HC3 표준오차
hc3 = sm.OLS(Z["유출의도"], sm.add_constant(Z[cols])).fit(cov_type="HC3")
print("     HC3 p:", {c: round(hc3.pvalues[c], 3) for c in cols})

# ---------------------------------------------------------------------------
# 9. 매개효과: PROCESS Model 4 방식(병렬 X 3개 동시 투입, 매개 M 1개, 공변량 4개)
#    a 경로: M = i + a1·보상 + a2·감정 + a3·자기합리화 + 공변량
#    b, c' 경로: Y = i + c'1·보상 + c'2·감정 + c'3·자기합리화 + b·M + 공변량
#    총효과 c: Y = i + c1·보상 + c2·감정 + c3·자기합리화 + 공변량
#    간접효과 = a × b,  총효과 = 직접효과 + 간접효과 (OLS에서 정확히 성립)
#    95% 신뢰구간 = 10,000회 복원추출 부트스트랩 간접효과 분포의 2.5·97.5 백분위
# ---------------------------------------------------------------------------
COV = ["나이", "직급", "재직기간", "최종학력"]
XS = ["보상", "감정", "자기합리화"]

def paths(d):
    a = sm.OLS(d["보안넛지"], sm.add_constant(d[XS + COV])).fit()
    y = sm.OLS(d["유출의도"], sm.add_constant(d[XS + ["보안넛지"] + COV])).fit()
    c = sm.OLS(d["유출의도"], sm.add_constant(d[XS + COV])).fit()
    return a, y, c

a_m, y_m, c_m = paths(df)
print("\n[9] 매개효과 (비표준화 B)")
print(f"  a모형: R²={a_m.rsquared:.3f} F({int(a_m.df_model)},{int(a_m.df_resid)})={a_m.fvalue:.2f}")
za = sm.OLS(Z["보안넛지"], sm.add_constant(Z[XS + COV])).fit()
for x in XS:
    print(f"  {x}→보안넛지 a={a_m.params[x]:.3f} SE={a_m.bse[x]:.3f} β={za.params[x]:.3f} "
          f"t={a_m.tvalues[x]:.2f} p={a_m.pvalues[x]:.3f}")
b = y_m.params["보안넛지"]
print(f"  보안넛지→유출의도 b={b:.3f} SE={y_m.bse['보안넛지']:.3f} p={y_m.pvalues['보안넛지']:.3f}")

rng = np.random.default_rng(SEED)
arr = df[XS + COV + ["보안넛지", "유출의도"]].reset_index(drop=True)
boot = {x: {"tot": [], "dir": [], "ind": []} for x in XS}
for _ in range(N_BOOT):
    d = arr.iloc[rng.integers(0, len(arr), len(arr))]          # 106명을 복원추출
    ba, by, bc = paths(d)
    for x in XS:
        boot[x]["ind"].append(ba.params[x] * by.params["보안넛지"])
        boot[x]["dir"].append(by.params[x])
        boot[x]["tot"].append(bc.params[x])

for x in XS:
    ind = a_m.params[x] * b
    ci = {k: np.percentile(v, [2.5, 97.5]) for k, v in boot[x].items()}
    print(f"  {x:6s} 총효과 {c_m.params[x]:.3f} [{ci['tot'][0]:.3f}, {ci['tot'][1]:.3f}]  "
          f"직접 {y_m.params[x]:.3f} [{ci['dir'][0]:.3f}, {ci['dir'][1]:.3f}]  "
          f"간접 {ind:.3f} [{ci['ind'][0]:.3f}, {ci['ind'][1]:.3f}]  "
          f"간접/총 = {ind / c_m.params[x] * 100:.1f}%")

# ---------------------------------------------------------------------------
# 10. 보충: 넛지 제시 전 유출의향(Q1) vs 제시 후 유출의향(Q24)
#     대응표본 t 검정, Wilcoxon 부호순위 검정, Cohen's dz = 평균차 / 차이의 SD
# ---------------------------------------------------------------------------
diff = df["Q24"] - df["Q1"]
t = stats.ttest_rel(df["Q24"], df["Q1"])
w = stats.wilcoxon(df["Q24"], df["Q1"])
print(f"\n[10] Q1 M={df['Q1'].mean():.3f} → Q24 M={df['Q24'].mean():.3f}, "
      f"t({len(df)-1})={t.statistic:.3f} p={t.pvalue:.4g}, Wilcoxon p={w.pvalue:.4g}, "
      f"dz={diff.mean() / diff.std(ddof=1):.3f}")
print(f"     감소 {int((diff < 0).sum())}명 / 동일 {int((diff == 0).sum())}명 / 증가 {int((diff > 0).sum())}명")

# 보상 인식 상위 1/3 vs 하위 1/3에서 넛지 전후 변화 비교(결론의 '보상 민감 집단' 근거)
hi = df["보상"] >= df["보상"].quantile(2 / 3)
lo = df["보상"] <= df["보상"].quantile(1 / 3)
for lab, mask in [("보상 상위", hi), ("보상 하위", lo)]:
    dd = diff[mask]
    print(f"     {lab} n={mask.sum()} Q1 M={df.loc[mask,'Q1'].mean():.2f} Q24 M={df.loc[mask,'Q24'].mean():.2f} "
          f"변화 {dd.mean():.2f}, Wilcoxon p={stats.wilcoxon(dd[dd != 0]).pvalue if (dd != 0).any() else float('nan'):.4g}")
