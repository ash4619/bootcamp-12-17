# /ab-test-analysis: Kevin.csv 이메일 발송 A/B 테스트
# ---- 분석 전 고정한 기준 (팀 설계도 기반) ----
# 바꾸려는 것  : 메일 발송 여부 → 처치 = Mens E-Mail + Womens E-Mail, 대조 = No E-Mail
# 주 지표      : conversion (2주 내 구매, 분모 = 배정된 전체 고객, ITT)
# 판단 기준    : (발송 − 미발송) 95% 신뢰구간 하한 > 0 이면 채택
# MDE          : +0.3%p
# 필요 표본    : 그룹당 12,500명 (설계서) — 실제 그룹당 약 21,300명으로 충족
# 보조(결정에 안 씀): 메일 종류별 비교(Bonferroni α=0.025), visit, spend
# 가드레일     : 구독취소·스팸신고 → 데이터에 없음
# 기간 효과    : 날짜 컬럼 없음 → 생략
# 세그먼트     : newbie, channel, zip_code, history_segment (가설로만)
# 민감도 분석  : 완전 중복 행 제거 후 재계산 (주 분석은 원본 그대로)
from math import sqrt
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
import statsmodels.formula.api as smf
from scipy.stats import chi2, norm
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "output" / "charts"
MDE = 0.3  # %p

df = pd.read_csv(ROOT / "data" / "Kevin.csv", encoding="utf-8-sig")
df["발송"] = (df["segment"] != "No E-Mail").astype(int)
print("== 1. 데이터 ==", df.shape, "| 결측", int(df.isna().sum().sum()), "| 완전중복", int(df.duplicated().sum()))
print(pd.crosstab(df["segment"], df["발송"]).to_string())


def compare(d, label, treat_mask=None, ctrl_mask=None, alpha=0.05, y="conversion"):
    t = d[d["발송"] == 1] if treat_mask is None else d[treat_mask(d)]
    c = d[d["발송"] == 0] if ctrl_mask is None else d[ctrl_mask(d)]
    nt, nc, kt, kc = len(t), len(c), int(t[y].sum()), int(c[y].sum())
    pt, pc = kt / nt, kc / nc
    _, p = proportions_ztest([kt, kc], [nt, nc])
    lo, hi = confint_proportions_2indep(kt, nt, kc, nc, method="wald", alpha=alpha)
    return dict(구분=label, n미발송=nc, n발송=nt, 전환미발송=kc, 전환발송=kt, 미발송율=pc * 100, 발송율=pt * 100,
                차이pp=(pt - pc) * 100, 상대변화=(pt / pc - 1) * 100 if pc else float("nan"),
                CI하=lo * 100, CI상=hi * 100, p=p)


def show(rows):
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}"))
    return t


# 2. SRM
print("\n== 2. SRM ==")
n3 = df["segment"].value_counts().sort_index()
c3, p3 = stats.chisquare(n3)
print(f"3그룹 1:1:1 → {n3.to_dict()}, chi2={c3:.3f}, p={p3:.4f}")
n2 = df["발송"].value_counts().sort_index()
c2, p2 = stats.chisquare(n2, [len(df) / 3, len(df) * 2 / 3])
print(f"미발송:발송 = 1:2 → {n2.to_dict()}, chi2={c2:.3f}, p={p2:.4f}")
print("공변량 균형 (segment × 변수, 카이제곱):")
for col in ["recency", "history_segment", "mens", "womens", "zip_code", "newbie", "channel"]:
    cc, pp, _, _ = stats.chi2_contingency(pd.crosstab(df[col], df["segment"]))
    print(f"  {col:16s} p={pp:.3f}")
print("  history 평균(그룹별):", df.groupby("segment")["history"].mean().round(2).to_dict(),
      "| Kruskal p=%.3f" % stats.kruskal(*[g["history"] for _, g in df.groupby("segment")]).pvalue)

# 검정력 (실제 n, 1:2 배정, MDE +0.3%p)
pc0 = df.loc[df["발송"] == 0, "conversion"].mean()
nc0, nt0 = n2[0], n2[1]
se = sqrt(pc0 * (1 - pc0) / nc0 + (pc0 + MDE / 100) * (1 - pc0 - MDE / 100) / nt0)
power = norm.cdf((MDE / 100) / se - norm.ppf(0.975))
print(f"실제 표본에서 +{MDE}%p 검출 검정력 ≈ {power:.1%}")

# 3. 주 지표
print("\n== 3. 주 지표: conversion (발송 vs 미발송) ==")
main = show([compare(df, "전체: 발송 vs 미발송")])
r = main.iloc[0]
decision = "채택" if r["CI하"] > 0 else "기각/보류"
print(f"판단 기준(CI 하한>0): {decision} | 점추정이 MDE {MDE}%p 이상인가: {r['차이pp'] >= MDE} | CI 하한이 MDE 이상인가: {r['CI하'] >= MDE}")

print("\n보조: 메일 종류별 (각각 vs 미발송, Bonferroni 97.5% CI)")
ctrl = lambda d: d["segment"] == "No E-Mail"
arms = show([compare(df, f"{s} vs 미발송", lambda d, s=s: d["segment"] == s, ctrl, alpha=0.025)
             for s in ["Mens E-Mail", "Womens E-Mail"]])
arms["p_bonf"] = (arms["p"] * 2).clip(upper=1)
print(arms[["구분", "p", "p_bonf"]].to_string(index=False))

print("\n보조: visit (방문율)")
show([compare(df, "visit: 발송 vs 미발송", y="visit")])
print("\n보조: spend (고객당 평균 구매액, 0 포함)")
st, sc = df.loc[df["발송"] == 1, "spend"], df.loc[df["발송"] == 0, "spend"]
d_sp = st.mean() - sc.mean()
se_sp = sqrt(st.var() / len(st) + sc.var() / len(sc))
print(f"미발송 ${sc.mean():.3f} → 발송 ${st.mean():.3f}, 차이 ${d_sp:+.3f} (95% CI {d_sp - 1.96 * se_sp:+.3f}~{d_sp + 1.96 * se_sp:+.3f}), "
      f"Welch p={stats.ttest_ind(st, sc, equal_var=False).pvalue:.4f}")

# 4. 가드레일 / 5. 기간
print("\n== 4. 가드레일 == 구독취소·스팸신고 컬럼 없음 → 평가 불가")
print("== 5. 기간 효과 == 날짜 컬럼 없음 → 평가 불가")

# 6. 세그먼트
print("\n== 6. 세그먼트 (가설로만) ==")
SEGS = ["newbie", "channel", "zip_code", "history_segment"]
seg_rows = []
for col in SEGS:
    for v, d in df.groupby(col):
        seg_rows.append(compare(d, f"{col}={v}"))
seg = show(seg_rows)
print("\n발송 × 세그먼트 상호작용 (로지스틱 LR 검정):")
inter = {}
for col in SEGS:
    full = smf.logit(f"conversion ~ 발송 * C({col})", data=df).fit(disp=0)
    red = smf.logit(f"conversion ~ 발송 + C({col})", data=df).fit(disp=0)
    lr = 2 * (full.llf - red.llf)
    dfree = df[col].nunique() - 1
    inter[col] = chi2.sf(lr, dfree)
    print(f"  {col:16s} LR={lr:.2f}, df={dfree}, p={inter[col]:.4f}")

# 7. 민감도: 완전 중복 제거
print("\n== 민감도: 완전 중복 행 제거 후 ==")
dd = df.drop_duplicates()
sens = show([compare(dd, f"중복제거(n={len(dd):,})")])

# ---------- 차트 ----------
FONT = dict(family="Malgun Gothic, sans-serif", size=14)
GRAY, BLUE, RED = "#9E9E9E", "#4C78A8", "#E45756"

# 차트 1: 그룹별 전환율 + 95% CI
g = df.groupby("segment")["conversion"].agg(["sum", "size"]).reindex(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])
g["rate"] = g["sum"] / g["size"]
g["half"] = 1.96 * (g["rate"] * (1 - g["rate"]) / g["size"]) ** 0.5
fig = go.Figure(go.Bar(
    x=["미발송", "남성 상품 메일", "여성 상품 메일"], y=g["rate"] * 100, marker_color=[GRAY, BLUE, BLUE],
    error_y=dict(type="data", array=g["half"] * 100), text=[f"{v:.2f}%" for v in g["rate"] * 100],
    textposition="inside", insidetextanchor="start", textfont=dict(color="white", size=16), customdata=g[["size", "sum"]],
    hovertemplate="%{x}<br>전환율 %{y:.2f}%<br>n=%{customdata[0]:,} 구매=%{customdata[1]}<extra></extra>"))
fig.update_layout(
    title=dict(text=f"메일을 보낸 고객의 2주 구매 전환율이 {r['미발송율']:.2f}% → {r['발송율']:.2f}%로 높아졌다 "
                    f"(+{r['차이pp']:.2f}%p, 95% CI {r['CI하']:+.2f}~{r['CI상']:+.2f}%p)"
                    f"<br><sup>무작위 배정 실험 · 그룹별 전환율과 95% 신뢰구간 · n={len(df):,}</sup>", x=0.01),
    template="plotly_white", font=FONT, width=1100, height=560, yaxis_title="구매 전환율(%)", showlegend=False)
fig.write_html(CHARTS / "08_Kevin_메일별전환율.html", include_plotlyjs="cdn")
fig.write_image(CHARTS / "08_Kevin_메일별전환율.png", scale=2)

# 차트 2: 효과 크기 forest plot
fp = pd.concat([main, arms.drop(columns="p_bonf"), seg]).iloc[::-1]
fp["구분"] = fp["구분"].str.replace("$", "", regex=False)  # Plotly가 $...$를 수식으로 렌더링하는 것 방지
fig = go.Figure(go.Scatter(
    x=fp["차이pp"], y=fp["구분"], mode="markers",
    marker=dict(size=10, color=[RED if s.startswith("전체") else BLUE for s in fp["구분"]]),
    error_x=dict(type="data", symmetric=False, array=fp["CI상"] - fp["차이pp"], arrayminus=fp["차이pp"] - fp["CI하"]),
    customdata=fp[["n미발송", "n발송", "p"]],
    hovertemplate="%{y}<br>발송−미발송 %{x:+.2f}%p<br>n미발송=%{customdata[0]:,} n발송=%{customdata[1]:,} p=%{customdata[2]:.4f}<extra></extra>"))
fig.add_vline(x=0, line_dash="dash", line_color="#555")
fig.add_vline(x=MDE, line_dash="dot", line_color="#F58518", annotation_text=f"MDE +{MDE}%p", annotation_position="bottom right")
fig.update_layout(
    title=dict(text="메일 효과의 점추정은 모든 고객군에서 플러스이고, 신규 고객(newbie=1)에서 더 커 보인다 — 세그먼트 차이는 가설"
                    "<br><sup>구매 전환율 차이(발송−미발송, %p)와 95% 신뢰구간 · 메일 종류별은 97.5% CI · 세그먼트는 여러 번 비교했으므로 가설로만</sup>", x=0.01),
    template="plotly_white", font=FONT, width=1150, height=820, xaxis_title="발송 − 미발송 (%p)", margin=dict(l=260))
fig.write_html(CHARTS / "09_Kevin_효과_세그먼트.html", include_plotlyjs="cdn")
fig.write_image(CHARTS / "09_Kevin_효과_세그먼트.png", scale=2)
print("\ncharts saved")
