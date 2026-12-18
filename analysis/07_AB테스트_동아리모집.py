# /ab-test-analysis: 동아리 모집 버튼 문구 A/B 테스트
# 그룹=그룹, 주 지표=지원완료, 가드레일=체류시간_초 (분석 전 고정)
# 초반 구간 = 첫 3일(11/2~11/4), 세그먼트 = 기기, 유입경로 (분석 전 고정)
import pandas as pd
import scipy.stats as stats
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
import plotly.graph_objects as go

df = pd.read_csv("data/03_동아리모집_AB테스트.csv", encoding="utf-8-sig")
df["방문일"] = pd.to_datetime(df["방문일"])
print("== 1. 데이터 ==", df.shape, "| 결측", int(df.isna().sum().sum()), "| 중복", int(df.duplicated().sum()),
      "| 방문자ID 중복", int(df["방문자ID"].duplicated().sum()))
print("기간:", df["방문일"].min().date(), "~", df["방문일"].max().date())
# 같은 방문자가 두 그룹에 다 들어갔는지
print("두 그룹에 모두 나온 방문자:", int((df.groupby("방문자ID")["그룹"].nunique() > 1).sum()))

def compare(d, label):
    a, b = d[d["그룹"] == "A"]["지원완료"], d[d["그룹"] == "B"]["지원완료"]
    na, nb, ka, kb = len(a), len(b), int(a.sum()), int(b.sum())
    pa, pb = ka / na, kb / nb
    z, p = proportions_ztest([kb, ka], [nb, na])
    lo, hi = confint_proportions_2indep(kb, nb, ka, na, method="wald")
    return dict(구분=label, nA=na, nB=nb, 전환A=ka, 전환B=kb, A율=pa * 100, B율=pb * 100,
                차이pp=(pb - pa) * 100, 상대변화=(pb / pa - 1) * 100, CI하=lo * 100, CI상=hi * 100, p=p)

def show(rows):
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}"))
    return t

# 2. SRM
n = df["그룹"].value_counts().sort_index()
chi, p_srm = stats.chisquare(n, [len(df) / 2] * 2)
print(f"\n== 2. SRM == A {n['A']} / B {n['B']} (B 비율 {n['B']/len(df):.2%}), chi2={chi:.3f}, p={p_srm:.4f}")
for col in ["기기", "유입경로"]:
    ct = pd.crosstab(df[col], df["그룹"])
    c2, pp, _, _ = stats.chi2_contingency(ct)
    print(f"  {col}별 그룹 구성 균형: chi2={c2:.2f}, p={pp:.3f}"); print(ct.to_string())

# 3. 주 지표
print("\n== 3. 주 지표: 지원완료율 ==")
main = show([compare(df, "전체")])

# 4. 가드레일
print("\n== 4. 가드레일: 체류시간_초 ==")
g = df.groupby("그룹")["체류시간_초"].agg(["count", "mean", "median", "std"])
print(g.round(2).to_string())
ta, tb = df[df["그룹"] == "A"]["체류시간_초"], df[df["그룹"] == "B"]["체류시간_초"]
t, p_t = stats.ttest_ind(tb, ta, equal_var=False)
diff = tb.mean() - ta.mean()
se = (ta.var() / len(ta) + tb.var() / len(tb)) ** 0.5
u, p_u = stats.mannwhitneyu(tb, ta)
print(f"평균 차이(B-A) {diff:+.2f}초 (95% CI {diff-1.96*se:+.2f}~{diff+1.96*se:+.2f}), Welch p={p_t:.4f} | 중앙값 비교 Mann-Whitney p={p_u:.4f}")

# 5. 기간 효과
print("\n== 5. 기간 효과 ==")
daily = df.groupby(["방문일", "그룹"])["지원완료"].agg(["mean", "count"]).reset_index()
dp = daily.pivot(index="방문일", columns="그룹", values="mean") * 100
dp["차이pp"] = dp["B"] - dp["A"]
print(dp.round(2).to_string())
early = df["방문일"] <= "2026-11-04"
per = show([compare(df[early], "초반 3일(11/2~4)"), compare(df[~early], "이후 11일(11/5~15)")])

# 6. 세그먼트
print("\n== 6. 세그먼트 (가설로만) ==")
seg_rows = []
for col in ["기기", "유입경로"]:
    for v, d in df.groupby(col):
        seg_rows.append(compare(d, f"{col}={v}"))
seg = show(seg_rows)
# 상호작용 검정: 기기별 효과 차이가 우연인지 (로지스틱 회귀)
import statsmodels.formula.api as smf
m = smf.logit("지원완료 ~ C(그룹) * C(기기)", data=df).fit(disp=0)
print("\n그룹×기기 상호작용 p =", round(m.pvalues.filter(like=":").iloc[0], 4))
m2 = smf.logit("지원완료 ~ C(그룹) * C(유입경로)", data=df).fit(disp=0)
from scipy.stats import chi2
m2r = smf.logit("지원완료 ~ C(그룹) + C(유입경로)", data=df).fit(disp=0)
lr = 2 * (m2.llf - m2r.llf); print("그룹×유입경로 상호작용 LR p =", round(chi2.sf(lr, 3), 4))
# 초반 3일 x 기기
print("\n초반/이후 x 기기:")
show([compare(df[early & (df["기기"] == k)], f"초반·{k}") for k in ["모바일", "PC"]] +
     [compare(df[~early & (df["기기"] == k)], f"이후·{k}") for k in ["모바일", "PC"]])

# ---------- 차트 ----------
FONT = dict(family="Malgun Gothic, sans-serif", size=14)
r = main.iloc[0]
fig = go.Figure()
for grp, col in [("A", "#9E9E9E"), ("B", "#4C78A8")]:
    s = daily[daily["그룹"] == grp]
    fig.add_scatter(x=s["방문일"], y=s["mean"] * 100, mode="lines+markers", name=f"{grp}안",
                    line=dict(color=col, width=3), customdata=s["count"],
                    hovertemplate="%{x|%m/%d}<br>지원완료율 %{y:.1f}%<br>n=%{customdata}<extra></extra>")
fig.add_vrect(x0="2026-11-01T12:00", x1="2026-11-04T12:00", fillcolor="#F58518", opacity=0.08, line_width=0,
              annotation_text="초반 3일", annotation_position="top left")
p1, p2 = per.iloc[0], per.iloc[1]
fig.update_layout(
    title=dict(text=f"B안의 효과는 초반 3일에 가장 컸고(+{p1['차이pp']:.1f}%p), 이후 11일에는 +{p2['차이pp']:.1f}%p로 줄어 유의하지 않았다(p={p2['p']:.3f})"
               f"<br><sup>일별 지원완료율 · 그룹당 하루 약 300명 · 전체 효과 {r['차이pp']:+.2f}%p (95% CI {r['CI하']:+.2f}~{r['CI상']:+.2f}%p, p={r['p']:.3f}, n={int(r['nA']+r['nB']):,})</sup>", x=0.01),
    template="plotly_white", font=FONT, width=1150, height=560, yaxis_title="지원완료율(%)",
    xaxis=dict(dtick=86400000, tickformat="%m/%d"), legend=dict(orientation="h", y=-0.15))
fig.write_html("output/charts/06_AB_일별전환율.html", include_plotlyjs="cdn")
fig.write_image("output/charts/06_AB_일별전환율.png", scale=2)

# 세그먼트 차트 (점 + CI)
seg_plot = pd.concat([main.assign(구분="전체"), seg, per]).iloc[::-1]
fig = go.Figure(go.Scatter(
    x=seg_plot["차이pp"], y=seg_plot["구분"], mode="markers",
    marker=dict(size=11, color=["#E45756" if g == "전체" else "#4C78A8" for g in seg_plot["구분"]]),
    error_x=dict(type="data", symmetric=False, array=seg_plot["CI상"] - seg_plot["차이pp"],
                 arrayminus=seg_plot["차이pp"] - seg_plot["CI하"]),
    customdata=seg_plot[["nA", "nB", "p"]],
    hovertemplate="%{y}<br>B-A %{x:+.2f}%p<br>nA=%{customdata[0]} nB=%{customdata[1]} p=%{customdata[2]:.3f}<extra></extra>"))
fig.add_vline(x=0, line_dash="dash", line_color="#555")
fig.add_vline(x=1.5, line_dash="dot", line_color="#F58518", annotation_text="최소 감지 효과 +1.5%p", annotation_position="bottom right")
fig.update_layout(title=dict(text="B안 효과는 모바일에서 뚜렷하고 PC에서는 보이지 않는다 — 세그먼트 결과는 가설로만"
                             "<br><sup>지원완료율 차이(B−A, %p)와 95% 신뢰구간</sup>", x=0.01),
                  template="plotly_white", font=FONT, width=1100, height=560, xaxis_title="B − A (%p)", margin=dict(l=200))
fig.write_html("output/charts/07_AB_세그먼트.html", include_plotlyjs="cdn")
fig.write_image("output/charts/07_AB_세그먼트.png", scale=2)
print("charts saved")
