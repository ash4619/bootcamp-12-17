# /causal-check: "하루커피잔수가 기말점수를 올린다" 주장 점검
# 데이터: output/clean_커피와성적.csv (n=392). 분석 기준은 실행 전에 고정함(아래 모델 3개, 공부시간 4분위).
import math
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf
import plotly.graph_objects as go

df = pd.read_csv("output/clean_커피와성적.csv", encoding="utf-8-sig")
X, Y = "하루커피잔수", "기말점수"
n = len(df)

def r_ci(x, y):
    r, p = st.pearsonr(x, y)
    z, se = math.atanh(r), 1 / math.sqrt(len(x) - 3)
    return r, math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se), p

print("== 1. 관계 확인 ==")
r, lo, hi, p = r_ci(df[X], df[Y])
print(f"r={r:.3f} (95% CI {lo:.2f}~{hi:.2f}), p={p:.2g}, n={n}")

print("\n== 2. 교란변수 후보: X·Y 각각과의 상관 ==")
for c in ["주당공부시간", "평균수면시간", "학년"]:
    a = r_ci(df[c], df[X]); b = r_ci(df[c], df[Y])
    print(f"{c}: 커피와 r={a[0]:.3f} (p={a[3]:.2g}) | 점수와 r={b[0]:.3f} (p={b[3]:.2g})")
print("전공별 평균:"); print(df.groupby("전공")[[X, Y]].mean().round(2))
print("학년별 평균:"); print(df.groupby("학년")[[X, Y]].mean().round(2))

print("\n== 3a. 층화: 공부시간 4분위 안에서 커피-점수 ==")
df["공부시간구간"] = pd.qcut(df["주당공부시간"], 4, labels=["Q1(적음)", "Q2", "Q3", "Q4(많음)"])
edges = pd.qcut(df["주당공부시간"], 4, retbins=True)[1]
print("구간 경계:", [round(e, 1) for e in edges])
strata = []
for q, s in df.groupby("공부시간구간", observed=True):
    rr, l, h, pp = r_ci(s[X], s[Y])
    strata.append((q, len(s), rr, l, h, pp))
    print(f"{q}: n={len(s)} r={rr:.3f} (95% CI {l:.2f}~{h:.2f}) p={pp:.2g} 평균커피={s[X].mean():.2f}")
tab = df.pivot_table(index="공부시간구간", columns=X, values=Y, aggfunc=["mean", "count"], observed=True)
print(tab.round(1))

print("\n== 3b. 회귀 ==")
models = {
    "M1: 점수 ~ 커피": f"{Y} ~ {X}",
    "M2: + 공부시간": f"{Y} ~ {X} + 주당공부시간",
    "M3: + 공부시간 + 수면 + 학년 + 전공": f"{Y} ~ {X} + 주당공부시간 + 평균수면시간 + C(학년) + C(전공)",
}
res = {}
for name, f in models.items():
    m = smf.ols(f, data=df).fit()
    ci = m.conf_int().loc[X]
    res[name] = (m.params[X], ci[0], ci[1], m.pvalues[X], m.rsquared)
    print(f"{name}: 커피계수={m.params[X]:.3f} (95% CI {ci[0]:.2f}~{ci[1]:.2f}) p={m.pvalues[X]:.3g} R2={m.rsquared:.3f}")
    if name.startswith("M2"):
        print(f"   공부시간 계수={m.params['주당공부시간']:.3f} (95% CI {m.conf_int().loc['주당공부시간'][0]:.2f}~{m.conf_int().loc['주당공부시간'][1]:.2f}) p={m.pvalues['주당공부시간']:.3g}")
    if name.startswith("M3"):
        print(m.summary().tables[1])

# 차트: 공부시간 구간별로 커피잔수-평균점수 선
fig = go.Figure()
colors = ["#9ecae1", "#6baed6", "#3182bd", "#08519c"]
for (q, s), col in zip(df.groupby("공부시간구간", observed=True), colors):
    g = s.groupby(X)[Y].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 5]
    fig.add_trace(go.Scatter(x=g[X], y=g["mean"], mode="lines+markers", name=f"공부시간 {q}",
                             line=dict(color=col, width=3),
                             customdata=g["count"], hovertemplate="커피 %{x}잔<br>평균 %{y:.1f}점<br>n=%{customdata}<extra></extra>"))
m1, m2 = res["M1: 점수 ~ 커피"], res["M2: + 공부시간"]
fig.update_layout(
    title=dict(text="커피를 많이 마실수록 점수가 높아 보이지만, 공부시간을 맞추면 차이가 거의 사라진다"
               f"<br><sup>n={n} · 공부시간 4분위별 평균(칸당 n≥5만 표시) · 커피 1잔당 점수 차이: 통제 전 {m1[0]:+.1f}점 → 공부시간 통제 후 {m2[0]:+.1f}점 (95% CI {m2[1]:+.1f}~{m2[2]:+.1f}) · 관찰 데이터</sup>",
               x=0.01),
    xaxis=dict(title="하루커피잔수", dtick=1), yaxis_title="평균 기말점수 (점)",
    template="plotly_white", font=dict(family="Malgun Gothic, sans-serif", size=14), width=1100, height=600,
)
fig.write_html("output/charts/02_공부시간통제_커피점수.html", include_plotlyjs="cdn")
fig.write_image("output/charts/02_공부시간통제_커피점수.png", scale=2)
print("saved chart")
