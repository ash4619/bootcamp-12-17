# 하루커피잔수별 평균 기말점수 막대그래프 (95% 신뢰구간 오차막대, 막대별 n 표시)
import math
import pandas as pd
import plotly.graph_objects as go

df = pd.read_csv("output/clean_커피와성적.csv", encoding="utf-8-sig")

g = (df.groupby("하루커피잔수")["기말점수"]
       .agg(평균="mean", 표준편차="std", n="count")
       .reset_index())
g["표준오차"] = g["표준편차"] / g["n"].pow(0.5)
g["CI95"] = 1.96 * g["표준오차"]  # 정규근사 95% 신뢰구간 반폭
print(g.round(2).to_string(index=False))

r = df["하루커피잔수"].corr(df["기말점수"])
n = len(df)
z, se = math.atanh(r), 1 / math.sqrt(n - 3)
lo, hi = math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)
print(f"r = {r:.3f} (n={n}, 95% CI {lo:.2f}~{hi:.2f})")

fig = go.Figure(go.Bar(
    x=g["하루커피잔수"].astype(str) + "잔",
    y=g["평균"],
    error_y=dict(type="data", array=g["CI95"], color="#555"),
    text=[f"{m:.1f}점<br>n={k}" for m, k in zip(g["평균"], g["n"])],
    textposition="inside",
    insidetextanchor="middle",
    marker_color="#4C78A8",
    hovertemplate="하루 %{x}<br>평균 %{y:.1f}점<extra></extra>",
))
fig.update_layout(
    title=dict(
        text="커피를 많이 마시는 학생일수록 기말점수 평균이 높다 — 다만 이것은 관계일 뿐, 원인은 아직 모른다"
             f"<br><sup>n={n}명 · 오차막대 = 95% 신뢰구간 · 상관 r={r:.2f} (95% CI {lo:.2f}~{hi:.2f}) · 관찰 데이터</sup>",
        x=0.01),
    xaxis_title="하루커피잔수",
    yaxis_title="평균 기말점수 (점)",
    yaxis=dict(range=[0, 100]),
    template="plotly_white",
    font=dict(family="Malgun Gothic, sans-serif", size=14),
    width=1000, height=600,
)
fig.write_html("output/charts/01_커피잔수별_평균점수.html", include_plotlyjs="cdn")
fig.write_image("output/charts/01_커피잔수별_평균점수.png", scale=2)
print("saved")
