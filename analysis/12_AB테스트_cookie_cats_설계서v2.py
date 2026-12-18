# /ab-test-analysis: cookie_cats.csv — 사용자가 제공한 설계서(v2) 기준
# ---- 설계서 v2에 적힌 기준 (그대로 적용) ----
# 처치         : 진행 제한 지점 30단계(gate_30, 대조) → 40단계(gate_40, 실험)
# 가설         : 40단계로 늦추면 7일 재방문율이 "증가" (방향 있는 가설 → 단측 검정)
# 주 지표      : retention_7, 분모 = 배정된 이용자 수 → 원본 전체 90,189명 (제외 없음, ITT)
# 보조 지표    : retention_1, sum_gamerounds(14일 플레이 횟수)
# 판단 기준    : 차이 + 95% CI, α = 0.05 (단측/양측 명시 없음 → 둘 다 보고)
# 설계서에 없는 것: SRM 기준, 가드레일, 결정 규칙, MDE → 스킬 기본값(SRM p<0.01) 사용
# 민감도       : 극단값 1행(userid 6390605) 제외 후 재계산
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "output" / "charts"
CTRL, TREAT = "gate_30", "gate_40"

df = pd.read_csv(ROOT / "data" / "cookie_cats.csv", encoding="utf-8-sig")
print("== 1. 데이터 ==", df.shape, "| 그룹 version | 결과 retention_7, retention_1, sum_gamerounds | 날짜·세그먼트 컬럼 없음")

print("\n== 2. SRM ==")
n = df["version"].value_counts().reindex([CTRL, TREAT])
chi, srm_p = stats.chisquare(n)
print(f"{n.to_dict()} chi2={chi:.3f} p={srm_p:.4f} → {'경고(p<0.01)' if srm_p < 0.01 else '통과'}")


def compare(d, y, label):
    t, c = d[d["version"] == TREAT], d[d["version"] == CTRL]
    nt, nc, kt, kc = len(t), len(c), int(t[y].sum()), int(c[y].sum())
    pt, pc = kt / nt, kc / nc
    _, p2 = proportions_ztest([kt, kc], [nt, nc], alternative="two-sided")
    _, p1 = proportions_ztest([kt, kc], [nt, nc], alternative="larger")  # H1: gate_40 > gate_30
    lo, hi = confint_proportions_2indep(kt, nt, kc, nc, method="wald")
    return dict(구분=label, 지표=y, n30=nc, n40=nt, k30=kc, k40=kt, 율30=pc * 100, 율40=pt * 100,
                차이pp=(pt - pc) * 100, 상대변화=(pt / pc - 1) * 100, CI하=lo * 100, CI상=hi * 100,
                p양측=p2, p단측_증가=p1)


def show(rows):
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"))
    return t


print("\n== 3. 주 지표: retention_7 ==")
main = show([compare(df, "retention_7", "주 분석(전체 배정)"),
             compare(df[df["userid"] != 6390605], "retention_7", "민감도(극단값 제외)")])

print("\n== 4. 보조 지표 ==")
sub = show([compare(df, "retention_1", "주 분석(전체 배정)")])
a = df.loc[df["version"] == CTRL, "sum_gamerounds"]
b = df.loc[df["version"] == TREAT, "sum_gamerounds"]
for lab, aa, bb in [("전체", a, b), ("극단값 제외", a[a < 49854], b)]:
    u2 = stats.mannwhitneyu(bb, aa, alternative="two-sided").pvalue
    u1 = stats.mannwhitneyu(bb, aa, alternative="greater").pvalue
    print(f"sum_gamerounds [{lab}] gate_30 평균 {aa.mean():.2f} 중앙값 {aa.median():.0f} | gate_40 평균 {bb.mean():.2f} "
          f"중앙값 {bb.median():.0f} | Mann-Whitney 양측 p={u2:.4f}, 단측(증가) p={u1:.4f}")

print("\n== 5. 기간 효과 == 날짜 컬럼 없음 → 평가 불가")
print("== 6. 세그먼트 == 기기·유입 컬럼 없음 → 평가 불가")

# 차트: 효과 크기
fp = pd.concat([main, sub], ignore_index=True)
fp["라벨"] = fp["지표"] + " · " + fp["구분"]
fp = fp.iloc[::-1]
r = main.iloc[0]
fig = go.Figure(go.Scatter(
    x=fp["차이pp"], y=fp["라벨"], mode="markers",
    marker=dict(size=11, color=["#E45756" if "retention_7 · 주" in l else "#4C78A8" for l in fp["라벨"]]),
    error_x=dict(type="data", symmetric=False, array=fp["CI상"] - fp["차이pp"], arrayminus=fp["차이pp"] - fp["CI하"]),
    customdata=fp[["n30", "n40", "p양측"]],
    hovertemplate="%{y}<br>%{x:+.2f}%p<br>n30=%{customdata[0]:,} n40=%{customdata[1]:,} 양측 p=%{customdata[2]:.4f}<extra></extra>"))
fig.add_vline(x=0, line_dash="dash", line_color="#555")
fig.add_vrect(x0=0, x1=0.6, fillcolor="#54A24B", opacity=0.08, line_width=0,
              annotation_text="가설이 기대한 방향(증가)", annotation_position="top right")
fig.update_layout(
    title=dict(text=f"가설은 40단계에서 7일 재방문율이 늘어난다고 봤지만, 실제로는 {r['율30']:.2f}% → {r['율40']:.2f}%로 줄었다<br>"
                    f"({r['차이pp']:+.2f}%p, 95% CI {r['CI하']:+.2f}~{r['CI상']:+.2f}%p)"
                    f"<br><sup>무작위 배정 실험 · gate_40 − gate_30 차이와 95% 신뢰구간 · n={len(df):,} (배정된 전체 이용자)</sup>", x=0.01),
    template="plotly_white", font=dict(family="Malgun Gothic, sans-serif", size=14),
    width=1150, height=500, xaxis_title="gate_40 − gate_30 (%p)", margin=dict(l=320))
fig.write_html(CHARTS / "12_cookie_v2_효과.html", include_plotlyjs="cdn")
fig.write_image(CHARTS / "12_cookie_v2_효과.png", scale=2)
print("\nchart saved")
