# /ab-test-analysis: cookie_cats.csv 게이트 위치 A/B 테스트
# ---- 분석 전 고정한 기준 (ab_test_design.md) ----
# 바꾸려는 것  : 첫 게이트 위치 → 대조 = gate_30, 실험 = gate_40 (사용자 단위 무작위 배정)
# 주 지표      : retention_7 (분모 = 배정된 전체 사용자, ITT)
# 판단 기준    : (gate_40 − gate_30) 95% CI 전체 > 0 → gate_40 / 전체 < 0 또는 0 포함 → gate_30 유지
# 보조(결정에 안 씀): retention_1, sum_gamerounds(Mann-Whitney + 부트스트랩 10,000회)
# 가드레일     : retention_1, 0회 플레이 비율이 유의하게 나빠지면 보류
# SRM          : 50:50 카이제곱. 설계서 기준 p<0.001, 스킬 기준 p<0.01 → 둘 다 보고
# 기간 효과    : 날짜 컬럼 없음 → 생략
# 세그먼트     : 기기·유입 컬럼 없음. 라운드 30회 이상 사용자만 따로 보는 것은 탐색용(처치 후 변수라 편향 가능)
# 전처리       : userid 6390605 (sum_gamerounds=49,854) 1행 제외가 주 분석, 포함 결과도 함께 보고
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "output" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
OUTLIER_ID = 6390605
CTRL, TREAT = "gate_30", "gate_40"
rng = np.random.default_rng(42)

raw = pd.read_csv(ROOT / "data" / "cookie_cats.csv", encoding="utf-8-sig")
print("== 1. 데이터 ==", raw.shape, "| 결측", int(raw.isna().sum().sum()), "| 완전중복", int(raw.duplicated().sum()),
      "| userid 중복", int(raw["userid"].duplicated().sum()))
print("컬럼:", list(raw.columns), "| 날짜·세그먼트 컬럼 없음")

# 정리 데이터 저장 (원본은 그대로)
df = raw[raw["userid"] != OUTLIER_ID].copy()
assert len(raw) - len(df) == 1
df.to_csv(ROOT / "output" / "clean_cookie_cats.csv", index=False, encoding="utf-8-sig")
print(f"주 분석 데이터: {len(df):,}행 (극단값 1행 제외) → output/clean_cookie_cats.csv")

# 2. SRM (배정 단계 점검이므로 원본 전체로)
print("\n== 2. SRM ==")
n = raw["version"].value_counts().reindex([CTRL, TREAT])
srm_chi, srm_p = stats.chisquare(n)
print(f"{n.to_dict()}, 50:50 기대 → chi2={srm_chi:.3f}, p={srm_p:.4f}")
print(f"  설계서 기준(p<0.001) 경고: {srm_p < 0.001} | 스킬 기준(p<0.01) 경고: {srm_p < 0.01}")


def compare(d, label, y):
    t, c = d[d["version"] == TREAT], d[d["version"] == CTRL]
    nt, nc, kt, kc = len(t), len(c), int(t[y].sum()), int(c[y].sum())
    pt, pc = kt / nt, kc / nc
    _, p = proportions_ztest([kt, kc], [nt, nc])
    lo, hi = confint_proportions_2indep(kt, nt, kc, nc, method="wald")
    return dict(구분=label, 지표=y, n30=nc, n40=nt, k30=kc, k40=kt, 율30=pc * 100, 율40=pt * 100,
                차이pp=(pt - pc) * 100, 상대변화=(pt / pc - 1) * 100, CI하=lo * 100, CI상=hi * 100, p=p)


def show(rows):
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"))
    return t


# 3. 주 지표
print("\n== 3. 주 지표: retention_7 ==")
main = show([compare(df, "주 분석(극단값 제외)", "retention_7"), compare(raw, "민감도(원본 전체)", "retention_7")])
r = main.iloc[0]
if r["CI하"] > 0:
    decision = "gate_40으로 변경"
elif r["CI상"] < 0:
    decision = "gate_30 유지 (gate_40이 유의하게 낮음)"
else:
    decision = "gate_30 유지 (변경 근거 없음)"
print("판단 기준 적용 →", decision)

# 4. 보조·가드레일
print("\n== 4. 보조·가드레일 ==")
df["zero_play"] = (df["sum_gamerounds"] == 0).astype(int)
raw["zero_play"] = (raw["sum_gamerounds"] == 0).astype(int)
sub = show([compare(df, "주 분석", "retention_1"), compare(raw, "원본 전체", "retention_1"),
            compare(df, "주 분석", "zero_play")])

print("\nsum_gamerounds (보조)")
for label, d in [("주 분석", df), ("원본 전체", raw)]:
    a, b = d.loc[d["version"] == CTRL, "sum_gamerounds"].to_numpy(), d.loc[d["version"] == TREAT, "sum_gamerounds"].to_numpy()
    u = stats.mannwhitneyu(b, a, alternative="two-sided")
    print(f"  [{label}] gate_30 n={len(a):,} 평균 {a.mean():.2f} 중앙값 {np.median(a):.0f} | "
          f"gate_40 n={len(b):,} 평균 {b.mean():.2f} 중앙값 {np.median(b):.0f} | Mann-Whitney p={u.pvalue:.4f}")
    if label == "주 분석":
        B = 10_000
        mean_d, med_d = np.empty(B), np.empty(B)
        for i in range(B):
            sa, sb = rng.choice(a, len(a)), rng.choice(b, len(b))
            mean_d[i], med_d[i] = sb.mean() - sa.mean(), np.median(sb) - np.median(sa)
        print(f"    부트스트랩 {B:,}회: 평균 차이 {b.mean() - a.mean():+.2f} (95% CI {np.percentile(mean_d, 2.5):+.2f}~{np.percentile(mean_d, 97.5):+.2f}), "
              f"중앙값 차이 {np.median(b) - np.median(a):+.0f} (95% CI {np.percentile(med_d, 2.5):+.0f}~{np.percentile(med_d, 97.5):+.0f})")

print("\n== 5. 기간 효과 == 날짜 컬럼 없음 → 평가 불가")

# 6. 탐색: 라운드 30회 이상 (처치 후 변수 → 편향 가능, 가설로만)
print("\n== 6. 탐색 (가설로만) ==")
seg = show([compare(df[df["sum_gamerounds"] >= 30], "라운드≥30", "retention_7"),
            compare(df[df["sum_gamerounds"] < 30], "라운드<30", "retention_7")])
print("라운드 30회 이상 비율:", df.groupby("version")["sum_gamerounds"].apply(lambda s: round((s >= 30).mean() * 100, 2)).to_dict())

# ---------- 차트 ----------
FONT = dict(family="Malgun Gothic, sans-serif", size=14)
GRAY, BLUE, RED = "#9E9E9E", "#4C78A8", "#E45756"

# 차트 1: 그룹별 리텐션 + 95% CI
rows = []
for y, name in [("retention_1", "1일 리텐션"), ("retention_7", "7일 리텐션")]:
    for v in [CTRL, TREAT]:
        s = df.loc[df["version"] == v, y]
        p = s.mean()
        rows.append(dict(지표=name, 그룹=v, rate=p * 100, half=1.96 * np.sqrt(p * (1 - p) / len(s)) * 100, n=len(s)))
cr = pd.DataFrame(rows)
fig = go.Figure()
for v, col in [(CTRL, GRAY), (TREAT, BLUE)]:
    d = cr[cr["그룹"] == v]
    fig.add_bar(name=v, x=d["지표"], y=d["rate"], marker_color=col, error_y=dict(type="data", array=d["half"]),
                text=[f"{x:.2f}%" for x in d["rate"]], textposition="inside", insidetextanchor="start",
                textfont=dict(color="white", size=16), customdata=d[["n"]],
                hovertemplate=v + "<br>%{x} %{y:.2f}%<br>n=%{customdata[0]:,}<extra></extra>")
direction = "낮다" if r["차이pp"] < 0 else "높다"
fig.update_layout(
    title=dict(text=f"게이트를 레벨 40으로 옮기면 7일 리텐션이 {r['율30']:.2f}% → {r['율40']:.2f}%로 {direction} "
                    f"({r['차이pp']:+.2f}%p, 95% CI {r['CI하']:+.2f}~{r['CI상']:+.2f}%p, p={r['p']:.4f})"
                    f"<br><sup>무작위 배정 실험 · 그룹별 리텐션과 95% 신뢰구간 · n={len(df):,} (극단값 1행 제외)</sup>", x=0.01),
    template="plotly_white", font=FONT, width=1100, height=560, yaxis_title="리텐션(%)", barmode="group")
fig.write_html(CHARTS / "10_cookie_리텐션.html", include_plotlyjs="cdn")
fig.write_image(CHARTS / "10_cookie_리텐션.png", scale=2)

# 차트 2: 효과 크기 forest plot
fp = pd.concat([main, sub, seg], ignore_index=True)
fp["라벨"] = fp["지표"] + " · " + fp["구분"]
fp = fp.iloc[::-1]
fig = go.Figure(go.Scatter(
    x=fp["차이pp"], y=fp["라벨"], mode="markers",
    marker=dict(size=10, color=[RED if (l.startswith("retention_7") and "주 분석" in l) else BLUE for l in fp["라벨"]]),
    error_x=dict(type="data", symmetric=False, array=fp["CI상"] - fp["차이pp"], arrayminus=fp["차이pp"] - fp["CI하"]),
    customdata=fp[["n30", "n40", "p"]],
    hovertemplate="%{y}<br>gate_40−gate_30 %{x:+.2f}%p<br>n30=%{customdata[0]:,} n40=%{customdata[1]:,} p=%{customdata[2]:.4f}<extra></extra>"))
fig.add_vline(x=0, line_dash="dash", line_color="#555")
fig.update_layout(
    title=dict(text="gate_40의 7일 리텐션 감소는 극단값을 넣든 빼든 같고, 1일 리텐션 차이는 0과 구분되지 않는다"
                    "<br><sup>gate_40 − gate_30 차이(%p)와 95% 신뢰구간 · 빨간 점 = 결정에 쓰는 주 지표 · 라운드 구간별은 처치 후 변수라 탐색용</sup>", x=0.01),
    template="plotly_white", font=FONT, width=1150, height=620, xaxis_title="gate_40 − gate_30 (%p)", margin=dict(l=300))
fig.write_html(CHARTS / "11_cookie_효과.html", include_plotlyjs="cdn")
fig.write_image(CHARTS / "11_cookie_효과.png", scale=2)
print("\ncharts saved")
