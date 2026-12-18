# /ab-test-analysis: cookie_cats.csv — 팀 설계서(v3) 기준
# ---- 설계서 v3에 미리 정한 기준 (그대로 적용) ----
# 처치         : 첫 진행 제한 지점 30단계(A, gate_30) → 40단계(B, gate_40)
# 가설         : B가 7일 재방문율을 높인다
# 주 지표      : retention_7, 분모 = 배정된 이용자 전체 (제외 없음)
# 가드레일     : retention_1 — B가 A보다 1%p 이상 낮으면 채택 보류
#                (점추정 기준인지 CI 기준인지 명시 없음 → 둘 다 보고)
# MDE          : +1%p (19% → 20%), α=0.05 양측, 검정력 80%, 1:1 → 그룹당 약 24,641명
# 판단 기준    : (B − A) 양측 95% CI 전체 > 0 AND 가드레일 충족 → 채택 검토. 효과 크기 함께 확인
# SRM          : 설계서에 없음 → 스킬 기본값 p<0.01
# 민감도       : 극단값 1행(userid 6390605) 제외 후 재계산
from math import ceil, sqrt
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
from scipy.stats import norm
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "output" / "charts"
CTRL, TREAT = "gate_30", "gate_40"
MDE, GUARD = 1.0, -1.0  # %p

df = pd.read_csv(ROOT / "data" / "cookie_cats.csv", encoding="utf-8-sig")
print("== 1. 데이터 ==", df.shape, "| 그룹 version | 주 retention_7 | 가드레일 retention_1 | 날짜·세그먼트 컬럼 없음")

# 0. 설계서 표본 수 검증
za, zb = norm.ppf(0.975), norm.ppf(0.80)
p1, p2 = 0.19, 0.20
n_unpooled = (za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2
pbar = (p1 + p2) / 2
n_pooled = (za * sqrt(2 * pbar * (1 - pbar)) + zb * sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
print(f"\n== 0. 표본 수 검증 == 비합동 분산식 {ceil(n_unpooled):,}명 | 합동 분산식 {ceil(n_pooled):,}명 (설계서 24,641명)")

print("\n== 2. SRM ==")
n = df["version"].value_counts().reindex([CTRL, TREAT])
chi, srm_p = stats.chisquare(n)
print(f"{n.to_dict()} chi2={chi:.3f} p={srm_p:.4f} → {'경고(p<0.01)' if srm_p < 0.01 else '통과'} | "
      f"그룹당 필요 24,641명 충족: {bool((n >= 24641).all())}")
pc = df.loc[df["version"] == CTRL, "retention_7"].mean()
se = sqrt(pc * (1 - pc) / n[CTRL] + (pc + MDE / 100) * (1 - pc - MDE / 100) / n[TREAT])
print(f"실제 표본으로 +{MDE}%p 검출 검정력 ≈ {norm.cdf((MDE / 100) / se - za):.1%}")


def compare(d, y, label):
    t, c = d[d["version"] == TREAT], d[d["version"] == CTRL]
    nt, nc, kt, kc = len(t), len(c), int(t[y].sum()), int(c[y].sum())
    pt, pc_ = kt / nt, kc / nc
    _, p = proportions_ztest([kt, kc], [nt, nc])
    lo, hi = confint_proportions_2indep(kt, nt, kc, nc, method="wald")
    return dict(구분=label, 지표=y, nA=nc, nB=nt, kA=kc, kB=kt, 율A=pc_ * 100, 율B=pt * 100,
                차이pp=(pt - pc_) * 100, 상대변화=(pt / pc_ - 1) * 100, CI하=lo * 100, CI상=hi * 100, p=p)


def show(rows):
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"))
    return t


print("\n== 3. 주 지표: retention_7 ==")
main = show([compare(df, "retention_7", "주 분석(배정 전체)"),
             compare(df[df["userid"] != 6390605], "retention_7", "민감도(극단값 제외)")])
m = main.iloc[0]
crit_main = m["CI하"] > 0
print(f"판단 기준 ① 95% CI 전체 > 0: {crit_main} | 점추정이 MDE(+{MDE}%p) 이상: {m['차이pp'] >= MDE}")

print("\n== 4. 가드레일: retention_1 ==")
guard = show([compare(df, "retention_1", "주 분석(배정 전체)")])
g = guard.iloc[0]
g_point = g["차이pp"] > GUARD          # 점추정이 −1%p보다 덜 나쁨
g_ci = g["CI하"] > GUARD               # CI 하한까지 −1%p보다 덜 나쁨 (엄격한 해석)
print(f"판단 기준 ② 가드레일 — 점추정 기준 충족: {g_point} ({g['차이pp']:+.2f}%p) | "
      f"CI 하한 기준 충족: {g_ci} (하한 {g['CI하']:+.2f}%p)")

decision = "B안 채택 검토" if (crit_main and g_point) else "B안 채택하지 않음 (A안 유지)"
print("\n최종 판단 →", decision)
print("== 5. 기간 효과 == 날짜 컬럼 없음 → 평가 불가")
print("== 6. 세그먼트 == 기기·유입 컬럼 없음 → 평가 불가")

# 차트: 판단 기준선(0, MDE, 가드레일)과 함께 본 효과 크기
fp = pd.concat([main, guard], ignore_index=True)
fp["라벨"] = ["주 지표 · 7일 재방문율", "민감도 · 7일 재방문율(극단값 제외)", "가드레일 · 1일 재방문율"]
fp = fp.iloc[::-1]
fig = go.Figure(go.Scatter(
    x=fp["차이pp"], y=fp["라벨"], mode="markers",
    marker=dict(size=11, color=["#E45756" if l.startswith("주") else "#4C78A8" for l in fp["라벨"]]),
    error_x=dict(type="data", symmetric=False, array=fp["CI상"] - fp["차이pp"], arrayminus=fp["차이pp"] - fp["CI하"]),
    customdata=fp[["nA", "nB", "p"]],
    hovertemplate="%{y}<br>B−A %{x:+.2f}%p<br>nA=%{customdata[0]:,} nB=%{customdata[1]:,} p=%{customdata[2]:.4f}<extra></extra>"))
fig.add_vline(x=0, line_dash="dash", line_color="#555")
fig.add_vline(x=MDE, line_dash="dot", line_color="#54A24B", annotation_text="MDE +1%p", annotation_position="top")
fig.add_vline(x=GUARD, line_dash="dot", line_color="#F58518", annotation_text="가드레일 −1%p", annotation_position="top")
fig.update_layout(
    title=dict(text=f"B안(40단계)은 7일 재방문율을 높이지 못했고 오히려 {abs(m['차이pp']):.2f}%p 낮췄다 "
                    f"(95% CI {m['CI하']:+.2f}~{m['CI상']:+.2f}%p)<br>→ 판단 기준(CI 전체 > 0)을 충족하지 못해 A안 유지"
                    f"<br><sup>무작위 배정 실험 · B − A 차이와 95% 신뢰구간 · n={len(df):,} · SRM p={srm_p:.4f}(경고)</sup>", x=0.01),
    template="plotly_white", font=dict(family="Malgun Gothic, sans-serif", size=14),
    width=1150, height=520, xaxis_title="B(40단계) − A(30단계) (%p)", xaxis_range=[-1.6, 1.4], margin=dict(l=320, t=130))
fig.write_html(CHARTS / "13_cookie_v3_판단.html", include_plotlyjs="cdn")
fig.write_image(CHARTS / "13_cookie_v3_판단.png", scale=2)
print("\nchart saved")
