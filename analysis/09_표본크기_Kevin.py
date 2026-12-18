"""전환율 0.57% → 0.87% (+0.3%p) 를 검출하는 데 필요한 그룹당 표본 크기.
양측 검정, alpha=0.05, 검정력 80%, 두 그룹 1:1.
"""
from math import asin, ceil, sqrt
from pathlib import Path

import pandas as pd
from scipy.stats import norm

P1, DIFF, ALPHA, POWER = 0.0057, 0.003, 0.05, 0.80
P2 = P1 + DIFF
za, zb = norm.ppf(1 - ALPHA / 2), norm.ppf(POWER)

# 1) 두 비율 z-검정 정규근사 공식
pbar = (P1 + P2) / 2
n_z = ((za * sqrt(2 * pbar * (1 - pbar)) + zb * sqrt(P1 * (1 - P1) + P2 * (1 - P2))) ** 2) / DIFF**2

# 2) Cohen's h (arcsine 변환) — statsmodels NormalIndPower와 같은 방식
h = 2 * asin(sqrt(P2)) - 2 * asin(sqrt(P1))
n_h = 2 * ((za + zb) / h) ** 2

print(f"p1={P1:.2%}, p2={P2:.2%}, 상대 증가 {DIFF / P1:.0%}")
print(f"정규근사 공식: 그룹당 {ceil(n_z):,}명 (총 {2 * ceil(n_z):,})")
print(f"Cohen's h={h:.4f}: 그룹당 {ceil(n_h):,}명 (총 {2 * ceil(n_h):,})")

# 참고: 실제 데이터의 segment별 전환율
df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "Kevin.csv", encoding="utf-8-sig")
print(df.groupby("segment")["conversion"].agg(n="size", 전환율="mean").round(4).to_string())
