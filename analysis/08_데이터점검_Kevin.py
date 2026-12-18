"""Kevin.csv 사전 점검 (읽기 전용: 원본을 수정하거나 아무 행도 지우지 않는다)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "Kevin.csv"

df = pd.read_csv(SRC, encoding="utf-8-sig")

print(f"## 기본 정보\n행 {len(df):,} / 열 {df.shape[1]}\n")

# 컬럼별 자료형·결측·고유값
rows = []
for c in df.columns:
    s = df[c]
    blank = (s.astype(str).str.strip() == "").sum() if s.dtype == object else 0
    rows.append({
        "컬럼": c,
        "자료형": str(s.dtype),
        "결측(NaN)": int(s.isna().sum()),
        "빈문자열": int(blank),
        "고유값수": int(s.nunique(dropna=True)),
        "예시": ", ".join(map(str, s.dropna().unique()[:4])),
    })
print("## 컬럼별 요약")
print(pd.DataFrame(rows).to_string(index=False))

# 범주형 값 분포
print("\n## 범주형 값 분포")
for c in df.columns:
    if df[c].dtype == object or df[c].nunique() <= 12:
        vc = df[c].value_counts(dropna=False)
        print(f"\n### {c}\n" + vc.to_frame("n").to_string())

# 중복
dup_all = df.duplicated(keep="first").sum()
dup_rows = df.duplicated(keep=False).sum()
print(f"\n## 중복\n완전 중복 행(첫 행 제외): {dup_all:,}\n중복에 관여한 전체 행: {dup_rows:,}")
if dup_all:
    print("\n중복 예시 상위 5개 패턴:")
    print(df[df.duplicated(keep=False)].value_counts().head(5).to_frame("반복횟수").to_string())

# 수치형 이상치 (IQR 1.5배) + 기술통계
num = df.select_dtypes("number")
print("\n## 수치형 기술통계")
print(num.describe().T.to_string())

print("\n## 이상치 (IQR 1.5배 기준)")
orows = []
for c in num.columns:
    s = num[c].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((s < lo) | (s > hi)).sum())
    orows.append({"컬럼": c, "Q1": q1, "Q3": q3, "하한": lo, "상한": hi,
                  "이상치수": n_out, "비율%": round(n_out / len(s) * 100, 2),
                  "최소": s.min(), "최대": s.max(), "음수": int((s < 0).sum())})
print(pd.DataFrame(orows).to_string(index=False))

# 논리 점검
print("\n## 논리 점검")
checks = {
    "spend>0 인데 conversion=0": ((df["spend"] > 0) & (df["conversion"] == 0)).sum(),
    "conversion=1 인데 spend=0": ((df["conversion"] == 1) & (df["spend"] == 0)).sum(),
    "conversion=1 인데 visit=0": ((df["conversion"] == 1) & (df["visit"] == 0)).sum(),
    "mens=0 이고 womens=0": ((df["mens"] == 0) & (df["womens"] == 0)).sum(),
}
seg_bounds = df["history_segment"].str.extract(r"\$([\d,]+)\s*-\s*\$([\d,]+)")
if not seg_bounds.isna().all().all():
    lo_b = pd.to_numeric(seg_bounds[0].str.replace(",", ""), errors="coerce")
    hi_b = pd.to_numeric(seg_bounds[1].str.replace(",", ""), errors="coerce")
    checks["history가 history_segment 구간 밖"] = (
        lo_b.notna() & ((df["history"] < lo_b) | (df["history"] > hi_b))
    ).sum()
for k, v in checks.items():
    print(f"- {k}: {int(v):,}")

# 연속형 값 상위 10개
for c in ["spend", "history"]:
    print(f"\n### {c} 상위 10개 값")
    print(df[c].nlargest(10).to_list())
