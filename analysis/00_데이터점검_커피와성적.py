# 01_커피와성적.csv 첫 점검 (읽기 전용: 원본은 수정하지 않음)
import sys
import pandas as pd

PATH = "data/01_커피와성적.csv"
df = pd.read_csv(PATH, encoding="utf-8-sig")

print("== 크기 ==", df.shape)
print("\n== 자료형 / 결측 / 고유값 ==")
print(pd.DataFrame({"dtype": df.dtypes, "결측": df.isna().sum(), "고유값수": df.nunique()}))

print("\n== 결측 행 ==")
print(df[df.isna().any(axis=1)].to_string())

print("\n== 완전 중복 행(모든 컬럼 동일) ==", df.duplicated().sum())
print(df[df.duplicated(keep=False)].sort_values("학생ID").to_string())
print("\n== 학생ID 중복 ==", df["학생ID"].duplicated().sum())
print(df[df["학생ID"].duplicated(keep=False)].sort_values("학생ID").to_string())

print("\n== 범주형 값 분포 ==")
for c in ["학년", "전공"]:
    print(df[c].value_counts(dropna=False).sort_index().to_dict())

print("\n== 기술통계 ==")
print(df.describe().T)

print("\n== 이상치 (IQR 1.5배 기준) ==")
for c in ["하루커피잔수", "주당공부시간", "평균수면시간", "기말점수"]:
    s = df[c].dropna()
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = df[(df[c] < lo) | (df[c] > hi)]
    print(f"{c}: 범위[{s.min()}, {s.max()}] 울타리[{lo:.2f}, {hi:.2f}] 이상치 {len(out)}개")
    if len(out):
        print(out.to_string())
