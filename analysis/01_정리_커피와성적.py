# 01_커피와성적.csv 정리: 중복 제거 → 결측 행 제거 → output/clean_커피와성적.csv
# 원본(data/)은 수정하지 않음
import pandas as pd

SRC = "data/01_커피와성적.csv"
DST = "output/clean_커피와성적.csv"

raw = pd.read_csv(SRC, encoding="utf-8-sig")
n0 = len(raw)

# 1) 완전 중복 제거 (모든 컬럼이 같은 행, 첫 행만 남김)
dup_mask = raw.duplicated(keep="first")
dup_rows = raw[dup_mask]
step1 = raw[~dup_mask]
n1 = len(step1)

# 2) 결측 행 제거 (평균수면시간 결측)
na_mask = step1.isna().any(axis=1)
na_rows = step1[na_mask]
clean = step1[~na_mask].reset_index(drop=True)
n2 = len(clean)

clean.to_csv(DST, index=False, encoding="utf-8-sig")

# 민감도 점검: 결측 행을 지운 것이 결론을 바꾸나?
corr_400 = step1["하루커피잔수"].corr(step1["기말점수"])
corr_392 = clean["하루커피잔수"].corr(clean["기말점수"])
print(f"행 수: 원본 {n0} → 중복 제거 {n1} → 결측 제거 {n2}")
print("중복 제거 학생ID:", dup_rows["학생ID"].tolist(), "원본 행번호:", (dup_rows.index + 2).tolist())
print("결측 제거 학생ID:", na_rows["학생ID"].tolist())
print(f"커피-점수 상관 r: 400행 {corr_400:.3f} / 392행 {corr_392:.3f}")
print("결측 8명 평균:", na_rows[["하루커피잔수","주당공부시간","기말점수"]].mean().round(2).to_dict())
print("나머지 평균  :", clean[["하루커피잔수","주당공부시간","기말점수"]].mean().round(2).to_dict())
print("결측 8명 커피잔수:", na_rows["하루커피잔수"].value_counts().sort_index().to_dict(),
      "학년:", na_rows["학년"].value_counts().sort_index().to_dict())
# 결과 파일 재확인
chk = pd.read_csv(DST, encoding="utf-8-sig")
print("저장 확인:", chk.shape, "결측", int(chk.isna().sum().sum()), "중복", int(chk.duplicated().sum()), "ID중복", int(chk["학생ID"].duplicated().sum()))
