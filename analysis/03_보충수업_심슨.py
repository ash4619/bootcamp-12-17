# 보충수업 방식(대면/온라인)별 통과율: 전체 vs 기초실력(상/하)별 비교
import math
import pandas as pd

df = pd.read_csv("data/02_보충수업_심슨.csv", encoding="utf-8-sig")
print("행·열", df.shape, "| 결측", int(df.isna().sum().sum()),
      "| 완전중복", int(df.duplicated().sum()), "| 학생ID 중복", int(df["학생ID"].duplicated().sum()))

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h

def diff_test(a, b):
    """대면(a) - 온라인(b) 통과율 차이, 95% CI, 두 비율 z검정 p값"""
    ka, na, kb, nb = a.sum(), len(a), b.sum(), len(b)
    pa, pb = ka / na, kb / nb
    se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    pp = (ka + kb) / (na + nb)
    se0 = math.sqrt(pp * (1 - pp) * (1 / na + 1 / nb))
    z = (pa - pb) / se0
    p = math.erfc(abs(z) / math.sqrt(2))
    return pa - pb, pa - pb - 1.96 * se, pa - pb + 1.96 * se, p

def table(sub, label):
    rows = []
    for m in ["대면", "온라인"]:
        s = sub.loc[sub["보충수업방식"] == m, "통과여부"]
        lo, hi = wilson(s.sum(), len(s))
        rows.append(f"  {m:4s} n={len(s):3d} 통과 {s.sum():3d} 통과율 {s.mean():.1%} (95% CI {lo:.1%}~{hi:.1%})")
    d, lo, hi, p = diff_test(sub.loc[sub["보충수업방식"] == "대면", "통과여부"],
                             sub.loc[sub["보충수업방식"] == "온라인", "통과여부"])
    print(f"[{label}]"); print("\n".join(rows))
    print(f"  차이(대면-온라인) {d*100:+.1f}%p (95% CI {lo*100:+.1f}~{hi*100:+.1f}%p), p={p:.4f}")

table(df, "전체")
for lvl in ["상", "하"]:
    table(df[df["기초실력"] == lvl], f"기초실력 {lvl}")

print("\n[누가 어느 방식을 들었나] 방식별 기초실력 구성")
print(pd.crosstab(df["보충수업방식"], df["기초실력"], margins=True))
print(pd.crosstab(df["보충수업방식"], df["기초실력"], normalize="index").round(3))
print("\n[기초실력별 통과율]")
print(df.groupby("기초실력")["통과여부"].agg(["count", "mean"]).round(3))
