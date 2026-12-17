# 경찰청 연도별 사이버 범죄 통계(2014~2025) 분석
# 원본은 cp949 → 읽기만 하고, 정리본은 utf-8-sig 긴 표로 output/에 저장
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SRC = "data/경찰청_연도별 사이버 범죄 통계 현황_20251231.csv"
raw = pd.read_csv(SRC, encoding="cp949")
print("== 점검 ==", raw.shape, "결측", int(raw.isna().sum().sum()), "중복", int(raw.duplicated().sum()))
print("구분 값:", raw["구분"].unique().tolist(), "| 연도:", sorted(raw["연도"].unique()))

types = [c for c in raw.columns if c not in ("연도", "구분")]
# 경찰청 사이버범죄 분류체계의 3대 유형 (컬럼 순서 기준)
GROUP = {}
for c in types[:types.index("기타 정보통신망 침해형 범죄") + 1]:
    GROUP[c] = "정보통신망 침해"
for c in types[types.index("사이버사기_직거래"):types.index("기타 정보통신망 이용형 범죄") + 1]:
    GROUP[c] = "정보통신망 이용"
for c in types[types.index("사이버 성폭력_불법성영상물"):]:
    GROUP[c] = "불법 콘텐츠"
assert len(GROUP) == len(types) == 38

long = raw.melt(id_vars=["연도", "구분"], var_name="세부유형", value_name="건수")
long["대분류"] = long["세부유형"].map(GROUP)
long["중분류"] = long["세부유형"].str.split("_").str[0]
tidy = long.pivot_table(index=["연도", "대분류", "중분류", "세부유형"], columns="구분", values="건수").reset_index()
tidy.columns.name = None
tidy = tidy[["연도", "대분류", "중분류", "세부유형", "발생건수", "검거건수"]].sort_values(["연도", "대분류", "세부유형"])
tidy[["발생건수", "검거건수"]] = tidy[["발생건수", "검거건수"]].astype(int)
tidy.to_csv("output/clean_사이버범죄_연도별.csv", index=False, encoding="utf-8-sig")
print("정리본 저장:", tidy.shape)

# 검거 > 발생인 칸 (전년도 발생분 검거 등)
over = tidy[tidy["검거건수"] > tidy["발생건수"]]
print("\n검거>발생 칸 수:", len(over)); print(over.to_string(index=False))

# 분류 변경 흔적: 어떤 해부터/까지만 0인 유형
print("\n== 연도별로 0이 이어지는 유형(분류 변경 의심) ==")
occ = tidy.pivot_table(index="세부유형", columns="연도", values="발생건수")
for t, row in occ.iterrows():
    zero_years = [y for y, v in row.items() if v == 0]
    if zero_years:
        print(f"{t}: 0인 해 {zero_years}")

# 1) 전체 추이
yr = tidy.groupby("연도")[["발생건수", "검거건수"]].sum()
yr["검거율(%)"] = (yr["검거건수"] / yr["발생건수"] * 100).round(1)
yr["발생 전년비(%)"] = (yr["발생건수"].pct_change() * 100).round(1)
print("\n== 연도별 전체 ==\n", yr.to_string())

# 2) 대분류 추이
grp = tidy.groupby(["연도", "대분류"])[["발생건수", "검거건수"]].sum().reset_index()
grp["검거율(%)"] = (grp["검거건수"] / grp["발생건수"] * 100).round(1)
gp = grp.pivot(index="연도", columns="대분류", values="발생건수")
print("\n== 대분류 발생 ==\n", gp.to_string())
print("\n== 대분류 검거율 ==\n", grp.pivot(index="연도", columns="대분류", values="검거율(%)").to_string())
share = gp.div(gp.sum(axis=1), axis=0).mul(100).round(1)
print("\n== 대분류 비중(%) ==\n", share.to_string())

# 3) 중분류 추이 (사기·금융·정보탈취 묶어 보기)
mid = tidy.groupby(["연도", "중분류"])["발생건수"].sum().unstack()
print("\n== 중분류 발생 ==\n", mid.T.to_string())

# 4) 2025 상위 세부유형
t25 = tidy[tidy["연도"] == 2025].copy()
t24 = tidy[tidy["연도"] == 2024].set_index("세부유형")
t25["2024발생"] = t25["세부유형"].map(t24["발생건수"])
t25["전년비(%)"] = ((t25["발생건수"] / t25["2024발생"] - 1) * 100).round(1)
t25["검거율(%)"] = (t25["검거건수"] / t25["발생건수"] * 100).round(1)
t25["비중(%)"] = (t25["발생건수"] / t25["발생건수"].sum() * 100).round(1)
top = t25.sort_values("발생건수", ascending=False)
print("\n== 2025 세부유형 (발생 순) ==\n", top[["세부유형", "대분류", "발생건수", "2024발생", "전년비(%)", "검거건수", "검거율(%)", "비중(%)"]].to_string(index=False))

# 5) 2014→2025 세부유형 변화 (양쪽 모두 >0)
t14 = tidy[tidy["연도"] == 2014].set_index("세부유형")["발생건수"]
ch = pd.DataFrame({"2014": t14, "2025": t25.set_index("세부유형")["발생건수"]})
ch["배수"] = (ch["2025"] / ch["2014"]).round(2)
print("\n== 2014→2025 ==\n", ch.sort_values("2025", ascending=False).to_string())

# 6) 최근 5년 추이 주요 세부유형
keys = ["사이버사기_직거래", "사이버사기_사이버투자사기", "사이버사기_기타", "사이버 명예훼손_모욕",
        "사이버 성폭력_허위영상물", "악성프로그램_랜섬웨어", "사이버 도박_스포츠토토", "정보탈취연계형범죄_몸캠피싱",
        "사이버사기_연애빙지사기", "사이버금융범죄_메신저이용사기", "정보탈취연계형범죄_메신저피싱"]
print("\n== 주요 세부유형 연도별 발생 ==\n", occ.loc[keys].to_string())
print("\n== 주요 세부유형 연도별 검거율 ==")
ar = tidy.pivot_table(index="세부유형", columns="연도", values="검거건수") / occ * 100
print(ar.loc[keys].round(1).to_string())

# ---------- 차트 ----------
FONT = dict(family="Malgun Gothic, sans-serif", size=14)
def save(fig, name):
    fig.write_html(f"output/charts/{name}.html", include_plotlyjs="cdn")
    fig.write_image(f"output/charts/{name}.png", scale=2)

# 차트1: 전체 발생·검거 + 검거율
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_bar(x=yr.index, y=yr["발생건수"], name="발생건수", marker_color="#4C78A8")
fig.add_bar(x=yr.index, y=yr["검거건수"], name="검거건수", marker_color="#9ECAE9")
fig.add_scatter(x=yr.index, y=yr["검거율(%)"], name="검거율(%)", mode="lines+markers+text",
                text=[f"{v:.0f}%" for v in yr["검거율(%)"]], textposition="top center",
                line=dict(color="#E45756", width=3), secondary_y=True)
fig.update_layout(title=dict(text=f"사이버범죄 발생은 11년 새 {yr.loc[2025,'발생건수']/yr.loc[2014,'발생건수']:.1f}배로 늘었고, 검거율은 2016년 {yr.loc[2016,'검거율(%)']:.0f}%를 정점으로 {yr.loc[2025,'검거율(%)']:.0f}%까지 내려왔다"
                             "<br><sup>경찰청 연도별 사이버 범죄 통계 2014~2025 · 전수 집계(표본 아님) · 검거건수에는 이전 연도 발생분이 포함될 수 있음</sup>", x=0.01),
                  barmode="group", template="plotly_white", font=FONT, width=1150, height=600,
                  legend=dict(orientation="h", y=-0.12))
fig.update_yaxes(title_text="건수", secondary_y=False)
fig.update_yaxes(title_text="검거율(%)", range=[0, 100], tickvals=[0, 20, 40, 60, 80, 100], secondary_y=True, showgrid=False)
fig.update_xaxes(dtick=1)
save(fig, "03_사이버범죄_전체추이")

# 차트2: 대분류별 발생 추이
colors = {"정보통신망 이용": "#4C78A8", "불법 콘텐츠": "#F58518", "정보통신망 침해": "#54A24B"}
fig = go.Figure()
for g in ["정보통신망 이용", "불법 콘텐츠", "정보통신망 침해"]:
    fig.add_scatter(x=gp.index, y=gp[g], name=f"{g} (2025 비중 {share.loc[2025, g]:.0f}%)", mode="lines+markers",
                    line=dict(color=colors[g], width=3))
fig.update_layout(title=dict(text=f"늘어난 사이버범죄의 대부분은 사기를 포함한 '정보통신망 이용형'이다 (2025년 전체의 {share.loc[2025,'정보통신망 이용']:.0f}%)"
                             "<br><sup>경찰청 분류체계 3대 유형별 발생건수 · 2014~2025</sup>", x=0.01),
                  template="plotly_white", font=FONT, width=1150, height=600, yaxis_title="발생건수",
                  legend=dict(orientation="h", y=-0.12))
fig.update_xaxes(dtick=1)
save(fig, "04_사이버범죄_대분류추이")

# 차트3: 2025 상위 10개 세부유형 발생 + 검거율
t10 = top.head(10).iloc[::-1]
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.65, 0.35], horizontal_spacing=0.03,
                    subplot_titles=("발생건수", "검거율(%)"))
fig.add_bar(y=t10["세부유형"], x=t10["발생건수"], orientation="h", marker_color="#4C78A8",
            text=[f"{v:,}" for v in t10["발생건수"]], textposition="outside", row=1, col=1, showlegend=False)
fig.add_bar(y=t10["세부유형"], x=t10["검거율(%)"], orientation="h", marker_color="#E45756",
            text=[f"{v:.0f}%" for v in t10["검거율(%)"]], textposition="outside", row=1, col=2, showlegend=False)
fig.update_xaxes(range=[0, t10["발생건수"].max() * 1.2], row=1, col=1)
fig.update_xaxes(range=[0, 110], row=1, col=2)
fig.update_layout(title=dict(text="2025년 가장 많이 발생한 것은 직거래 사기와 기타 사기였고, 기타·투자·연애빙자 사기의 검거율은 절반에 못 미쳤다"
                             "<br><sup>2025년 세부유형 상위 10개 · 경찰청 사이버 범죄 통계</sup>", x=0.01),
                  template="plotly_white", font=FONT, width=1200, height=650, margin=dict(l=260))
save(fig, "05_사이버범죄_2025_상위유형")
print("charts saved")
