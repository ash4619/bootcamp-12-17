"""CSV 업로드 데이터 탐색 앱

실행:  streamlit run explore_app.py
- 탭1 개요: 행·열 수, 결측치, 중복
- 탭2 분포: 숫자 컬럼 히스토그램
- 탭3 관계: X·Y 산점도 + 상관계수(+ 색으로 나눌 컬럼, 그룹별 상관)
"""
import io
import math

import pandas as pd
import plotly.express as px
import scipy.stats as stats
import streamlit as st

st.set_page_config(page_title="CSV 데이터 탐색", page_icon="📊", layout="wide")

CAUSAL_NOTE = (
    "**상관 ≠ 인과**  \n"
    "두 변수가 함께 움직인다는 뜻일 뿐, X가 Y를 바꾼다는 뜻이 아닙니다. "
    "제3의 변수(교란변수), 역인과(Y→X), 선택편향을 먼저 의심하세요. "
    "'원인'이라고 말할 수 있는 건 무작위 배정 실험(A/B 테스트) 결과뿐입니다."
)
NONE = "(없음)"


# ---------- 데이터 읽기 ----------
@st.cache_data
def load_csv(raw: bytes) -> tuple[pd.DataFrame, str]:
    """utf-8-sig → cp949 → euc-kr 순서로 시도해 한글 CSV를 읽는다."""
    last_err = None
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc), enc
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"인코딩을 알 수 없습니다: {last_err}")


# ---------- 통계 도우미 ----------
def corr_with_ci(x: pd.Series, y: pd.Series):
    """피어슨 r, 95% 신뢰구간(Fisher z), p값, n. 계산 불가면 None."""
    d = pd.concat([x, y], axis=1).dropna()
    n = len(d)
    if n < 4 or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
        return None
    r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
    r_clip = max(min(r, 0.999999), -0.999999)
    z, se = math.atanh(r_clip), 1 / math.sqrt(n - 3)
    return {"r": r, "lo": math.tanh(z - 1.96 * se), "hi": math.tanh(z + 1.96 * se), "p": p, "n": n}


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def strength(r: float) -> str:
    a = abs(r)
    if a < 0.1:
        return "거의 없음"
    if a < 0.3:
        return "약함"
    if a < 0.5:
        return "중간"
    return "강함"


# ---------- 사이드바 ----------
st.sidebar.header("📂 데이터 불러오기")
up = st.sidebar.file_uploader("CSV 파일을 올려주세요", type=["csv"])
st.sidebar.caption("인코딩은 utf-8-sig / cp949 순서로 자동 감지합니다. 원본 파일은 수정하지 않습니다.")

st.title("📊 CSV 데이터 탐색")

if up is None:
    st.info("왼쪽 사이드바에서 CSV 파일을 업로드하면 탐색을 시작합니다. 예: `data/01_커피와성적.csv`")
    st.stop()

try:
    df, enc = load_csv(up.getvalue())
except Exception as e:  # noqa: BLE001
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

st.sidebar.success(f"{up.name}\n\n{len(df):,}행 × {df.shape[1]}열 · 인코딩 {enc}")

num_cols = df.select_dtypes("number").columns.tolist()
# 색으로 나눌 후보: 고유값 20개 이하인 컬럼(범주처럼 쓸 수 있는 것)
group_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 20]

tab1, tab2, tab3 = st.tabs(["① 개요", "② 분포", "③ 관계"])

# ---------- 탭1 개요 ----------
with tab1:
    n_missing = int(df.isna().sum().sum())
    n_dup = int(df.duplicated().sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("행 수", f"{len(df):,}")
    c2.metric("열 수", df.shape[1])
    c3.metric("결측치(셀)", f"{n_missing:,}", help="비어 있는 칸의 총 개수")
    c4.metric("완전 중복 행", f"{n_dup:,}", help="모든 컬럼 값이 같은 행 (첫 행 제외)")

    st.subheader("컬럼별 요약")
    summary = pd.DataFrame({
        "자료형": df.dtypes.astype(str),
        "결측": df.isna().sum(),
        "결측 비율(%)": (df.isna().mean() * 100).round(1),
        "고유값 수": df.nunique(dropna=True),
        "예시 값": [", ".join(map(str, df[c].dropna().unique()[:3])) for c in df.columns],
    })
    st.dataframe(summary, width="stretch")

    if n_missing:
        with st.expander(f"결측이 있는 행 보기 ({int(df.isna().any(axis=1).sum())}행)"):
            st.dataframe(df[df.isna().any(axis=1)], width="stretch")
    if n_dup:
        with st.expander(f"중복 행 보기 (원본+중복 {int(df.duplicated(keep=False).sum())}행)"):
            st.dataframe(df[df.duplicated(keep=False)].sort_values(df.columns.tolist()),
                            width="stretch")

    with st.expander("데이터 미리보기 (앞 20행)"):
        st.dataframe(df.head(20), width="stretch")

# ---------- 탭2 분포 ----------
with tab2:
    if not num_cols:
        st.warning("숫자 컬럼이 없습니다.")
    else:
        left, right = st.columns([1, 3])
        with left:
            col = st.selectbox("숫자 컬럼", num_cols, key="hist_col")
            bins = st.slider("구간(bin) 수", 5, 100, 30)
            s = df[col].dropna()
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            st.markdown(
                f"- n = **{len(s):,}** (결측 {df[col].isna().sum()} 제외)\n"
                f"- 평균 **{s.mean():.2f}** · 중앙값 **{s.median():.2f}**\n"
                f"- 표준편차 {s.std():.2f}\n"
                f"- 최소 {s.min():g} · 최대 {s.max():g}\n"
                f"- IQR 1.5배 밖 값: **{n_out}개**"
            )
        with right:
            fig = px.histogram(df, x=col, nbins=bins, marginal="box",
                               title=f"{col} 분포 (n={len(s):,})", template="plotly_white")
            fig.update_layout(yaxis_title="개수",
                              bargap=0.05)
            st.plotly_chart(fig, width="stretch")

# ---------- 탭3 관계 ----------
with tab3:
    if len(num_cols) < 2:
        st.warning("숫자 컬럼이 2개 이상 있어야 관계를 볼 수 있습니다.")
    else:
        a, b, c = st.columns(3)
        x = a.selectbox("X (가로축)", num_cols, index=0, key="x")
        y_opts = [k for k in num_cols if k != x]
        y = b.selectbox("Y (세로축)", y_opts, index=len(y_opts) - 1, key="y")
        color = c.selectbox("색으로 나눌 컬럼", [NONE] + [k for k in group_cols if k not in (x, y)], key="color")
        color = None if color == NONE else color

        res = corr_with_ci(df[x], df[y])

        # 상관계수 + 고정 안내문 (항상 나란히 표시)
        m_col, note_col = st.columns([1, 2])
        with m_col:
            if res:
                st.metric(f"상관계수 r ({x} vs {y})", f"{res['r']:.3f}")
                st.caption(f"95% CI {res['lo']:.2f} ~ {res['hi']:.2f} · {fmt_p(res['p'])} · "
                              f"n = {res['n']:,} · 관계 세기: {strength(res['r'])}")
            else:
                st.metric(f"상관계수 r ({x} vs {y})", "계산 불가")
                st.caption("유효한 값이 4개 미만이거나 한쪽 값이 모두 같습니다.")
        with note_col:
            st.warning(CAUSAL_NOTE, icon="⚠️")

        plot_df = df.dropna(subset=[x, y]).copy()
        if color:
            plot_df[color] = plot_df[color].astype(str)  # 숫자 범주(학년 등)도 색 범주로
        fig = px.scatter(
            plot_df, x=x, y=y, color=color, opacity=0.6,
            trendline="ols", trendline_scope="trace" if color else "overall",
            title=f"{x} vs {y}" + (f" · {color}별" if color else ""),
            template="plotly_white",
            hover_data=[df.columns[0]] if df.columns[0] not in (x, y) else None,
        )
        st.plotly_chart(fig, width="stretch")

        if color:
            st.subheader(f"{color}별 상관계수")
            st.caption("전체 결과와 그룹별 결과가 다르면 둘 다 보고하세요 (심슨의 역설 점검).")
            rows = []
            if res:
                rows.append({color: "전체", "n": res["n"], "r": round(res["r"], 3),
                             "95% CI": f"{res['lo']:.2f} ~ {res['hi']:.2f}", "p": fmt_p(res["p"])})
            for g, sub in df.groupby(df[color].astype(str)):
                rr = corr_with_ci(sub[x], sub[y])
                rows.append({color: g, "n": rr["n"] if rr else len(sub.dropna(subset=[x, y])),
                             "r": round(rr["r"], 3) if rr else None,
                             "95% CI": f"{rr['lo']:.2f} ~ {rr['hi']:.2f}" if rr else "계산 불가",
                             "p": fmt_p(rr["p"]) if rr else "-"})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
