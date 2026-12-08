from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="계좌 개설 사기 탐지: 룰과 모델 비교", layout="wide")

RES = Path(__file__).parent / "results"
ORDER = ["Base", "Variant I", "Variant II", "Variant III", "Variant IV", "Variant V"]

RENAME = {
    "flag_rate": "걸린 비율",
    "precision": "precision",
    "recall": "검출률",
    "lift": "lift",
    "fp_per_1000": "1,000건당 오탐",
    "fpr_50plus": "오탐률 50세 이상",
    "fpr_under50": "오탐률 50세 미만",
}
FMT = {
    "걸린 비율": "{:.1%}",
    "precision": "{:.1%}",
    "검출률": "{:.1%}",
    "오탐률 50세 이상": "{:.1%}",
    "오탐률 50세 미만": "{:.1%}",
    "lift": "{:.2f}",
    "1,000건당 오탐": "{:,.1f}",
}


@st.cache_data
def load_all():
    return {
        "scores": pd.read_parquet(RES / "scores.parquet"),
        "rule_single": pd.read_csv(RES / "rule_single.csv"),
        "rule_combo": pd.read_csv(RES / "rule_combo.csv"),
        "var_single": pd.read_csv(RES / "variant_single.csv"),
        "var_combo": pd.read_csv(RES / "variant_combo.csv"),
    }


data = load_all()


@st.cache_data
def get_split(name):
    d = data["scores"]
    d = d[d["split"] == name]
    return (
        d["fraud_bool"].to_numpy() == 1,
        d["age_50plus"].to_numpy().astype(bool),
        d["score"].to_numpy(),
        d["rule_hits"].to_numpy(),
    )


def summarize(y, old, flag):
    n = len(y)
    tp = (flag & y).sum()
    fp = (flag & ~y).sum()
    k = flag.sum()
    return {
        "걸린 비율": k / n,
        "검출률": tp / y.sum(),
        "precision": tp / k,
        "1,000건당 오탐": fp / n * 1000,
        "오탐률 50세 이상": (flag & ~y & old).sum() / (~y & old).sum(),
        "오탐률 50세 미만": (flag & ~y & ~old).sum() / (~y & ~old).sum(),
    }


@st.cache_data
def model_curve(name):
    y, old, score, _ = get_split(name)
    rows = []
    for r in np.linspace(0.005, 0.5, 100):
        s = summarize(y, old, score >= np.quantile(score, 1 - r))
        rows.append({"1,000건당 오탐": s["1,000건당 오탐"], "검출률(%)": s["검출률"] * 100})
    out = pd.DataFrame(rows)
    out["구분"] = "모델 곡선"
    return out


def styled(df):
    return df.style.format({c: f for c, f in FMT.items() if c in df.columns})


def pretty(df):
    return styled(df[list(RENAME)].rename(columns=RENAME))


st.title("계좌 개설 사기 탐지: 룰과 모델 비교")
st.caption(
    "BAF Dataset Suite 기반 룰 성능 측정과 LightGBM 보완 효과 검증 | "
    "[GitHub](https://github.com/whiteblackparang/bank-account-fraud-rule-evaluation)"
)

tab1, tab2, tab3 = st.tabs(["룰과 모델 비교", "룰 베이스라인", "분포 변화 검증"])

with tab1:
    c1, c2, c3 = st.columns([1, 1, 2])
    split = c1.radio(
        "평가 구간",
        ["test", "valid"],
        format_func={"test": "test (6~7월)", "valid": "valid (5월)"}.get,
    )
    y, old, score, hits = get_split(split)
    rule_rows = {f"룰 {n}개 이상": summarize(y, old, hits >= n) for n in (1, 2, 3)}

    base = c2.selectbox("걸러낼 비율 기준", ["직접 설정", "룰 3개 이상과 동일", "룰 2개 이상과 동일"])
    if base == "룰 3개 이상과 동일":
        rate = rule_rows["룰 3개 이상"]["걸린 비율"]
        c3.metric("걸러낼 비율", f"{rate:.1%}")
    elif base == "룰 2개 이상과 동일":
        rate = rule_rows["룰 2개 이상"]["걸린 비율"]
        c3.metric("걸러낼 비율", f"{rate:.1%}")
    else:
        rate = c3.slider("걸러낼 신청 비율 (%)", 1.0, 40.0, 9.5, 0.5) / 100

    model_row = summarize(y, old, score >= np.quantile(score, 1 - rate))

    m = st.columns(5)
    m[0].metric("검출률", f"{model_row['검출률']:.1%}")
    m[1].metric("precision", f"{model_row['precision']:.1%}")
    m[2].metric("1,000건당 오탐", f"{model_row['1,000건당 오탐']:,.1f}")
    m[3].metric("오탐률 50세 이상", f"{model_row['오탐률 50세 이상']:.1%}")
    m[4].metric("오탐률 50세 미만", f"{model_row['오탐률 50세 미만']:.1%}")

    table = pd.DataFrame({"모델": model_row, **rule_rows}).T
    st.dataframe(styled(table))

    points = pd.DataFrame(
        [
            {"구분": k, "1,000건당 오탐": v["1,000건당 오탐"], "검출률(%)": v["검출률"] * 100}
            for k, v in rule_rows.items()
        ]
        + [
            {
                "구분": "모델 (선택 지점)",
                "1,000건당 오탐": model_row["1,000건당 오탐"],
                "검출률(%)": model_row["검출률"] * 100,
            }
        ]
    )
    st.scatter_chart(
        pd.concat([model_curve(split), points], ignore_index=True),
        x="1,000건당 오탐",
        y="검출률(%)",
        color="구분",
    )
    st.caption(
        "모델: 선택 구간 점수 상위 비율을 걸러낸 결과 | 룰: train에서 정한 임계값을 그대로 적용 | "
        "걸린 신청의 대부분은 정상 고객이라 자동 거절보다 추가 인증과 수동 심사 대상 분류에 적합"
    )

with tab2:
    sp = st.radio("구간", ["train", "valid"], horizontal=True, key="rule_split")
    st.subheader("단일 룰")
    single = data["rule_single"]
    st.dataframe(pretty(single[single["split"] == sp].set_index("rule")))
    st.subheader("조합 룰")
    combo = data["rule_combo"]
    st.dataframe(pretty(combo[combo["split"] == sp].set_index("combo")))
    st.subheader("룰별 lift: train vs valid")
    st.bar_chart(single.pivot(index="rule", columns="split", values="lift"))
    st.caption("임계값은 train에서만 확정, valid에는 적용만 | 생년월일당 메일 수 룰만 lift 하락")

with tab3:
    vc = data["var_combo"]
    st.subheader("데이터셋별 검출률 (6~7월)")
    recall = vc[vc["method"].isin(["룰 3개 이상", "모델 3개 이상 동일비율"])].pivot(
        index="dataset", columns="method", values="recall"
    )
    recall = (recall * 100).reindex(ORDER).rename(columns={"모델 3개 이상 동일비율": "모델 (같은 걸린 비율)"})
    st.bar_chart(recall)

    st.subheader("방식별 상세")
    method = st.selectbox("조합과 방식", sorted(vc["method"].unique()))
    st.dataframe(pretty(vc[vc["method"] == method].set_index("dataset").reindex(ORDER)))

    st.subheader("룰별 lift")
    vs = data["var_single"].pivot(index="rule", columns="dataset", values="lift")[ORDER]
    st.dataframe(vs.style.format("{:.2f}"))
    st.caption(
        "Base 기준 임계값과 컷오프를 고정해 적용 | Variant III과 IV는 6~7월 공통 컬럼 기준 "
        "행 순서만 다른 동일 데이터 | Variant 자체 학습 구간 재학습은 미수행"
    )