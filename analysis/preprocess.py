"""설문 원자료(xlsx) -> 분석용 데이터프레임.

- 앞 14명(5점 척도 사전조사 응답자)은 제외하고 4점 척도 응답자 106명만 사용
- Q8, Q11은 역문항이므로 5 - 원점수로 역채점
- 인구통계는 논문 <그림 3> 각주의 서열 점수 기준으로 부호화
"""
import re

import pandas as pd

LIKERT = {"전혀 그렇지 않다": 1, "그렇지 않다": 2, "그렇다": 3, "매우 그렇다": 4}
PRETEST_N = 14
REVERSED = [8, 11]

FACTORS = {
    "보상": [2, 8, 11, 12],
    "감정": [3, 5, 7, 9, 10],
    "자기합리화": [4, 13, 14, 15, 16],
    "보안넛지": [17, 18, 19, 20, 21, 22],
    "기술유출의도": [1, 6, 23, 24],
}

AGE = {"20대": 1, "30대": 2, "40대": 3, "50대": 4, "60대 이상": 4}
EDU = {
    "고등학교": 1,
    "전문대학(2·3년제) 졸업": 2,
    "대학교(4년제 이상)": 3,
    "대학원 석사": 4,
    "대학원 박사": 5,
}
# 직급: 사원/주임 1, 대리/과장·기타 2, 차장/부장·학계/연구직 3, 임원/경영진 4 (공동저자 합의 기준)
RANK = {
    **dict.fromkeys(["인턴", "사원", "주임", "매니저", "직원", "기사"], 1),
    **dict.fromkeys(["대리", "과장", "선임연구원", "프리랜서", "교사", "소장"], 2),
    **dict.fromkeys(["부장", "차장", "책임", "팀장", "대학원생", "교수", "조교수", "석사 연구원", "석사"], 3),
    **dict.fromkeys(["대표", "상무", "이사", "대표이사", "사장"], 4),
}


def tenure_years(text):
    s = str(text).replace(" ", "")
    y = re.search(r"(\d+)년", s)
    m = re.search(r"(\d+)개월", s)
    return (int(y.group(1)) if y else 0) + (int(m.group(1)) / 12 if m else 0)


def tenure_code(years):
    # 3년 미만 1, 3~7년 2, 7~12년 3, 12~20년 4, 20년 이상 5
    for code, upper in enumerate([3, 7, 12, 20], start=1):
        if years < upper:
            return code
    return 5


def load(path):
    raw = pd.read_excel(path).iloc[PRETEST_N:].reset_index(drop=True)

    items = {}
    for col in raw.columns:
        hit = re.match(r"\s*(\d+)\.", str(col))
        if hit:
            items[int(hit.group(1))] = raw[col].map(LIKERT)
    items = pd.DataFrame(items).sort_index(axis=1)
    for q in REVERSED:
        items[q] = 5 - items[q]
    if items.isna().any().any():
        raise ValueError("리커트 응답에 결측/미매핑 값이 있습니다.")

    scores = pd.DataFrame({f: items[q].mean(axis=1) for f, q in FACTORS.items()})

    demo = pd.DataFrame({
        "나이": raw["나이"].map(AGE),
        "직급": raw["직급"].str.strip().map(RANK),
        "재직기간": raw[raw.columns[6]].map(tenure_years).map(tenure_code),
        "최종학력": raw[raw.columns[7]].str.strip().map(EDU),
    })
    if demo.isna().any().any():
        raise ValueError(f"인구통계 미매핑 값: {demo[demo.isna().any(axis=1)]}")

    return items, scores, demo
