# -*- coding: utf-8 -*-
"""
TMDB 5000 영화 데이터로 '흥행 여부(매출 >= 예산의 2배)' 예측  (분류)
- 데이터 출처: Kaggle TMDB Movie Metadata (tmdb_5000_movies.csv)
  https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- 코랩 사용법: 왼쪽 파일 아이콘 -> tmdb_5000_movies.csv 업로드 후 셀 단위로 실행
- 실행 확인: 정확도 약 0.63 (찍기 기준 0.56), 학습 0.75로 과적합 적음 (2026-11-29 실행)
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

# ───────────── 0. 파일 불러오기 ─────────────
df = pd.read_csv('tmdb_5000_movies.csv')
print(df.shape)                      # (행, 열) 기록 -> PPT '데이터 수집'
print(df.columns.tolist())

# ───────────── 1. 전처리 ─────────────
# ① 열 선택 (개봉 전에 알 수 있는 정보 + 정답 재료 revenue)
df = df[['budget', 'revenue', 'runtime', 'release_date',
         'original_language', 'genres', 'status']]
print(df.shape)

# ② 중복 확인 (이 파일엔 id가 있으나 열 선택에서 뺐으므로 전체 행 기준)
print(df.duplicated().sum())

# ③ 결측치 확인
print(df.isnull().sum())
df = df.dropna(subset=['runtime', 'release_date'])      # 빈 행 삭제
print(df.shape)

# ④ 0값 처리: 예산·매출이 0이면 '기록 없음'이므로 삭제
#    (0을 그대로 두면 '예산 0원 영화'로 오해해서 학습이 왜곡됨)
print((df['budget'] == 0).sum(), (df['revenue'] == 0).sum())
df = df[(df['budget'] > 0) & (df['revenue'] > 0)]
print(df.shape)

# ⑤ 개봉 상태: 개봉한 영화만
df = df[df['status'] == 'Released'].drop(columns=['status'])
print(df.shape)

# ⑥ 정답 만들기: 매출이 예산의 2배 이상이면 흥행(1)
#    (매출>=예산 기준은 76%가 흥행이라 '다 흥행'으로 찍어도 0.76 -> 2배 기준으로 변경)
df['흥행'] = (df['revenue'] >= 2 * df['budget']).astype(int)
print(df['흥행'].value_counts().to_dict())
print(df['흥행'].mean())            # 찍기 기준(흥행 비율)

# ⑦ 날짜 -> 연도·월
df['release_date'] = pd.to_datetime(df['release_date'])
df['개봉연도'] = df['release_date'].dt.year
df['개봉월'] = df['release_date'].dt.month

# ⑧ 장르(JSON 문자열) -> 장르별 0/1 열
def get_genres(s):
    return [g['name'] for g in json.loads(s)]
df['genres'] = df['genres'].apply(get_genres)
all_genres = sorted({g for gs in df['genres'] for g in gs})
for g in all_genres:
    df['장르_' + g] = df['genres'].apply(lambda gs: int(g in gs))

# ⑨ 언어: 영어 여부
df['영어'] = (df['original_language'] == 'en').astype(int)

# ⑩ 정답 재료·불필요 열 삭제 (revenue는 정답 재료라 입력에서 반드시 제거)
df = df.drop(columns=['revenue', 'release_date', 'genres', 'original_language'])
df = df.rename(columns={'budget': '예산', 'runtime': '상영시간'})
print(df.shape, df.isnull().sum().sum())

# ───────────── 2. 나누기 + 스케일링 ─────────────
X = df.drop(columns=['흥행'])
y = df['흥행']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print(X_train.shape, X_test.shape)

# ───────────── 3. 랜덤포레스트 (주 모델) ─────────────
rf = RandomForestClassifier(n_estimators=100, max_depth=8,
                            class_weight='balanced', random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# ───────────── 4. 평가 ─────────────
print(confusion_matrix(y_test, y_pred))
print('정확도', accuracy_score(y_test, y_pred))
print('정밀도', precision_score(y_test, y_pred))
print('재현율', recall_score(y_test, y_pred))
print('F1', f1_score(y_test, y_pred))
print('학습 정확도', rf.score(X_train, y_train))   # 평가 정확도와 비교 -> 과적합
print('찍기 기준', y_test.mean())                  # 흥행만 외쳐도 나오는 정확도

# ───────────── 5. 중요 변수 ─────────────
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.head(10))
imp.head(10).sort_values().plot.barh()
plt.title('변수 중요도 TOP10')
plt.show()

# ───────────── 6. (비교용) 로지스틱회귀 ─────────────
sc = StandardScaler()
Xtr = sc.fit_transform(X_train)     # 학습용으로 기준 만들기
Xte = sc.transform(X_test)          # 평가용은 같은 기준 적용
lr = LogisticRegression(max_iter=1000)
lr.fit(Xtr, y_train)
print('로지스틱 정확도', lr.score(Xte, y_test))
