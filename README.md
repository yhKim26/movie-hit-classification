# 영화 흥행 여부 예측 (랜덤포레스트)

TMDB 영화 데이터로 예산·상영시간·개봉 시기·언어·장르를 보고, 매출이 예산의 2배 이상인 흥행작인지 맞히는 분류 프로젝트입니다. (데이터분석 수업 프로젝트)

## 데이터 출처
- Kaggle **TMDB Movie Metadata** (`tmdb_5000_movies.csv`, 4,803편 × 20열, 원자료: The Movie Database)
- https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- 원본 CSV(`tmdb_5000_movies.csv`, 약 5.7MB)도 이 저장소에 함께 올려 두었습니다. 코드와 같은 폴더에서 실행하세요.

## 분석 요약
| 항목 | 내용 |
|---|---|
| 정답(y) | 흥행 = 매출 ≥ 예산의 2배 → 1 |
| 전처리 | 결측 삭제, 예산·매출 0 삭제, 개봉작만, 날짜 분리, 장르 0/1 변환 (4,803편 → 3,228편) |
| 모델 | RandomForestClassifier (트리 100개, max_depth=8), 비교: LogisticRegression |
| 결과 | 정확도 0.63 (찍기 기준 0.56), 정밀도 0.73, 재현율 0.53, F1 0.61 |

## 파일
- `tmdb_5000_movies.csv` : 분석에 사용한 원본 데이터
- `movie_hit_classification.py` : 전처리 → 학습 → 평가 코드
- `영화흥행예측_프로젝트설명.pptx` : 프로젝트 설명 PPT

## 실행 방법
```
pip install pandas scikit-learn matplotlib
python movie_hit_classification.py
```
