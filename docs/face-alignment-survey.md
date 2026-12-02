# 브라우저 얼굴 검출·정렬 라이브러리 조사 (초안)

상태: 결정됨(2026-12-02, `docs/model-plan.md` 6-4). 결정은 기획 담당자(AI + 디자인 + 기획)가 하고, 프론트엔드 담당자는 서비스 구현과 테스트를 맡는다.

## 목표

사용자 사진에서 얼굴 하나를 브라우저 안에서 검출하고, 학습 데이터와 같은 방식으로 정렬한다. 그래야 모델 입력이 학습 분포와 맞는다.

학습 데이터는 UTKFace 정렬본 미러(200×200)다. 이 정렬은 흔히 Dlib 기반이라고 설명된다. **다만 정확한 정렬 방식(기준 랜드마크, 목표 위치, 여백)은 원 출처에서 아직 확인하지 못했다.** 브라우저 정렬 방식을 확정하기 전에 반드시 확인해야 한다.

## 후보

| | MediaPipe Face Landmarker | @vladmandic/human | face-api.js (원본) | @vladmandic/face-api |
|---|---|---|---|---|
| npm 패키지 | `@mediapipe/tasks-vision` | `@vladmandic/human` | `face-api.js` | `@vladmandic/face-api` |
| 코드 라이선스 (npm) | Apache-2.0 | MIT | MIT | MIT |
| 모델 라이선스 | 제3자 포트 기준 Apache-2.0, 공식 모델 카드 미확인 | 여러 출처의 모델을 묶음, 모델별 미확인 | 미확인 | 미확인 |
| 최신 npm 릴리스 | 1.2.3 (2026-11-11) | 3.3.6 (2025-08-26) | 0.22.2 (2020-03-22) | 1.7.15 (2025-02-05) |
| 저장소 상태 | 활발 | 활발 (마지막 푸시 2025-12) | 2020년 이후 릴리스 없음 | 보관(archived) |
| 랜드마크 | 478점 (3D 메시) | 얼굴 메시 (기본 검출기는 BlazeFace) | 68점 (Dlib 방식) | 68점 (Dlib 방식) |
| npm 압축 해제 크기 | 약 31 MB | 약 44 MB | 약 4.9 MB | 약 24 MB |
| 백엔드 | WASM + GPU 델리게이트 | TF.js (WebGL, WASM, WebGPU 표기) | TF.js (구버전) | TF.js |

크기는 npm 압축 해제 크기이며, 페이지가 실제로 내려받는 용량이 아니다. 실제 다운로드 크기는 따로 측정해야 한다.

## 평가

- **face-api.js / @vladmandic/face-api:** Dlib 방식 68점을 주는 유일한 후보라 Dlib 정렬과 맞추기 쉽다. 하지만 원본은 2020년 이후 릴리스가 없고 포크는 보관 상태다. 장기 의존성으로는 권하지 않는다.
- **@vladmandic/human:** 관리는 활발하지만 검출과 랜드마크만 필요한데 신체, 손, 감정 등까지 포함한 큰 통합 라이브러리다. ONNX Runtime Web 옆에 TF.js가 추가되어 ML 런타임 두 개를 배포하게 된다.
- **MediaPipe Face Landmarker:** 관리가 활발하고 코드는 Apache-2.0이며 TF.js가 필요 없다. 478점은 Dlib 68점과 다르므로 양쪽에 공통으로 있는 점(눈 중심, 입꼬리, 코끝)으로 정렬해야 한다. 메시 인덱스와 이 점들의 대응은 직접 작성하고 검증해야 한다.

## 추천 (검토 대기)

MediaPipe Face Landmarker를 쓰고, 눈 중심과 입꼬리로 유사 변환(similarity transform)해 정렬한다.

채택 전 확인할 것:

1. 원 출처에서 UTKFace 정렬본의 크롭 방식을 확인한다. (원 출처에 없음. 아래 측정으로 대체)
2. Google 공식 모델 카드에서 Face Landmarker 모델 라이선스를 확인한다.
3. 벤치마크 기기에서 실제 다운로드 크기와 검출 시간을 측정한다.
4. 정렬 일치도를 확인한다. UTKFace in-the-wild 이미지 표본을 브라우저 파이프라인으로 정렬하고 정렬본 미러와 비교한다(예: 평균 랜드마크 오차). 표본은 고정 시드로 뽑는다.

## 정렬본 랜드마크 위치 측정 (2026-12-02)

공식 정렬 방식이 없어 데이터에서 역추정했다. 정렬본(200×200)에서 시드 0으로 1,000장을 뽑아 MediaPipe Face Landmarker(Python `mediapipe==1.2.3`)로 검출했다. 991장 검출, 9장 실패. 스크립트: `eval/landmark_stats.py`.

| 점 (이미지 기준 좌우) | 메시 인덱스 | 평균 x | 평균 y | 표준편차 x | 표준편차 y |
|---|---|---|---|---|---|
| 왼쪽 눈 중심 | 33, 133 평균 | 61.22 | 60.75 | 4.18 | 2.83 |
| 오른쪽 눈 중심 | 362, 263 평균 | 136.31 | 60.53 | 4.13 | 3.05 |
| 코끝 | 1 | 98.10 | 108.04 | 7.24 | 5.45 |
| 입 왼쪽 | 61 | 64.91 | 138.33 | 7.57 | 5.10 |
| 입 오른쪽 | 291 | 132.84 | 138.28 | 7.42 | 5.02 |

- 눈 사이 거리: 평균 75.15 px, 표준편차 5.48
- 두 눈을 잇는 선의 기울기: 평균 -0.18°, 표준편차 2.34°
- 겹쳐 그린 이미지로 점 위치가 눈 중심, 코끝, 입꼬리에 맞는 것을 눈으로 확인했다(8장).

해석: 두 눈 위치가 좁게 모이고 기울기가 거의 0°이므로, 정렬본은 두 눈을 고정 위치로 옮기는 템플릿 정렬로 보인다. 코와 입의 분산이 큰 것은 얼굴 비율 차이로 보인다. 수치에는 MediaPipe 검출 오차도 섞여 있어 원래 Dlib 템플릿 좌표와 같다고 단정할 수 없다.

제안: 브라우저에서는 두 눈 중심을 (61.2, 60.8), (136.3, 60.5)로 옮기는 유사 변환(회전, 균일 크기, 이동)으로 200×200 이미지를 만든다. 128×128로 바로 만들 때는 좌표에 0.64를 곱한다. 위 4번 정렬 일치도 확인으로 검증한다.

새 의존성: `@mediapipe/tasks-vision`을 `1.2.3`으로 정확히 고정해 추가한다(2026-12-02 결정). 프론트엔드 담당자가 제품에 통합한다.

## 미확보

- UTKFace 정렬 방식: 공식 페이지는 "정렬·크롭 이미지와 랜드마크(68점)는 Dlib으로 얻었다"고만 밝힌다. 변환 방식, 출력 크기, 여백, 검출기는 적혀 있지 않다(2026-12-02 확인). 세부 방식은 미확보. 공식 68점 랜드마크 TXT 링크는 404였다. 대신 위 측정으로 역추정했다
- MediaPipe face_landmarker.task 공식 모델 라이선스: 미확보
- @vladmandic/human 내부 모델별 라이선스: 미확보
- 다운로드 크기와 속도: 미측정

## 출처

- UTKFace 공식 페이지: https://susanqq.github.io/UTKFace/

- MediaPipe Face Landmarker 웹 가이드: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/web_js
- MediaPipe Face Landmarker 개요: https://ai.google.dev/mediapipe/solutions/vision/face_landmarker
- Apache-2.0으로 표기된 제3자 포트: https://huggingface.co/py-feat/mp_facemesh_v2
- face-api.js: https://github.com/justadudewhohacks/face-api.js
- @vladmandic/face-api: https://github.com/vladmandic/face-api
- @vladmandic/human: https://github.com/vladmandic/human
- 라이선스, 푸시 날짜, 크기: GitHub REST API와 npm 레지스트리, 2026-12-02 조회
