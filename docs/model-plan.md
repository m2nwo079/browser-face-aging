# 모델 계획 (초안)

상태: 초안. 표시된 항목은 팀 확인 전까지 확정이 아니다.

## 1. 제품 범위

| 단계 | 사용자 흐름 | 모델에 넘기는 값 |
|---|---|---|
| MVP | 사진 입력 → 연속 나이 슬라이더 (범위 제한) → 변환 결과와 타임랩스 | 슬라이더의 정수 나이 |
| 선택 | 스킨케어 루틴 입력 → LLM 파싱 → 기댓값 반영 | 미정. 근거 자료 미확보, 별도 검토 필요 |

- 모델은 연속 나이 입력으로 학습한다. 슬라이더 범위는 웹의 `AGE_MIN`, `AGE_MAX` 상수로 제한하고, 모델 지원 범위가 확정되면 맞춘다.
- 연속 타임랩스(CLAUDE.md 핵심 원칙 4)를 MVP에 포함한다.
- 스킨케어 단계에서 서버 LLM을 쓰면 텍스트가 외부로 나간다. 사진은 나가지 않지만 UI에 안내가 필요하고, 유료 API는 사용 전 승인이 필요하다.

## 2. 서비스 나이 범위

- 아직 확정하지 않는다. 웹의 `AGE_MIN = 20`, `AGE_MAX = 69`는 자리표시 값이다.
- 최종 범위는 아래 UTKFace 연령대 분포와 연령대별 평가 결과를 보고 정한다. 와이어프레임의 연령대 버튼은 범위 결정의 근거가 아니다.

### UTKFace 연령대별 표본 수 (정렬본 미러, 2026-12-02 집계)

파일명의 `나이_성별_인종` 필드 기준. 필드를 읽을 수 없는 파일 3장은 제외했다.

| 연령대 | White | Black | Asian | Indian | Others | 합계 |
|---|---|---|---|---|---|---|
| 20대 | 1,986 | 1,858 | 1,329 | 1,499 | 672 | 7,344 |
| 30대 | 1,749 | 1,258 | 527 | 722 | 280 | 4,536 |
| 40대 | 1,115 | 422 | 157 | 431 | 120 | 2,245 |
| 50대 | 1,368 | 307 | 115 | 452 | 57 | 2,299 |
| 60대 | 850 | 199 | 95 | 160 | 12 | 1,316 |
| 70대 | 478 | 88 | 84 | 47 | 2 | 699 |
| 80대 | 372 | 41 | 66 | 21 | 4 | 504 |

- 70대 이상은 전체 표본이 1,000장 미만이고, 비백인 인종은 연령대당 100장 미만인 칸이 많다.
- 40대 이상 Asian은 연령대당 66~157장이다.
- 80대는 정규화 범위(20~89)에 포함하지만 train 표본이 404장뿐이라 80대 품질은 약할 것으로 예상한다. 연령대별 평가로 확인한다.

## 2-1. 데이터 출처

| 버전 | 출처 | 상태 |
|---|---|---|
| In-the-wild (part1~3) | [UTKFace 공식 페이지](https://susanqq.github.io/UTKFace) | 받았으나 2026-12-02 기준 로컬 `data/utkface/`에 없음 |
| Aligned & Cropped | 공식 페이지 링크 | 404, 받을 수 없음 |
| Aligned & Cropped (미러) | [py97/UTKFace-Cropped](https://huggingface.co/datasets/py97/UTKFace-Cropped?library=datasets) | 확보. 로컬 `data/utkface-cropped/`, 200×200, 23,705장. `UTKFace.tar.gz` SHA-256 `2c0655397b498e81b82d685ee74bee8c2e4364a5897caf3afec6ea48929024a7`. 공식 정렬본과 같은 파일인지는 검증 불가 |

미러는 Hugging Face `datasets` 라이브러리로 불러올 수 있다.

```python
from datasets import load_dataset

ds = load_dataset("py97/UTKFace-Cropped")
```

- 현재 결정: 미러의 정렬본(200×200)으로 학습한다. 128×128로 리사이즈해 쓴다.
- 정렬본은 Dlib 기준으로 정렬되어 있다. 브라우저의 검출·정렬은 이 정렬 기준(얼굴 위치, 크기, 여백)에 맞춰야 학습 입력과 서비스 입력의 분포가 맞는다. 방식은 6-4에서 결정했고, 프론트엔드 담당자가 제품에 구현한다.
- in-the-wild 원본은 정렬 기준 비교와 보조 검증용으로 남겨 둔다.
- 미러의 표시 라이선스(MIT)와 관계없이 원 출처의 비상업적 연구용 조건을 따른다. 미러는 `datasets` 라이브러리 없이 `UTKFace.tar.gz`를 직접 내려받았다.

## 3. 나이 정규화 공식 (확정, 2026-12-02)

```
age_norm = (clamp(age, 20, 89) - 54.5) / 34.5
```

- 20세 → -1, 54.5세 → 0, 89세 → 1. 범위 밖 나이는 경계값으로 자른다.
- 구현은 `ml/age.py` 한 곳에만 둔다. 웹은 `web/config.js`의 `normalizeAge`가 같은 공식을 쓴다.
- DEX 나이 손실은 목표 나이를 `denormalize`로 실제 나이로 되돌린 뒤 DEX 예측과 비교한다. 정규화 값과 직접 비교하지 않는다.
- 계약 입력은 단일 선형 스칼라로 유지한다. 더 풍부한 나이 표현(작은 MLP, sinusoidal embedding 등)은 모델 내부에 둔다.

## 4. 학습 손실용 모델과 평가용 모델

CLAUDE.md 규칙에 따라 두 목록은 서로 겹치지 않는다. 이 모델들은 학습과 평가에만 쓰며 브라우저로 배포하지 않는다.

| 용도 | 학습 손실 | 평가 |
|---|---|---|
| 나이 | 자체 나이 회귀 모델 (UTKFace train 분할로만 학습, 4-3절) | MiVOLO volo_d1 얼굴 전용, IMDB-cleaned 학습본 (4-6절 수용 기준을 통과하면 채택) |
| 신원 | FaceNet (facenet-pytorch, VGGFace2 가중치) (제안) | ArcFace (InsightFace) (제안) |

- 평가 모델은 UTKFace로 학습되지 않아야 한다. 이 규칙은 필수다.
- DEX는 학습 손실 후보에서 뺐다(2026-12-02). DEX(IMDB-WIKI 학습)와 평가 모델 MiVOLO IMDB-cleaned(IMDB-WIKI 정제본 학습)가 같은 데이터에서 온 편향을 공유하면, 학습이 평가 모델의 오류 방향으로 맞춰져 점수가 부풀 수 있다. 이 위험은 학습 쪽 모델을 바꿔 해소한다.

### 4-1. 라이선스 조사 결과

| 모델 | 코드 | 가중치 | 근거 |
|---|---|---|---|
| DEX (사용 안 함) | 해당 없음 (Caffe 모델 배포) | 별도 라이선스 파일 없음. IMDB-WIKI가 학술 연구 전용이므로 가중치도 같은 조건으로 간주 | [IMDB-WIKI 프로젝트 페이지](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/) |
| FaceNet (facenet-pytorch) | MIT | MIT로 표시됨. 단, 학습 데이터 VGGFace2의 이용 조건은 미확보 | [PyPI](https://pypi.org/project/facenet-pytorch/2.5.3), [Hugging Face 카드](https://huggingface.co/py-feat/facenet) |
| ArcFace (InsightFace) | MIT | 비상업적 연구 전용 | [InsightFace model zoo](https://github.com/deepinsight/insightface/blob/e68b8b076fb11e9f75c87244d234385f0f318181/model_zoo/README.md) |
| MiVOLO volo_d1 IMDB-cleaned | Apache-2.0 (저장소 LICENSE, 2026-12-02 확인) | 가중치 자체의 조건 표기 없음 (미확인). 학습 이미지는 IMDB-WIKI이며 학술 연구 전용. IMDB-clean 주석은 MIT | [MiVOLO GitHub](https://github.com/WildChlamydia/MiVOLO), [imdb-clean](https://github.com/yiminglin-ai/imdb-clean) |

- MiVOLO README의 라이선스 링크는 404다. IMDB-cleaned 체크포인트는 Google Drive 링크로 배포되며 별도 이용 조건이 적혀 있지 않다.
- imdb-clean 저장소: "We only provide new annotations under MIT licence. The images are from the IMDB-WIKI dataset. We do not own any of these images."
- 따라서 이 가중치는 IMDB-WIKI의 학술 연구 전용 조건을 따르는 것으로 간주한다. 비상업 개인 프로젝트이고 평가에만 쓰며 배포하지 않으므로 현재 용도와 맞는 것으로 보이나, 가중치 조건 자체는 미확인이다.
- VGGFace2: 공식 페이지와 ox-vgg/vgg_face2 저장소에 라이선스나 이용 조건이 없고, 다운로드도 중단되었다(2026-12-02 확인). 이용 조건은 미확보다.

### 4-2. MiVOLO 체크포인트 검토 (2026-12-02)

모든 체크포인트를 "UTKFace로 학습되지 않음"과 "학습 손실 모델과 데이터 출처 분리" 기준으로 검토했다.

| 체크포인트 | 입력 | 학습 데이터 | 판정 |
|---|---|---|---|
| volo_d1 / mivolo_d1 UTKFace 학습본 | 얼굴 전용 | UTKFace | 탈락. 평가 금지 대상 |
| mivolo_d1 Lagenda 학습본 (MAE 3.99) | 얼굴+몸 | LAGENDA trainset (비공개, 약 50만 장) | 탈락. 논문은 "mostly from our production"이라고만 하고 나머지 출처를 밝히지 않아 UTKFace 미포함을 확인할 수 없다. 또한 README에 체크포인트 링크가 아니라 데모 링크만 있어 공개 가중치가 아닌 것으로 보인다(논문 표의 공개 표시는 HTML 변환본 기준, PDF로 재확인 필요) |
| mivolo_v2 (Hugging Face, `cc-by-nc-4.0`) | 얼굴+몸, 얼굴만 입력 가능 | "proprietary and open-source datasets", 확장 데이터에 LAION-5B | 탈락. UTKFace 포함 여부를 확인할 수 없다 |
| volo_d1 IMDB-cleaned 학습본 (MAE 4.29) | 얼굴 전용 | IMDB-cleaned (IMDB-WIKI 정제본) | 후보. 4-6절 수용 기준을 통과하면 채택. UTKFace 학습 없음. DEX와의 출처 겹침은 학습 손실 모델을 DEX에서 자체 회귀 모델로 바꿔 해소 |

- 근거: [MiVOLO 논문 2307.04616 v2](https://arxiv.org/html/2307.04616v2) §3.6.3, §5.2, §5.4, §7, [후속 논문 2403.02302](https://arxiv.org/html/2403.02302) §3.2, [mivolo_v2 카드](https://huggingface.co/iitolstykh/mivolo_v2)
- 설치 계획(아직 설치하지 않음): `timm==0.8.13.dev0`, `mivolo`는 `--no-deps`로 커밋 해시 고정. ultralytics는 설치하지 않는다. 원 저장소의 Predictor 경로(`structures.py`, `mi_volo.py`)는 ultralytics를 import하므로 쓰지 않고, 모델 정의(`mivolo_model.py`, `create_timm_model.py`, `cross_bottleneck_attn.py`)만 import한다. 실행 가능 여부는 설치 후 torch 2.15.0에서 한 번 추론으로 먼저 확인한다.

### 4-3. 학습 손실용 나이 회귀 모델 (승인, 2026-12-02)

- 구조: ResNet-18, 128×128 입력, 마지막 층을 스칼라 회귀 출력으로 교체. 약 1,100만 파라미터. torchvision에 있어 새 의존성이 없다.
- 초기화: ImageNet 사전학습 가중치(얼굴 나이 데이터가 아니므로 UTKFace나 IMDB-WIKI와 무관). 가중치 이용 조건은 확인 필요.
- 데이터: `ml/make_split.py` 분할의 train만으로 학습, val로 조기 종료. test는 쓰지 않는다.
- 출력과 손실: 실제 나이(년)를 예측하고 L1 손실. 생성기 손실에 쓸 때는 `ml/age.py`의 `denormalize`로 목표 나이를 실제 나이로 바꿔 비교한다.
- 비용 추정(미측정): train 15,149장, 128px. 학습 시간은 측정하지 않았다. 규칙에 따라 축소판으로 먼저 시간을 재고, 오래 걸리면 Kaggle로 보낸다.
- 생성기 학습 중에는 가중치를 고정(freeze)하고 기울기만 생성기로 흘린다. 생성기는 학습 손실 모델의 약점을 파고들어 그 모델만 속이는 출력을 배울 수 있다. 회귀 모델을 함께 학습시키면 이 문제가 커지므로 고정하며, 같은 이유로 평가 모델은 학습 손실 모델과 분리해 둔다.

### 4-4. 남은 한계

- UTKFace 나이 레이블은 DEX로 추정한 뒤 사람이 검수한 값이다(UTKFace 공식 페이지). 이 레이블로 학습한 자체 회귀 모델도 DEX의 판단을 간접적으로 물려받는다. 학습 손실 모델을 바꿔도 DEX 영향이 완전히 사라지지는 않는다.
- 같은 이유로, UTKFace 레이블과 비교한 평가 수치는 "참 나이 정확도"가 아니라 "UTKFace 레이블과의 일치도"다.
- UTKFace와 IMDB-WIKI의 이미지 중복(4-5절)이 있으면, 평가 모델이 그 이미지를 학습 때 봤을 수 있다.

### 4-5. UTKFace와 IMDB-WIKI 이미지 중복

- UTKFace 공식 페이지는 이미지를 "collected from the Internet"이라고만 밝히고 구체적 출처를 적지 않는다. IMDB-WIKI는 IMDb와 Wikipedia의 유명인 사진이다. 두 데이터가 같은 이미지를 공유하는지 밝힌 자료는 찾지 못했다. 겹침 여부는 미확인이다.
- 실제 확인 방법(제안, 미실행): IMDB-clean이 쓰는 IMDB-WIKI 이미지를 내려받아, 두 데이터셋을 같은 정렬 파이프라인으로 맞춘 뒤 지각 해시(perceptual hash)로 거의 같은 이미지를 찾는다. 해시 후보는 사람이 눈으로 확인한다.
- 비용: IMDB-WIKI 이미지 다운로드 용량은 확인하지 않았다. 새 의존성(지각 해시 라이브러리)이 필요하다.
- 결정: 보류(2026-12-02). 근거는 검증된 사실이 아니라 추론이다. 평가 모델이 채점하는 대상은 생성 이미지이고, 생성 이미지는 원본과 픽셀 수준에서 다르다. 따라서 중복이 있더라도 주로 영향을 받는 것은 원본 이미지로 하는 수용 기준 측정(4-6절)일 것으로 본다.

### 4-6. 평가 나이 모델 수용 기준 (확정, 2026-12-02, 측정 전)

평가 나이 모델을 val 원본 이미지(생성 이미지가 아님)에 돌려, 아래 기준을 넘어야 평가용으로 쓴다. 기준은 측정 전에 확정하고, 결과를 본 뒤 바꾸지 않는다.

측정 절차:

- 실제 채점 조건에 맞춘다. 평가 모델은 128px 생성 이미지를 채점하므로, val 원본(정렬본 그대로, 다시 크롭하지 않음)을 먼저 `ml/data.py`로 128px, [-1, 1]로 줄인 뒤, 생성 이미지에 쓸 것과 똑같은 경로(`eval/age_eval.py`의 `MivoloAge.predict`)로 넣는다.
- 전체 측정 전에 공식 구현과의 일치를 확인했다(2026-12-02, val에서 시드 0으로 8장, 레이블은 보지 않음):
  - 공식 경로(`prepare_classification_images` + `create_model` + 체크포인트의 min/max/avg 나이로 역정규화)와 `MivoloAge`의 예측 나이 최대 차이: 0.115년(CPU, MPS 같음).
  - 차이의 원인은 리사이즈다. 공식 경로는 uint8 이미지를 cv2로 224px 리사이즈하고, 우리 경로는 실수 텐서를 보간한다. 공식 리사이즈 결과를 우리 경로에 넣으면 최대 차이는 0.000004년이다.
  - 입력 크기 224, ImageNet 평균·표준편차 정규화, RGB 순서, 원시 출력의 역정규화가 공식 구현과 같다. 대조 실험으로 BGR을 넣으면 최대 13.1년 달라진다.
  - [-1, 1] 입력 변환 확인: 같은 시드 0 200px 이미지에서, 검증된 [0, 1] 경로와 `MivoloAge.predict`의 [-1, 1] 경로(축소 없음)의 최대 차이는 0.000000년이다.
  - 재현 스크립트: `eval/mivolo_parity.py` (`.venv/bin/python eval/mivolo_parity.py`)
  - 공식 `mivolo/data/misc.py`는 scipy를 import하지만 비교에 쓴 함수는 scipy를 쓰지 않아, 비교 스크립트에서만 scipy를 빈 모듈로 대체했다.
- 평가 전용 의존성은 `eval/requirements.txt`에 고정한다.

| 기준 | 값 (제안) | 근거 |
|---|---|---|
| 전체 MAE | 7.0년 이하 | MiVOLO IMDB-cleaned 학습본의 자체 테스트 MAE는 4.29년이다(README). UTKFace는 다른 도메인이라 약 1.5배 여유를 둔다. 또한 기준 레이블 자체가 DEX 추정값이므로, 측정되는 MAE에는 평가 모델의 오차뿐 아니라 레이블의 오차도 섞여 있다 |
| 연령대별 부호 있는 평균 오차(편향) | 판정 가능한 모든 연령대(20대~80대)에서 절댓값 5.0년 이하 | 나이 추정기는 고령 얼굴을 낮게 추정하는 경향이 있다고 알려져 있다. 편향이 반 연령대(5년)를 넘으면, 잘 늙힌 결과도 목표 연령대보다 어리게 판정되어 부당하게 감점된다 |
| 연령대별 MAE | 보고만 함 (기준 없음) | 표본 수가 연령대마다 크게 달라 기준을 두지 않고 함께 보고한다 |

- 연령대별 최소 표본 수: 30장. 연령대의 val 표본이 30장 미만이면 합격·불합격 대신 "판정 불가"로 보고한다.
  - 현재 val 연령대별 표본 수: 20대 735, 30대 454, 40대 225, 50대 231, 60대 132, 70대 70, 80대 50 (`ml/make_split.py`, 시드 0). 현재는 모든 연령대가 30장 이상이다.
  - 근거: 오차의 표준편차를 약 7년으로 가정하면(측정값 아님) 30장일 때 평균 오차의 표준오차는 약 1.3년으로, 기준 5.0년보다 충분히 작다.
  - 수용 기준을 측정할 때 오차의 실제 표준편차(전체와 연령대별)를 가정값 7년 옆에 함께 기록한다.
- 불합격 처리 규칙(측정 전 확정):
  - 전체 MAE 기준을 넘으면 이 평가 모델은 채택하지 않는다.
    - 모든 보고서에서 나이 정확도를 "미측정"으로 보고한다.
    - 평가 모델 탐색을 다시 연다(다른 나이 모델, 또는 UTKFace와 겹치지 않는 데이터로 자체 평가 모델 학습).
    - 기준값은 절대 완화하지 않는다.
  - 표본이 충분한 연령대가 편향 기준을 넘으면, MiVOLO는 유지하고 그 연령대의 나이 결과를 모든 보고서에 "낮은 신뢰도"로 표시한다.
  - 결과를 본 뒤 새 평가 모델을 찾거나 기준값을 바꾸지 않는다.
- 결과 보고에는 "UTKFace 레이블과의 일치도이며 참 나이 정확도가 아니다"를 함께 적는다.
- 인종별로도 나눠 보고한다(CLAUDE.md 원칙 3). 인종별 기준은 표본이 작은 칸이 많아 두지 않는다.

#### 4-6-1. 수용 측정 결과 (2026-12-02, val, 측정 전 커밋 `70954f3`)

`.venv/bin/python eval/age_eval.py` 출력 그대로:

```
MiVOLO volo_d1 IMDB-cleaned, face-only, on val originals downscaled to 128px (generated-image path)
NOTE: labels are DEX estimates checked by humans -> agreement with UTKFace labels, not true age accuracy

overall  n 1897  MAE 5.69  bias -0.20  SD 7.61 (assumed 7.0)
overall MAE <= 7.0: PASS

decade      n    MAE    bias     SD  bias |.| <= 5.0
20s       735   4.65   +2.64   5.83  PASS
30s       454   5.16   +0.90   6.59  PASS
40s       225   6.57   -1.64   8.13  PASS
50s       231   6.07   -3.54   6.88  PASS
60s       132   7.22   -4.15   8.88  PASS
70s        70   9.45   -6.71   8.92  FAIL -> low confidence
80s        50  10.50  -10.49   8.30  FAIL -> low confidence

race        n    MAE    bias     SD  (reported only, no criterion)
White     793   6.15   -0.31   8.13
Black     418   5.51   -1.02   7.60
Asian     239   5.10   +0.70   6.65
Indian    333   5.48   +0.03   7.13
Others    114   4.94   +1.02   6.72

RESULT: evaluator adopted.
Low-confidence decades in every report: 70s, 80s
```

- 상태: MiVOLO volo_d1 IMDB-cleaned 얼굴 전용을 평가 나이 모델로 채택한다. 이 결과는 "UTKFace 레이블과의 일치도"이며 참 나이 정확도가 아니다.
- 낮은 신뢰도 연령대: 70대, 80대. 모든 보고서에서 이 연령대의 나이 결과를 "낮은 신뢰도"로 표시한다.
- 60대 편향(-4.15년)은 기준(절댓값 5.0년)을 통과했지만 기준에 가깝다. 상태는 바꾸지 않는다(합격 유지).
- 편향 양상: 젊은 얼굴은 많게(20대 +2.64), 나이 든 얼굴은 적게(80대 -10.49) 추정하며, 나이가 많을수록 과소추정이 커진다. 따라서 80대로 잘 늙힌 얼굴도 대략 70대로 읽힐 수 있다. 생성 결과의 "목표 나이 대비 예측 나이" 차이를 해석할 때 이 압축을 고려해야 한다.
- 인종별 MAE는 각 인종 그룹의 연령 분포와 섞여 있다. 오차가 나이에 따라 커지므로, 고령 표본 비율이 높은 그룹(예: White)은 MAE가 커 보일 수 있다. 인종 × 연령대 분석 없이 인종별 수치를 "평가 모델의 인종 편향"으로 읽으면 안 된다.
- 표준편차: 측정 전체 7.61년, 가정값 7.0년. 측정값으로 다시 계산해도 최소 표본 규칙은 유지된다. 30장일 때 평균 오차의 표준오차는 7.61/√30 ≈ 1.39년이고, 연령대별 최대 표준편차(70대 8.92년)를 써도 8.92/√30 ≈ 1.63년으로 기준 5.0년보다 충분히 작다.

#### 4-6-2. 제안: 압축에 강한 생성기 지표 (구현, 4-6-3)

- 지표: 이미지마다 타임랩스 프레임의 목표 나이와 평가 모델 예측 나이 사이의 순위 상관(Spearman ρ)을 구한다. 연령대 × 인종별로 ρ의 중앙값과, ρ가 일정 값 이하인 이미지 비율을 보고한다.
- 이유: 평가 모델이 고령을 낮게 읽어도, 목표 나이가 올라갈 때 예측 나이도 올라가기만 하면 ρ는 1에 가깝다. 절대 나이 오차와 달리 단조 증가 여부만 보므로, 이 압축의 영향을 덜 받는다.
- 정지 출력 모델에서의 동작: 모든 프레임이 같으면 예측 나이도 모두 같아 순위가 전부 동점이 되고, 분산이 0이라 ρ를 정의할 수 없다. 이 경우 ρ를 0이나 1로 채우지 않고 "정의 불가"로 기록하며, 하네스의 static output 표시와 함께 실패로 센다. 거의 정지된 출력이면 예측 나이의 작은 흔들림만 남아 ρ가 0 근처의 우연한 값이 된다. 그래서 ρ는 반드시 첫 프레임과 마지막 프레임 사이의 총변화(total)와 함께 읽는다.
- 한계: 순위 상관은 변화의 크기를 보지 않는다. 20세에서 21세로만 늙혀도 단조 증가면 ρ가 1이 된다. 그래서 절대 나이 지표(낮은 신뢰도 표시 포함)와 함께 보고한다.
- 기준 기울기: 수용 측정 데이터(val 실제 얼굴)에서 예측 나이를 레이블 나이에 대해 직선 회귀한 기울기를 평가 모델의 압축 계수로 삼는다. 생성 타임랩스에서는 이미지마다 예측 나이를 목표 나이에 대해 회귀한 기울기를 구하고, 이를 기준 기울기로 나눈 비율을 ρ와 함께 보고한다. ρ는 방향(단조 증가 여부)을, 기울기 비율은 크기(목표만큼 늙혔는지)를 본다. 비율 1은 실제 얼굴의 나이 차이만큼 변했다는 뜻이다.
- 기준 기울기도 UTKFace 레이블(DEX 추정값을 사람이 검수한 값)에 의존한다. 따라서 기울기 비율도 "UTKFace 레이블 기준"의 크기다.
- 모델끼리 비교할 때는 프레임 수를 고정한다. 프레임이 적으면 ρ의 잡음이 크다.

#### 4-6-3. 구현 (2026-12-03, `eval/harness.py`, 생성기 측정 전)

- ρ: 이미지마다 프레임의 목표 나이와 MiVOLO 예측 나이의 Spearman ρ. 동점은 평균 순위로 처리한다(scipy가 없어 numpy로 구현하고 자체 검사를 넣었다). 예측이 모두 같으면 ρ는 정의 불가(nan)다. 정의 불가는 static output 표시와 함께 실패(`fail`)로 센다.
- 기울기 비율: 이미지마다 예측 나이를 목표 나이에 직선 회귀한 기울기를 기준 기울기로 나눈다.
- 기준 기울기: `eval/results/mivolo_acceptance_val.csv`(4-6-1의 val 원본 1,897장)에서 예측 나이를 레이블 나이에 회귀한 기울기다. 값은 **0.7945**(절편 7.821)이고, 하네스가 실행할 때마다 이 CSV에서 다시 계산해 출력한다. 실제 얼굴의 나이가 10년 다르면 예측은 평균 약 7.9년 다르다는 뜻이며, 4-6-1의 고령 과소추정과 맞는 크기다.
- 출력: 연령대 × 인종 칸별, 인종별, 전체로 n, ρ 중앙값, ρ ≤ 0.5 비율, 정의 불가 수, 실패 수, 기울기 비율 중앙값을 출력한다. 이미지별 값은 `eval/results/<모델>_<분할>_per_image.csv`에 저장한다.
- 표시: 연령대 낮은 신뢰도(70대, 80대, 4-6-1)와 정렬 낮은 신뢰도 칸(60대 Others, 70대 Black, 80대 Asian, 80대 Black, 6-6-5)을 해당 칸에 붙인다. 인종별 표에서 Asian 행을 주 사용자 집단으로 표시한다(6-6-6).
- 절대 나이 오차는 4-6-4에서 구현했다.
- smoke 체크포인트(`ml/outputs/cgan/smoke.pt`를 내보낸 `ml/outputs/onnx/cgan.onnx`)에서 `--limit 1`과 `--limit 2`로 실행해 끝까지 도는 것만 확인했다. 값은 해석하지 않는다.

확정한 값 (2026-12-03, 기획 담당자 승인, 생성기 측정 전):

| 값 | 확정 값 | 근거 |
|---|---|---|
| 모델 비교용 프레임 수 `COMPARE_FRAMES` | 15 (20~89세, 약 4.9년 간격) | 하네스의 기존 기본값이다. 프레임이 15개면 우연히 생기는 ρ의 표준편차가 약 1/√14 ≈ 0.27이다. 다른 프레임 수로 돌리면 출력에 "NOT comparable"이 붙는다 |
| 칸·인종 요약의 최소 표본 수 `MIN_N` | 10 | 이보다 작으면 n만 출력하고 요약하지 않는다(6-6-6 규칙). val의 70대·80대 비백인 칸과 50대·60대 Others는 10장 미만이라 칸 단위로는 요약되지 않고, 인종별 행에만 들어간다 |
| ρ 하한 보고값 `RHO_LOW` | 0.5 | 4-6-2에 "일정 값"으로만 적혀 있었다. 판정 기준이 아니라 보고값이다 |

#### 4-6-4. 절대 나이 오차 (2026-12-03, `eval/harness.py`, 생성기 측정 전)

- 정의: 프레임마다 오차 = MiVOLO 예측 나이 − 목표 나이. 이미지마다 모든 프레임에 대한 MAE와 부호 있는 평균(bias)을 구한다. 이 값은 UTKFace 레이블과의 일치도이며 참 나이 정확도가 아니다.
- ρ, 기울기 비율과 함께 읽는다(4-6-2). ρ와 기울기 비율은 방향과 크기를, 절대 오차는 목표 나이에 실제로 도달했는지를 본다.
- 보고(최소 표본 수 10 미만이면 n만 출력):
  - 입력 칸(입력 얼굴의 연령대 × 인종)별 MAE와 bias. 정렬 low confidence 4칸(6-6-5)과 입력 연령대 70·80대 표시를 붙인다.
  - 목표 나이 연령대별 MAE와 bias. 목표가 70·80대인 프레임에 평가 모델의 low confidence(4-6-1)를 표시한다. 평가 모델은 실제 70·80대 얼굴을 각각 6.71년, 10.49년 낮게 읽었다(4-6-1). 따라서 늙힌 얼굴에서 생기는 음의 bias에는 평가 모델 몫이 섞인다.
  - 인종별 MAE와 bias. Asian 행을 따로 표시한다(6-6-6).
- 프레임별 값(목표 나이, 예측 나이)은 `eval/results/<모델>_<분할>_per_frame.csv`에 저장한다.
- smoke 체크포인트로 `--limit 2` 실행이 끝까지 도는 것만 확인했다. 값은 해석하지 않는다.
- 평가 모델 기대치 대비 열(선택, 보고만, 2026-12-03 추가): 목표 연령대 표에 `eval_bias`(그 연령대 실제 val 얼굴에서 평가 모델의 bias, 4-6-1 수용 측정 CSV에서 계산, 괄호 안은 얼굴 수)와 `bias − eval_bias`를 붙인다. 평가 모델이 고령 얼굴을 낮게 읽는 몫을 생성기 오차와 가르려는 것이다. 다만 실제 얼굴에서의 bias가 생성 얼굴에도 그대로 적용된다는 것은 가정이다(미확인). 계산한 `eval_bias`는 4-6-1 기록값과 같다(20대 +2.64 … 80대 −10.49). 이 열의 smoke 실행은 오류 없이 끝나는 것만 확인했고, 생성기 값은 보지 않았다.

### 4-7. 신원 평가 모델 ArcFace (InsightFace) 의존성 조사 (2026-12-03, 설치 전)

출처: [PyPI insightface](https://pypi.org/project/insightface/), [model_zoo README](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md), [python-package docs/model_zoo.md](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md), [WebFace260M 논문 2103.04098](https://arxiv.org/abs/2103.04098).

- 패키지: `insightface` 최신 2.1(2026-10-03). 순수 파이썬 휠(`py3-none-any`)이라 빌드는 필요 없다. 필수 의존성은 numpy, onnx>=1.13, onnxruntime, opencv-python, tqdm, requests, scipy, scikit-image다.
  - 현재 `.venv`에 없는 것: opencv-python, scipy, scikit-image, requests.
  - opencv-python은 이미 설치된 opencv-contrib-python 5.1.0.95(MediaPipe 정렬 검사용)와 같은 `cv2` 모듈을 설치한다. OpenCV 패키지는 한 환경에 하나만 두게 되어 있어 충돌한다.
- 라이선스: 라이브러리 코드는 MIT다. 사전학습 모델은 "non-commercial research only"이며, 자동 다운로드와 수동 다운로드 모두 해당된다. 비상업 프로젝트이고 평가에만 쓰며 배포하지 않으므로 현재 용도와 맞는다.
- 모델 팩: 기본 팩 buffalo_l은 검출 SCRFD-10GF, 인식 ResNet50@WebFace600K로 구성되며 326MB다. antelopev2는 인식 ResNet100@Glint360K다. 팩은 GitHub `model-zoo` 릴리스나 Google Drive에서 받는다.
- 인종별 정확도(model_zoo README, buffalo_l, MR-ALL 계열): African 90.29, Caucasian 94.70, South Asian 93.16, East Asian 74.96. **East Asian이 가장 낮다.** 주 사용자가 한국인이므로, 신원 보존 점수를 인종 사이에서 비교할 때 평가 모델 자체의 차이가 섞인다. 인종별 보고에 이 점을 함께 적어야 한다.
- 학습 데이터 WebFace600K는 WebFace260M에서 나왔다. 논문에 따르면 이름 목록은 MS1M(Freebase 기반)과 IMDB의 유명인 이름이고, 이미지는 Google 이미지 검색으로 받았다.
  - UTKFace는 읽은 부분에서 언급되지 않았다(본문 약 절반은 요약만 확인). 따라서 UTKFace 미포함은 미확인이다.
  - 학습 손실용 신원 모델(FaceNet, VGGFace2)도 웹에서 모은 유명인 얼굴이라, 두 모델의 데이터 출처가 겹칠 수 있다(미확인). 4절에서 DEX를 뺀 것과 같은 종류의 위험이다.
  - 데이터셋 이용 조건 원문은 확보하지 못했다(미확보).
- 인식 모델의 입력 규격(112×112, 5점 정렬 템플릿, 정규화 값)은 읽은 문서에 적혀 있지 않다. 패키지 소스로 확인해야 한다(미확인).

결정과 규칙 (2026-12-03, 기획 담당자, 설치 전 기록):
- ArcFace는 신원 평가 모델 후보로 남는다.
- 신원 점수 비교 규칙: 모델 사이 비교는 같은 인종 안에서만 한다. 인종 사이에서는 비교하지 않는다. buffalo_l이 East Asian에서 정확도가 크게 낮다고 보고하기 때문이다.
- 설치 방식: B. 인식 ONNX를 기존 onnxruntime으로 실행하고 정렬과 정규화는 직접 구현한다. 공식 구현과의 일치 확인에는 프로젝트 밖의 임시 가상환경에만 insightface를 설치한다. 결과를 비교하고 기록하며, insightface는 어떤 requirements 파일에도 넣지 않는다.

제안: 인종별 다른 사람 유사도 기준선 (impostor baseline, 측정 전, 승인 전)
- 목적: 인종마다 신원 점수를 읽을 바닥값을 둔다. 같은 인종·연령대의 다른 사람끼리도 이 정도 유사도는 나온다는 기준이다.
- 데이터: UTKFace val 원본. 생성기 입력과 같은 128px 경로로 넣고, 신원 점수와 같은 ArcFace 경로(정렬, 정규화, ONNX)로 임베딩을 만든다.
- 쌍: 연령대 × 인종 칸 안의 서로 다른 이미지 쌍 전부. 칸의 이미지가 10장 미만이면(최소 표본 수, 6-6-6) n만 보고한다.
- 주의: UTKFace에는 신원 레이블이 없다. "서로 다른 이미지 = 다른 사람"은 가정이다. 같은 사람이 여러 장 있으면 상위 분위수가 올라간다(미확인). 그래서 최댓값과 상위 쌍의 수를 함께 보고한다.
- 보고: 칸별로 이미지 수, 쌍 수, 코사인 유사도의 중앙값, p95, p99, 최댓값. 인종별 합계도 함께 낸다.
- 읽는 법: 생성기의 신원 점수(입력과 프레임의 유사도)는 같은 인종·연령대 칸의 p95, p99와 비교한다. 다른 인종의 기준선과 비교하지 않는다.
- 생성기 출력 같은 지표 정의(어느 프레임을 비교할지 등)는 신원 지표 구현 때 따로 정한다.
- 구현 세부(2026-12-03, 첫 실행 전 고정): "상위 쌍의 수"는 코사인 0.5 이상인 쌍의 수로 정의한다. 보고만 하며, 0.5는 같은 사람으로 판정하는 검증된 기준이 아니다. 인종별로 유사도가 가장 높은 20쌍의 파일 이름을 `eval/results/impostor_baseline/top_pairs.csv`(커밋 제외)에 남겨, 같은 사람인지 사람이 확인할 수 있게 한다. 칸 요약은 검출된 이미지가 10장 이상일 때만 낸다. 인종별 합계는 2장 이상 검출된 모든 칸의 칸 안 쌍을 합친다. 스크립트: `eval/impostor_baseline.py`.

모델 팩 인종별 정확도 비교 (공개 수치, [model_zoo README](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md), 2026-12-03 확인):

| 팩 | 인식 모델 | MR-ALL | African | Caucasian | South Asian | East Asian | 출처의 행 |
|---|---|---|---|---|---|---|---|
| buffalo_l | ResNet50@WebFace600K | 91.25 | 90.29 | 94.70 | 93.16 | 74.96 | 팩 정확도 표 |
| buffalo_m | ResNet50@WebFace600K | buffalo_l과 같음 | | | | | README 주석 "same accuracy with buffalo_l" |
| buffalo_s, buffalo_sc | MBF@WebFace600K | 71.87 | 69.45 | 80.45 | 73.39 | 51.03 | 팩 정확도 표, buffalo_sc는 주석 |
| antelopev2 | ResNet100@Glint360K | 미확인 | | | | | 팩 수치 없음 |
| (참고) R100 Glint360K 행 | | 90.659 | 89.488 | 94.285 | 93.434 | 72.528 | 깊이별 표. antelopev2와 같은 모델인지 미확인 |

- 공개 수치로는 buffalo_l의 East Asian(74.96)이 팩 중 가장 높다. 모든 팩에서 East Asian이 Caucasian보다 약 20포인트 이상 낮다.
- 미확인:
  - MR-ALL과 인종 열의 지표 정의(예: 어떤 FAR에서의 TAR인지)와 벤치마크 이름. README에 정의가 없다.
  - antelopev2의 인종별 수치, 그리고 그 인식 모델이 깊이별 표의 R100 Glint360K 행과 같은 파일인지.
  - 팩 안의 ONNX 파일 이름(README에 없음).
- 이 수치는 데이터셋 인종 레이블별 공개 벤치마크 결과다. 우리 데이터(UTKFace, 128px 생성 이미지)에서의 차이는 impostor 기준선으로 따로 본다.

설치 방식 선택지 (결정: B):

| 방식 | 새 의존성 | 장단점 |
|---|---|---|
| A. `insightface` 패키지 + buffalo_l | opencv-python, scipy, scikit-image, requests | 공식 경로 그대로다. opencv-contrib-python과 충돌하므로 평가용 가상환경을 따로 만들어야 한다 |
| B. buffalo_l의 인식 ONNX(`w600k_r50.onnx`)만 onnxruntime으로 실행 | 없음(onnxruntime 1.22.0 설치됨) | 5점 정렬과 정규화를 직접 구현한다. 공식 구현과의 일치를 MiVOLO처럼 확인해야 하며, 그 확인에는 공식 패키지 소스가 필요하다. 5점은 이미 쓰는 MediaPipe 랜드마크에서 얻을 수 있다 |

#### 4-7-1. 결정과 설계 (2026-12-03, 기획 담당자 결정, 구현 전 기록)

- impostor 기준선 제안(4-7)을 쓰인 그대로 승인한다.
- 모델 팩: buffalo_l. 공개된 인종 열(MR-ALL, African, Caucasian, South Asian, East Asian)이 무엇을 재는지는 출처(model_zoo README)에 정의되어 있지 않다. 수치는 정의가 없는 공개값으로만 인용한다.
- 5점: MediaPipe에서 구하지 않고 팩의 얼굴 검출기 ONNX(SCRFD)를 onnxruntime으로 돌려 얻는다. ArcFace는 이 검출기의 5점으로 112px 정렬을 하므로, 같은 검출기를 써야 공식 구현과 맞출 수 있다.
- 일치 확인: 임시 가상환경은 프로젝트 밖에 둔다. 일치 확인 스크립트와 기록한 결과는 저장소의 `eval/` 아래에 둔다. 얼굴 이미지와 임베딩은 커밋하지 않고 요약 수치만 남긴다. insightface는 어떤 requirements 파일에도 넣지 않는다.

모델 파일 (2026-12-03 다운로드):
- 출처: `https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip`. SHA-256 `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f`는 GitHub 릴리스 API의 다이제스트와 같다.
- 압축 안의 파일: genderage.onnx, 2d106det.onnx, det_10g.onnx, 1k3d68.onnx, w600k_r50.onnx.
- 사용하는 파일(`ml/models/buffalo_l/`, 커밋 제외):
  - `det_10g.onnx` SHA-256 `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`
  - `w600k_r50.onnx` SHA-256 `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43`
- 패키지 소스: `insightface-2.1-py3-none-any.whl`(SHA-256 `dcd58ee79d99d689572477315f3149353afd65a36dc575f597cbb217a7bde399`)을 설치하지 않고 내려받아 읽었다.

입력 규격 (패키지 소스 `model_zoo/scrfd.py`, `model_zoo/arcface_onnx.py`, `utils/face_align.py`, `app/face_analysis.py`에서 확인):
- 입력 이미지: BGR uint8(OpenCV 방식).
- 검출(SCRFD, det_10g): 출력 9개이므로 stride 8, 16, 32, 앵커 2개, 5점 포함.
  - 이미지 비율을 유지한 채 det_size에 맞게 `cv2.resize`(기본 bilinear)하고, 왼쪽 위에 붙여 나머지를 0으로 채운다.
  - `cv2.dnn.blobFromImage`로 (x − 127.5) / 128, BGR → RGB.
  - 점수 0.5 이상만 남기고, 거리 출력에 stride를 곱해 상자와 5점을 복원한다. 점수 순(stable)으로 정렬한 뒤 NMS 0.4를 한다.
- det_size: 2.1은 지정하지 않으면 (128, 128)과 (640, 640) 두 해상도로 검출해 후보를 합친 뒤 NMS를 한다(이전 버전의 기본값은 640 하나). 우리도 이 기본값을 쓴다(`prepare(ctx_id=-1)`, det_size 지정 없음).
  - 확인(2026-12-03, insightface 2.1 휠 소스): `insightface/app/face_analysis.py` 35행 `DEFAULT_DET_SIZES = [(128, 128), (640, 640)]`, 216~219행 `prepare(self, ctx_id=0, det_thresh=0.5, det_size=None)`에서 det_size가 None이면(51행 `_is_auto_det_size`) `list(DEFAULT_DET_SIZES)`를 쓴다. `insightface/model_zoo/scrfd.py` 26행에도 같은 정의가 있다. 검출기는 762행에서 해상도마다 후보를 구하고, 777행에서 합친 뒤 784행에서 NMS를 한다. 단, 564~567행에 따라 입력 크기가 고정된 ONNX는 그 크기 하나만 쓴다. det_10g는 입력 높이·너비가 동적(`[1, 3, ?, ?]`)이므로 두 해상도가 적용된다. 따라서 "2.1 기본값"이라는 기술은 맞다.
  - 바로잡음(2026-12-03, 일치 확인 전): 처음에는 640 하나로 고정하려 했다. 그런데 우리 구현을 일치 확인 표본에 처음 돌려 보니 30장 중 한 장도 검출되지 않았다. 정렬된 128px 얼굴 크롭을 640으로 키우면 얼굴이 화면을 꽉 채워 검출 점수가 0.06 아래에 머물렀다(첫 이미지 기준). 원래 크기 128에서는 0.765였다. 그래서 2.1 기본값으로 바꿨다. 일치 기준(4-7-2)은 바꾸지 않았다. 공식 경로에서도 같은 설정을 쓴다.
- 정렬: 5점을 템플릿 `arcface_dst`((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041))에 유사 변환(skimage `SimilarityTransform.estimate`, Umeyama)으로 맞춘다. `cv2.warpAffine`(bilinear, 바깥 0)으로 112×112를 자른다.
- 인식(w600k_r50): 입력 112×112. 그래프 앞 8개 노드에 Sub·Mul이 없으므로 정규화는 (x − 127.5) / 127.5다. BGR → RGB로 넣고, 출력 512차원 임베딩을 정규화하지 않은 채 돌려준다. 유사도는 코사인이다.
- 얼굴 선택: 여러 얼굴이 검출되면 NMS 순서(점수 높은 순)의 첫 얼굴을 쓴다(`max_num=0`이면 공식 경로도 이 순서를 유지한다).
- 실행: CPU(`ctx_id=-1`, CPUExecutionProvider). 공식 기본 provider 선택은 macOS에서 CoreML을 고를 수 있으므로 쓰지 않는다.

#### 4-7-2. 공식 구현과의 일치 확인 기준 (2026-12-03, Claude 제안, 첫 실행 전 고정)

- 구현: `eval/arcface.py`(onnxruntime만 사용). 일치 확인: `eval/arcface_parity.py`. 결과 요약: `eval/arcface_parity_result.txt`(커밋 대상, 얼굴 이미지와 임베딩은 포함하지 않음).
- 표본: val, 시드 20, 30장. `ml/data.py`의 128px 경로를 BGR uint8로 바꾼 것을 두 경로에 똑같이 넣는다. 생성기 출력은 읽지 않는다. 정렬 검증에 쓴 val 시드 0~5와 겹치지 않는 시드를 골랐다.
- 공식 경로: 프로젝트 밖 임시 가상환경에 insightface 2.1을 설치하고, `FaceAnalysis(name=<buffalo_l 폴더>, allowed_modules=['detection', 'recognition'], providers=['CPUExecutionProvider'])`, `prepare(ctx_id=-1)`(det_size 기본값)로 돌린다. 첫 얼굴의 5점, 검출 점수, 임베딩을 저장한다.
- 합격 기준(모두 만족):
  - 모든 이미지에서 얼굴 검출 여부가 같다.
  - 5점 좌표 최대 차이 ≤ 0.01px.
  - 이미지별 임베딩 코사인(우리, 공식)의 최솟값 ≥ 0.9999.
  - 30장의 쌍별 코사인 유사도(435쌍) 최대 차이 ≤ 0.001.
- 근거: 같은 ONNX 파일과 같은 onnxruntime 버전을 쓰므로, 남는 차이는 유사 변환 추정(skimage 대 numpy)과 OpenCV 빌드 차이뿐이어야 한다. 기준은 그 수준의 수치 오차만 허용하도록 엄격하게 두었다.

#### 4-7-3. 일치 확인 결과 (2026-12-03, 기준 그대로 판정)

판정: **통과.** `eval/arcface.py`(onnxruntime만 사용)는 공식 insightface 2.1과 같은 결과를 낸다.

- 실행: `.venv/bin/python eval/arcface_parity.py --ours`, `<임시 가상환경>/bin/python eval/arcface_parity.py --official --pack <buffalo_l 폴더>`, `.venv/bin/python eval/arcface_parity.py --compare`.
- 임시 가상환경: 프로젝트 밖(Claude 작업용 임시 폴더)에 만들었다. insightface 2.1, onnxruntime 1.22.0, numpy 2.5.5, opencv-python 5.1.0.95, onnx 1.23.2, scikit-image 0.26.0, scipy 1.18.1이며, onnxruntime, numpy, OpenCV 버전은 프로젝트와 같게 맞췄다. insightface는 프로젝트의 어떤 requirements 파일에도 넣지 않았다.
- 공식 경로는 buffalo_l 팩 전체를 임시 폴더에 풀어 폴더 경로로 읽었다(다운로드 없음). 우리 경로는 `ml/models/buffalo_l/`의 두 파일만 쓴다.
- 공식 실행 중 scikit-image 0.26의 경고가 나왔다: `SimilarityTransform.estimate`가 0.26부터 deprecated이고 2.2에서 제거될 예정이다. 우리 구현은 skimage를 쓰지 않으므로 영향이 없다.

`eval/arcface_parity_result.txt` 내용 그대로:

```
ArcFace parity: eval/arcface.py (onnxruntime only) vs official insightface FaceAnalysis
sample: val, seed 20, 30 images, 128 px path of ml/data.py as BGR uint8; buffalo_l det_10g + w600k_r50, default det sizes 128 and 640, CPU
ours: onnxruntime 1.22.0, opencv 5.1.0, numpy 2.5.5
official: {'insightface': '2.1', 'onnxruntime': '1.22.0', 'opencv': '5.1.0', 'numpy': '2.5.5', 'scikit-image': '0.26.0'}
faces found: ours 30, official 30, same outcome on every image: True
keypoints: max abs diff 0.000015 px (<= 0.01)
detection score: max abs diff 1.19e-07 (reported only)
embedding: cosine(ours, official) min 0.99999970 (>= 0.9999), max abs element diff 2.18e-03 (reported only)
pairwise cosine similarity over 435 pairs: max abs diff 1.10e-04 (<= 0.001)
pairwise similarity range (ours, reported only): min -0.1625, median 0.0069, max 0.1922
RESULT: PASS
```

- 쌍별 유사도 범위(최소 −0.1625, 중앙값 0.0069, 최대 0.1922)는 val 실제 얼굴 30장, 서로 다른 이미지 쌍의 값이다. 보고만 하며, impostor 기준선은 승인된 설계대로 칸별로 따로 잰다.
- 생성기 출력은 읽지 않았다.

#### 4-7-4. 하네스 신원 지표 (2026-12-03, `eval/harness.py`, 생성기 측정 전)

- 프레임마다 입력 얼굴과 생성 얼굴의 ArcFace 코사인 유사도를 잰다(`eval/arcface.py`, 128px 경로).
- 생성 프레임에서 얼굴이 검출되지 않으면 검출 실패로 따로 센다. 유사도 평균에서 조용히 빼지 않는다. 칸마다 다음을 출력한다.
  - 입력 얼굴 미검출 수
  - 실패 프레임 수 / 전체 프레임 수
  - 실패 프레임이 하나라도 있는 이미지 수
  - 이 원시 개수는 10장 미만 칸에서도 출력한다. 유사도 요약(이미지별 평균·최솟값의 중앙값)만 10장 이상일 때 낸다.
- 연령대 × 인종 칸별, 인종별(Asian 따로 표시), 전체로 보고한다. 전체 행에는 "인종을 합친 값이므로 인종 사이 비교 금지"를 붙인다. 기존 low confidence 표시를 칸에 붙인다.
- 이미지별 CSV에 입력 검출 여부, 유사도 평균·최솟값, 미검출 프레임 수를, 프레임별 CSV에 검출 여부와 유사도를 저장한다.
- smoke 체크포인트로 `--limit 1` 실행이 끝까지 도는 것만 확인했다. 출력 확인 중 전체 합계 줄의 값이 일부 보였으나 해석하지 않았다.

#### 4-7-5. impostor 기준선 결과 (2026-12-03, val 원본, 생성기 출력 사용 안 함)

- 실행: `.venv/bin/python eval/impostor_baseline.py`. 커밋 `4b1be85` 위의 미커밋 작업 트리에서 실행했다. 칸별 값은 `eval/results/impostor_baseline/cells.csv`, 상위 쌍은 `top_pairs.csv`에 저장했다(커밋 제외).
- 원본 검출 실패: **1,897장 중 0장.**

출력 그대로(경고 줄 제외):

```
impostor baseline: ArcFace buffalo_l cosine between different val originals in the same decade x race
128 px path as in the harness; 1897 val images; summaries need >= 10 detected images
high = pairs with cosine >= 0.5 (reporting only, not a same-person threshold)
decade race     imgs undet  pairs  median     p95     p99     max  high
20s    White     199     0  19701   0.011   0.115   0.168   0.686     4
20s    Black     186     0  17205   0.017   0.143   0.208   1.000     5
20s    Asian     133     0   8778   0.023   0.176   0.260   1.000    13
20s    Indian    150     0  11175   0.024   0.159   0.229   0.679     6
20s    Others     67     0   2211   0.012   0.133   0.199   0.599     2
30s    White     175     0  15225   0.009   0.110   0.163   0.792     5
30s    Black     126     0   7875   0.013   0.139   0.222   1.000    29
30s    Asian      53     0   1378   0.017   0.143   0.197   0.698     3
30s    Indian     72     0   2556   0.018   0.142   0.193   0.496     0
30s    Others     28     0    378   0.014   0.124   0.190   0.261     0
40s    White     112     0   6216   0.007   0.111   0.155   0.320     0
40s    Black      42     0    861   0.016   0.145   0.363   0.747     9
40s    Asian      16     0    120   0.025   0.115   0.207   0.232     0
40s    Indian     43     0    903   0.025   0.173   0.238   0.312     0
40s    Others     12     0     66   0.003   0.127   0.186   0.218     0
50s    White     137     0   9316   0.010   0.117   0.163   0.649     6
50s    Black      31     0    465   0.021   0.149   0.191   0.269     0
50s    Asian      12     0     66   0.029   0.141   0.183   0.234     0
50s    Indian     45     0    990   0.020   0.164   0.223   0.321     0
50s    Others      6     0  detected 6 < 10, not summarized
60s    White      85     0   3570   0.014   0.117   0.167   0.688     4
60s    Black      20     0    190   0.025   0.156   0.224   0.258     0
60s    Asian      10     0     45   0.022   0.139   0.244   0.320     0
60s    Indian     16     0    120   0.022   0.164   0.217   0.287     0
60s    Others      1     0  detected 1 < 10, not summarized  [alignment low confidence]
70s    White      48     0   1128   0.006   0.116   0.177   0.273     0
70s    Black       9     0  detected 9 < 10, not summarized  [alignment low confidence]
70s    Asian       8     0  detected 8 < 10, not summarized
70s    Indian      5     0  detected 5 < 10, not summarized
70s    Others      0     0  detected 0 < 10, not summarized
80s    White      37     0    666   0.027   0.168   0.261   0.671     2
80s    Black       4     0  detected 4 < 10, not summarized  [alignment low confidence]
80s    Asian       7     0  detected 7 < 10, not summarized  [alignment low confidence]
80s    Indian      2     0  detected 2 < 10, not summarized
80s    Others      0     0  detected 0 < 10, not summarized

per race, pooled over all within-cell pairs (every cell with >= 2 detected images)
race            imgs undet  pairs  median     p95     p99     max  high
White            793     0  55822   0.010   0.115   0.166   0.792    21
Black            418     0  26638   0.016   0.143   0.212   1.000    43
Asian            239     0  10436   0.023   0.172   0.255   1.000    16  (main audience, always reported separately)
Indian           333     0  15755   0.023   0.158   0.225   0.679     6
Others           114     0   2670   0.012   0.130   0.200   0.599     2

undetected val originals: 0 of 1897
wrote /Users/m2nwo079/Desktop/browser-face-aging/eval/results/impostor_baseline/cells.csv and /Users/m2nwo079/Desktop/browser-face-aging/eval/results/impostor_baseline/top_pairs.csv
```

- 읽는 법: 생성기의 신원 점수는 같은 연령대 × 인종 칸의 p95, p99와 비교한다. 다른 인종의 기준선과 비교하지 않는다.
- 중앙값은 모든 칸에서 0.003~0.029, p99는 0.155~0.363이다.
- 최댓값이 1.000인 칸이 세 개 있다(20대 Black, 20대 Asian, 30대 Black). 상위 쌍 CSV에서 코사인 0.999 이상인 쌍은 4개다(30대 Black 2, 20대 Black 1, 20대 Asian 1). val 안에 같은 이미지나 같은 사람이 다른 파일 이름으로 들어 있을 수 있다(미확인). 같은 사람인지는 `top_pairs.csv`를 사람이 보고 판단한다.
- 30대 Black은 0.5 이상인 쌍이 29개로 다른 칸보다 많고, 40대 Black은 p99가 0.363으로 가장 높다. 같은 사람이 여러 장 있으면 이렇게 될 수 있지만 원인은 확인하지 않았다.
- Asian 칸의 중앙값과 p99는 White보다 높은 편이다(인종별 합계 p99: Asian 0.255, White 0.166). 같은 기준선을 인종 사이에 쓰면 안 된다는 4-7 규칙과 맞는 양상이다.


- [ ] 서비스 나이 범위 (연령대 분포와 연령대별 평가 후 결정, 현재 자리표시 20~69)
- [x] 학습 나이 범위 20~89세와 정규화 공식 (3절)
- [x] UTKFace 연령대별 표본 수 확인 (2절 표)
- [x] MiVOLO 평가 체크포인트: volo_d1 IMDB-cleaned 얼굴 전용 (4-2절)
- [x] 평가 나이 모델 수용 기준 값 확정 (4-6절)
- [x] 학습 손실용 나이 회귀 모델 구조 확정 (4-3절)
- [x] UTKFace와 IMDB-WIKI 중복 확인: 보류 (4-5절)
- [ ] VGGFace2 데이터셋 이용 조건 확인 (공식 페이지에 조건 없음. 그대로 쓸지, 학습 손실 신원 모델을 바꿀지 결정)
- [x] **학습 시작 전 필수: 정렬 일치도 검증.** 완료(2026-12-03, 6-6-3). S3 다점 정렬이 val 시드 1에서 6-3 기준을 모두 통과했다. macOS 브라우저 CPU 경로의 결과이며, iPhone 확인은 HTTPS 배포 뒤로 남아 있다. 한계: 고령 비백인 14칸은 S3로 측정되지 않았다(6-6-3). 아래는 처음 적은 항목 설명이다. 파이프라인은 두 눈 맞춤에서 S3로 바뀌었다(6-3-7). 이전 상태: 아직 하지 않았다(2026-12-02에 건너뜀). 브라우저 정렬 파이프라인(MediaPipe로 두 눈 검출 → 측정한 눈 템플릿으로 유사 변환, `docs/face-alignment-survey.md`)이 학습용 정렬본과 같은 결과를 내는지 확인한다. UTKFace in-the-wild 원본에서 고정 시드로 표본을 뽑아 이 파이프라인으로 정렬하고, 같은 파일의 정렬본 미러와 눈·코·입 위치 오차를 비교한다. 오차가 크면 학습 입력과 서비스 입력의 분포가 달라 결과 품질이 떨어진다. in-the-wild 원본이 필요하다.

## 6. 정렬 일치도 검증 (제안, 2026-12-02, 측정 전)

목표: 브라우저가 만드는 얼굴 크롭이 UTKFace 정렬본을 만든 방식과 같아야 한다. 다르면 모델은 서비스에서 학습 때와 다른 입력 분포를 보게 된다.

### 6-1. UTKFace 정렬본 제작 방식

확인된 사실:
- UTKFace 공식 페이지: "The aligned and cropped images, as well as landmarks, are obtained by Dlib." 변환 방식, 출력 크기, 여백은 적혀 있지 않다.
- 공식 페이지는 in-the-wild 원본(part1~3)과 "Landmarks (68 points)" TXT를 함께 제공한다고 표시한다. 랜드마크 TXT 링크는 404였다(2026-12-02). 이 랜드마크가 원본 기준인지 정렬본 기준인지는 미확인이다.
- dlib Python `save_face_chip(img, face, chip_filename, size=150, padding=0.25)`은 파일 이름을 `chip_filename + ".jpg"`로 만든다(`tools/python/src/face_recognition.cpp`).
- dlib `get_face_chip_details(det, size=200, padding=0.2)`(`dlib/image_transforms/interpolation.h`): 68점 중 33점(27~54, 60~64. 눈썹과 아랫입술 제외)을 평균 얼굴 템플릿에 맞추는 유사 변환(회전, 균일 크기, 이동)이며, 템플릿 좌표는 `(padding + mean) / (2 * padding + 1) * size`로 바뀐다. 보간은 bilinear다.

추론 (확인되지 않음):
- 정렬본 파일 이름 `X.jpg.chip.jpg`는 `save_face_chip(..., "X.jpg.chip", ...)`의 이름 규칙과 같다. 따라서 원본 `X.jpg`와 정렬본을 파일 이름으로 짝지을 수 있을 것으로 본다.
- dlib 템플릿에서 size 200일 때 padding별 눈 중심(눈 6점 평균)을 계산해, 정렬본에서 MediaPipe로 측정한 눈 위치(`docs/face-alignment-survey.md`, 왼쪽 (61.2, 60.8), 오른쪽 (136.3, 60.5), 거리 75.15)와 비교했다.

| padding | 왼쪽 눈 | 오른쪽 눈 | 눈 사이 거리 |
|---|---|---|---|
| 0.10 | (54.2, 52.7) | (142.5, 52.7) | 88.2 |
| 0.20 | (60.8, 59.4) | (136.4, 59.4) | 75.6 |
| 0.25 (Python `save_face_chip` 기본값) | (63.4, 62.1) | (134.0, 62.1) | 70.6 |
| 0.30 | (65.7, 64.5) | (131.8, 64.5) | 66.2 |

- padding 0.2, size 200이 측정값과 가장 가깝다(x는 0.4px 이내, y는 약 1.2px 차이). 정렬본은 dlib 68점, 33점 유사 변환, size 200, padding 0.2로 만들어졌을 가능성이 높다. 남는 y 차이는 MediaPipe와 dlib의 눈 점 정의 차이일 수 있다. 원본과 정렬본 짝으로 확인하기 전까지는 추론이다.

### 6-2. 브라우저 얼굴 랜드마크 후보 (선택하지 않음)

| 후보 | 라이선스 | 크기 | Python에서 같은 모델 | 브라우저 실행 | 비고 |
|---|---|---|---|---|---|
| MediaPipe Face Landmarker (478점) | 코드 Apache-2.0. 모델: Face Mesh V2와 BlazeFace 단거리 모델 카드에 "Licensed under Apache License, Version 2.0" (6-2-1). Blendshape V2 카드는 미확인 | `face_landmarker.task` 3,758,596 B (로컬 확인) | 가능. `mediapipe==1.2.3`으로 이미 측정에 사용 | WASM(CPU) 또는 GPU delegate. 공식 문서상 웹 GPU delegate는 WebGL과 WebGPU를 지원하나, 어느 쪽이 쓰이는지는 미확인. WebGL2 필요 | dlib 68점과 점 정의가 달라 33점 템플릿을 그대로 쓸 수 없다. 눈 등 공통 점으로 맞춰야 한다 |
| dlib 68점 (`shape_predictor_68_face_landmarks`) | 코드 Boost. 모델은 iBUG 300-W 학습, dlib-models README상 상업 제품 사용 불가 | 미확인 | 가능(dlib Python) | 공식 브라우저 빌드 없음. WebAssembly 실행 여부 미확인 | 정렬본과 같은 검출기라 가장 직접적. 비상업 프로젝트 조건과는 맞으나 브라우저 실행이 불확실 |
| face-api.js / @vladmandic/face-api (68점) | MIT (npm 표기) | npm 4.9 MB / 24 MB (패키지 전체) | 공식 Python판 없음 | TF.js (WebGL, WASM) | 원본은 2020년 이후 릴리스 없음, 포크는 보관 상태. 모델 학습 데이터 미확인 |
| 3DDFA_V2 (68점, ONNX 제공) | MIT로 표기(제3자 목록, 원 저장소 확인 필요) | 미확인 | 가능(onnxruntime) | ONNX라 onnxruntime-web(WebGPU, WASM)으로 실행 가능할 것으로 보이나 연산자 검사 전 | 우리 런타임과 같은 ONNX Runtime을 쓸 수 있다. 별도 얼굴 검출기 필요 |

- 공통 고려: 검출기와 랜드마크 모델이 Python과 브라우저에서 같아야 오프라인 검증 결과가 서비스에도 적용된다(6-5).

#### 6-2-1. MediaPipe Face Landmarker 모델 카드 (2026-12-02 확인)

- 출처: Google 공식 문서의 Face Landmarker 페이지가 "Model card"로 연결하는 [litert-community/MediaPipe-FaceLandmarker](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)에 올라 있는 Google 모델 카드 PDF. 이 저장소는 제3자 재배포이며, PDF가 Google 원본과 같은지는 직접 대조하지 않았다.
- Model Card MediaPipe FaceMesh (09/15/2022): "LICENSED UNDER Apache License, Version 2.0".
- MediaPipe BlazeFace Model Card (Short Range, June 9, 2021): "LICENSED UNDER Apache License, Version 2.0".
- Model Card Blendshape V2: 읽지 않았다(미확인). 이 프로젝트는 blendshape 출력을 쓰지 않지만 같은 번들(`face_landmarker.task`)에 들어 있다.
- 카드의 사용 범위: 주 용도는 AR 엔터테인먼트. 범위 밖은 생명과 관련된 결정, 신원 인식과 감시. 얼굴 정렬 용도는 명시적으로 범위 밖에 있지 않다.
- 정렬 기준 설정에 참고할 카드 수치: Face Mesh 입력은 얼굴 크기의 25% 여백, 두 눈이 수평이 되도록 회전한 크롭이며, 10% 이동·크기 오차와 8° 회전까지 견딘다. 사람 주석자 간 불일치는 IOD 정규화 MAE 2.56%, 모델 오차는 추적 모드 2.62%, 재검출 모드 3.24%다. 우리는 정지 이미지만 쓰므로 재검출 모드에 해당한다.
- 출처: [MediaPipe Face Landmarker 웹 가이드](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/web_js), [dlib-models README](https://raw.githubusercontent.com/davisking/dlib-models/HEAD/README.md), [dlib interpolation.h](https://raw.githubusercontent.com/davisking/dlib/master/dlib/image_transforms/interpolation.h), [3DDFA_V2 LiteRT 카드](https://huggingface.co/litert-community/3DDFA-V2-LiteRT), `docs/face-alignment-survey.md`

### 6-3. 측정 방법과 수용 기준 (제안, 측정 전 확정 예정)

준비물: UTKFace in-the-wild 원본(part1~3). 현재 로컬 `data/utkface/`에 없어 다시 받아야 한다.

표본:
- val 분할에서 시드 0으로 연령대 × 인종 칸마다 최대 20장(칸이 작으면 전부). 원본이 있고 원본에서 얼굴이 정확히 하나 검출된 것만 쓴다. 제외한 수와 이유를 함께 보고한다.
- 같은 표본을 기준 결정과 판정에 다시 쓰지 않는다. 파이프라인을 고치면 시드 1의 새 표본으로 다시 판정한다.

절차:
1. 원본 `X.jpg`에 후보 파이프라인을 적용해 200×200 크롭을 만든다.
2. 같은 파일의 공식 정렬본 `X.jpg.chip.jpg`와 이미지끼리 직접 비교한다.

앞선 기하 기준(두 크롭에서 MediaPipe로 눈을 다시 찾아 비교)은 버린다. 우리 파이프라인이 MediaPipe 눈 위치를 템플릿에 맞춘다면, 우리 크롭을 MediaPipe로 다시 재면 템플릿이 거의 그대로 나온다. 그러면 이 검사는 공식 정렬본 쪽의 자연 흩어짐(3~4px)만 재게 되는데, 기준(중앙값 3.8px)이 그 흩어짐과 같은 크기라 판별력이 없다.

#### 6-3-0. dlib 기준 재현 (제안, 오프라인 Python 전용, 배포하지 않음)

- 목적: 6-1의 두 추론을 사실로 바꾼다. (1) 정렬본 파라미터(dlib 68점, `get_face_chip_details`, size 200, padding 0.2), (2) 원본 `X.jpg`와 정렬본 `X.jpg.chip.jpg`의 대응. 선택지 A는 두 가지 모두에 기대고 있다.
- 방법: 6-3 표본의 원본에 dlib 얼굴 검출기와 68점 랜드마크 모델을 적용하고, `get_face_chip_details(det, size=200, padding=0.2)`와 `extract_image_chip`(bilinear)으로 크롭을 만든다. 같은 파일의 공식 정렬본과 6-3-1의 정합으로 잔여 이동·회전·크기를, 6-3-2와 같은 방식으로 128px 회색조 SSIM을 잰다.
- 판정(제안): 잔여 변환의 중앙값이 이동 ≤ 0.5px, 회전 ≤ 0.2°, 크기 ≤ 0.5%이면 두 추론을 사실로 기록한다. 이 값은 6-3-1 한계의 약 4분의 1로, "같은 레시피"라면 남는 것은 검출기 버전과 리샘플링 차이 정도여야 한다는 가정에서 둔다. 넘으면 다른 padding(예: Python 기본값 0.25), 5점 모델, 다른 size를 차례로 시도한다. 조합 탐색은 6-3 표본(시드 0)에서만 하고, 고른 조합은 새 시드(시드 4) 표본에서 같은 판정으로 다시 확인한다. 확인 표본에서 통과해야 사실로 기록한다. 탐색 표본과 확인 표본에서 시도한 조합과 결과는 통과 여부와 관계없이 모두 기록한다. 어느 조합도 맞지 않으면 두 추론은 미확인으로 남고 선택지 A의 근거가 약해진다는 점을 보고한다.
- 파일 대응: 파일 이름으로 짝지은 쌍이 위 판정을 통과하는 비율을 보고한다.
- 얼굴이 여럿인 원본(제안):
  - 검출된 얼굴마다 dlib 재현 크롭을 만들어 공식 정렬본과 정합하고, 잔여 변환을 한 값으로 합친다: d = 이동 거리(px) + 75 × |회전(라디안)| + 75 × |ln(크기)|. 75는 공식 정렬본의 평균 눈 사이 거리(px)로, 회전과 크기를 눈 위치에서의 픽셀 이동량으로 바꾸기 위한 값이다.
  - 가장 작은 값 d1과 두 번째 값 d2가 뚜렷이 갈려야 대응으로 인정한다: d2 ≥ 10px 이고 d2 ≥ 5 × d1.
  - 근거: 같은 얼굴이면 d1은 판정 한계(약 0.5px 수준) 근처여야 하고, 다른 사람 얼굴은 위치가 수십 px 이상 다르다. 10px은 6-3-1 이동 한계 95 백분위수(5px)의 두 배, 5배 비율은 d1이 작더라도 두 후보가 비슷하면 걸러내기 위한 값이다.
  - 조건을 만족하지 않으면 그 이미지는 제외하고, 제외 수를 연령대 × 인종별로 보고한다.
- 의존성(제안, 미설치): `dlib==20.0.1`(PyPI 최신, Boost Software License). PyPI에는 소스 배포본(`dlib-20.0.1.tar.gz`)만 있어 설치 시 빌드가 필요하다(CMake 등, 미확인). 68점 모델 `shape_predictor_68_face_landmarks.dat`은 iBUG 300-W로 학습되어 dlib-models README상 상업 제품 사용이 불가하다. 이 프로젝트는 비상업이고, MiVOLO와 같은 이유로 검증에만 쓰며 제품이나 브라우저로 배포하지 않는다. 모델 파일은 `ml/models/`(커밋 제외)에 둔다. 의존성은 `eval/requirements-alignment.txt`에 둔다.
- macOS 빌드 방법 (2026-12-02 확인):
  - 필요한 도구: Xcode 명령줄 도구(`xcode-select -p`로 확인)와 CMake. Homebrew CMake 4.5.1로 빌드했다.
  - 설치: `.venv/bin/pip install --no-cache-dir dlib==20.0.1`. PyPI에 휠이 없어 소스에서 빌드되며, Apple Silicon Mac에서 약 3분 걸렸다. CUDA는 꺼져 있다(`DLIB_USE_CUDA=False`).
  - 확인: `import dlib` 후 `dlib.__version__ == "20.0.1"`, `get_frontal_face_detector`, `get_face_chip_details`, `extract_image_chip`이 있고 68점 모델이 불러지는 것을 확인했다.
  - 68점 모델: `http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2`(SHA-256 `7d6637b8f34ddb0c1363e09a4628acb34314019ec3566fd66b80c04dda6980f5`)를 풀어 `ml/models/shape_predictor_68_face_landmarks.dat`(SHA-256 `fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f`)로 둔다.
- 원본과 정렬본의 파일 이름 대응 (2026-12-02 확인): 원본 24,106장, 정렬본 23,708장. 정렬본 이름에서 `.chip.jpg`를 떼면 원본 이름과 같은 경우가 23,704장이다. 정렬본에만 있는 것은 4장, 원본에만 있는 것은 402장이다. 이름 대응은 사실로 확인되었고, 같은 얼굴인지는 dlib 재현으로 확인한다.
- 정렬본에만 있는 4장과 분할 (2026-12-02 확인, 앞서 "이름이 깨진 4장"으로 적은 것을 바로잡음):

| 정렬본 파일 | 이름 상태 | 분할 |
|---|---|---|
| `44_1_4_20170116235150272.jpg.chip.jpg` | 정상, 같은 이름의 원본 없음 | train |
| `53_1_0_20170116184028385.jpg.chip.jpg` | 정상, 같은 이름의 원본 없음 | train |
| `55_0_0_20170116232725357jpg.chip.jpg` | 깨짐(`.jpg` 앞 점 누락) | train |
| `61_1_20170109150557335.jpg.chip.jpg` | 깨짐(인종 필드 누락) | 분할에 없음(파싱 불가로 제외됨) |

  - 세 장은 train에 있어 val에서 뽑는 정렬 검사 표본에 들어가지 않는다. 그래도 원본이 없으므로 정렬 검사에서는 제외 대상으로 명시한다. 학습에서 뺄지는 따로 정한다.
- 원본에만 있는 402장(메모, 선택지 B용): 공식 정렬본이 없는 원본이다. 정렬본을 만들 때 dlib이 얼굴을 찾지 못했거나 다른 이유로 빠졌을 수 있다(추정). 선택지 B로 학습 크롭을 다시 만들 때 검출 실패 후보로 참고한다. 지금 할 일은 없다.

#### 6-3-0-1. 정합 정확도 사전 확인 (측정 전 확정, 2026-12-02)

- 목적: 정합 오차만으로 6-3-0 판정(이동 0.5px, 회전 0.2°, 크기 0.5%)이 갈리지 않게 한다.
- 표본: val에서 시드 5로 연령대 × 인종 칸마다 최대 2장(약 66장). 6-3-0의 시드 0, 시드 4 표본과 겹치지 않게 뽑는다. 공식 정렬본만 쓰고 dlib이나 우리 파이프라인 출력은 쓰지 않는다.
- 알려진 변환: 공식 정렬본 중심(100, 100)을 기준으로 아래 유사 변환을 bilinear로 걸어 "가짜 우리 크롭"을 만들고, 원래 정렬본과 정합해 되찾은 값과 비교한다. 이미지마다 아래 9가지를 모두 적용한다.
  - 이동만: (0.3, 0), (0, −0.5), (1.5, 1.0)px
  - 회전만: +0.1°, −0.3°, +1.0°
  - 크기만: +0.3%, −1.0%
  - 조합: (0.4, −0.3)px, +0.15°, +0.4%
- 오차: 중심점의 이동 오차(px), 회전 오차(°), 크기 오차(%)를 각각 |되찾은 값 − 건 값|으로 잰다.
- 합격 기준: 모든 변환을 합친 오차의 중앙값이 이동 ≤ 0.1px, 회전 ≤ 0.04°, 크기 ≤ 0.1%이고, 95 백분위수가 그 두 배(0.2px, 0.08°, 0.2%) 이하.
- 근거: 6-3-0 한계의 5분의 1이다. 정합 오차가 판정값에 더해지더라도 한계의 20% 이내라, 판정이 정합 오차로 뒤집힐 수 있는 범위가 좁다. 95 백분위수는 일부 이미지에서 정합이 크게 빗나가는 경우를 잡는다.
- 불합격이면 6-3-0 측정을 하지 않고 보고한다.


#### 6-3-0-2. 6-3-0 측정 결과 (2026-12-02, 측정 전 커밋 `0158814`, `1f68d6d`)

판정: **CONFIRMED.** 정렬본은 dlib 68점, `get_face_chip_details` size 200, padding 0.2로 만들어졌고, 원본 `X.jpg`와 정렬본 `X.jpg.chip.jpg`는 대응한다. 6-1의 두 추론을 사실로 기록한다.

정합 정확도 사전 확인 (`.venv/bin/python eval/dlib_reproduce.py --recovery`, 출력 그대로):

```
recovery check: 38 images x 9 transforms = 342 cases (val, seed 5)
  translation error px   median 0.0094 (<= 0.1)   p95 0.0535 (<= 0.2)
  rotation error deg     median 0.0056 (<= 0.04)  p95 0.0432 (<= 0.08)
  scale error %          median 0.0196 (<= 0.1)   p95 0.1360 (<= 0.2)
RESULT: PASS
```

6-3-0 측정 (`.venv/bin/python eval/dlib_reproduce.py --measure`, 출력 그대로):

```
[search_seed0] landmarks 68, size 200, padding 0.2: 504 of 508 judged
  residual translation px  median 0.339 (<= 0.5)  p95 1.451
  residual rotation deg    median 0.160 (<= 0.2)  p95 0.912
  residual scale %         median 0.353 (<= 0.5)  p95 1.783
  pairs within all three limits: 188 of 504
  S_ref SSIM(dlib, official) at 128px: median 0.9845  p5 0.8309
  excluded (no face detected): 3  20s Asian: 1, 60s Black: 1, 70s White: 1
  excluded (registration failed): 1  50s Black: 1
  JUDGEMENT: PASS

[confirm_seed4] landmarks 68, size 200, padding 0.2: 355 of 356 judged
  residual translation px  median 0.320 (<= 0.5)  p95 1.075
  residual rotation deg    median 0.176 (<= 0.2)  p95 0.747
  residual scale %         median 0.351 (<= 0.5)  p95 1.624
  pairs within all three limits: 122 of 355
  S_ref SSIM(dlib, official) at 128px: median 0.9853  p5 0.8880
  excluded (no face detected): 1  20s Black: 1
  JUDGEMENT: PASS

RESULT: CONFIRMED on the fresh seed-4 sample for (68, 200, 0.2).
```

문서와 달라진 점:
- 정합 확인 표본은 "약 66장"이 아니라 38장이었다. 시드 0과 시드 4 표본(칸당 20장)을 먼저 빼서 작은 칸이 비었기 때문이다. 장수는 판정 기준이 아니어서 그대로 진행했다.
- "registration failed"(정합이 수렴하지 않음, 1건)는 문서에 없던 제외 사유로, 코드에서 추가했다.
- 확인 표본(시드 4)은 시드 0 표본과 겹치지 않게 뽑았다. 문서에는 겹침 처리가 적혀 있지 않았다.
- 첫 조합이 통과해 다른 조합은 시도하지 않았다. 시도한 조합은 (68점, 200, 0.2) 하나다.

참고 사항:
- 회전 중앙값(0.160°, 0.176°)은 합격했지만 한계 0.2°에 가깝다.
- "쌍별 세 한계 모두 만족" 비율(37%, 34%)에는 정해 둔 합격선이 없다. 한계값은 중앙값용이다.
- 얼굴이 여럿인 원본 9건(시드 0에서 6건, 시드 4에서 3건)은 모두 분리 규칙을 통과했다.

부호 있는 잔여 통계 (`eval/dlib_followup.py --signed`, 판정에는 쓰지 않음). 다시 계산한 이동 크기는 저장된 CSV와 모든 쌍에서 일치했다.

| 표본 | 항목 | 평균 | 중앙값 | 표준편차 | 양수 비율 |
|---|---|---|---|---|---|
| 시드 0 (504) | dx (px) | −0.015 | −0.020 | 0.536 | 47% |
| | dy (px) | −0.094 | −0.083 | 0.923 | 34% |
| | 회전 (°) | +0.029 | −0.014 | 0.497 | 48% |
| | ln(크기) × 100 | +0.236 | +0.147 | 1.684 | 62% |
| 시드 4 (355) | dx (px) | −0.007 | −0.056 | 0.436 | 44% |
| | dy (px) | −0.122 | −0.084 | 0.574 | 37% |
| | 회전 (°) | −0.000 | −0.001 | 0.490 | 50% |
| | ln(크기) × 100 | +0.225 | +0.178 | 0.964 | 66% |

- dx와 회전은 부호가 거의 반반이고 평균이 0 근처다(무작위 방향, 이미지별 잡음과 맞는 양상).
- dy(약 −0.09px, 양수 34~37%)와 크기(약 +0.2%, 양수 62~66%)는 두 표본에서 같은 방향으로 작게 치우쳐 있다. 치우침의 크기는 판정 한계(0.5px, 0.5%)보다 작다. 정합의 기준 방향은 공식 정렬본 좌표에서 dlib 재현 좌표로 가는 변환이다. 원인(dlib 버전 차이, JPEG, 보간 등)은 확인하지 않았다. 판정은 바꾸지 않는다.

눈 확인용 이미지: d1이 가장 큰 10쌍을 `eval/results/alignment/largest_d1/`에 저장했다(왼쪽 공식 정렬본, 오른쪽 dlib 재현, 커밋하지 않음). d1은 8.0~41.9px이고, 10쌍 모두 원본에서 얼굴이 하나만 검출되었다.
- 눈 확인 결과 (2026-12-02, 사용자 확인): 10쌍 모두 같은 사람이다. 큰 잔여는 잘못된 대응이 아니라 dlib 랜드마크의 흔들림에서 온 것으로 본다.

#### 6-3-0-3. 대응 유효성 규칙 (2026-12-02)

- 제안했던 규칙(dlib 재현의 d1이 5.0px를 넘는 쌍 제외)은 철회한다.
  - d1이 가장 큰 10쌍(8.0~41.9px)을 눈으로 확인한 결과 모두 같은 사람이었다. 이 규칙은 올바른 대응인 어려운 사례를 빼게 된다.
  - 그 10쌍 중 5쌍이 인종 레이블 Black이다. 이 규칙은 표본을 인종별로 치우치게 만들 수 있다.
- 6-3에서 대응 제외 규칙은 얼굴이 여럿인 원본의 분리 규칙(6-3-0, d2 ≥ 10px이고 d2 ≥ 5 × d1) 하나만 둔다. 다른 대응 제외는 두지 않는다.
- 진단(판정에 쓰지 않음): 6-3 결과를 전체와 함께, dlib 재현 자체가 6-3-0의 세 한계(이동 0.5px, 회전 0.2°, 크기 0.5%)를 모두 만족한 쌍만 모은 부분집합에서도 보고한다. 큰 잔여가 우리 파이프라인에서 오는지, 공식 정렬본 쪽의 흔들림에서 오는지 가려 보기 위한 것이다.

#### 6-3-0-4. Δ_geo 보정 결과 (6-3-2, 2026-12-02)

`.venv/bin/python eval/dlib_followup.py --delta-geo`, 출력 그대로:

```
delta_geo calibration: val seed 2, 316 sampled, 313 used, 3 skipped
  geometric limit applied: translation (1.414, 1.414) px = 2 px, rotation +1 deg, scale +2 %
  S_ref median 0.9864
  delta per image: median 0.1388  p5 0.0544  p95 0.2372
  delta_geo (median) = 0.1388
```

- 표본: val 시드 2, 칸당 최대 20장, 시드 0과 시드 4 표본과 겹치지 않게 뽑았다. 원본이 없거나 얼굴이 검출되지 않거나 분리 규칙을 통과하지 못한 3장은 건너뛰었다.
- 기하 한계의 이동 방향은 문서에 정해져 있지 않아 대각선으로 걸었다. x와 y에 각각 1.414px, 이동 거리는 합쳐서 2.0px이다(`GEO_LIMIT = (sqrt(2), sqrt(2), 1.0, 2.0)`). 이동 한계가 거리로 정의되어 있으므로 정의와 맞는다. 다시 계산하지 않았다. 변환은 bilinear, 가장자리는 반사로 채웠다.
- 따라서 6-3-2의 기준은 이미지별 SSIM(우리, 공식) ≥ S_ref − 0.1388, 중앙값 기준은 SSIM(우리, 공식) 중앙값 ≥ median(S_ref) − 0.1388이다. S_ref는 6-3 표본의 같은 이미지에서 dlib 재현으로 구한다.
- 참고: Δ_geo가 커서 SSIM 기준은 기하 기준(6-3-1)보다 느슨하다. 128px 회색조 SSIM이 작은 기하 차이에 민감하기 때문으로 보인다(추정). 기준값은 바꾸지 않는다.

#### 6-3-1. 이미지 정합 기준 (기하)

- 두 크롭은 같은 원본에서 나왔으므로, 우리 크롭을 공식 정렬본에 맞추는 유사 변환(이동, 회전, 균일 크기)을 이미지에서 직접 추정한다. 이 잔여 변환이 곧 두 파이프라인의 차이다.
- 추정 방법(제안): 회색조로 바꾸고 가장자리를 피한 가운데 영역(원본 밖이라 채워진 부분 제외)에서, 위상 상관(phase correlation)으로 이동을, 로그 극좌표 위상 상관(Fourier-Mellin)으로 회전과 크기를 초기 추정한 뒤 ECC(`cv2.findTransformECC`)로 다듬는다. OpenCV는 정렬 검사 전용 의존성 파일 `eval/requirements-alignment.txt`에 `opencv-contrib-python==5.1.0.95`로 직접 고정했다(mediapipe가 요구하는 것과 같은 패키지와 버전). 학습 환경(로컬, Kaggle)은 이 파일을 설치하지 않는다. 선택지 B를 고르면 MediaPipe가 학습 데이터 파이프라인으로 들어가므로 이 파일 구성을 다시 본다.
- 정합 정확도 사전 확인(측정 전): 공식 정렬본에 알려진 변환(예: 2px 이동, 1° 회전, 2% 크기)을 걸고 되찾는지 확인한다. 이 확인은 우리 파이프라인 출력을 보지 않으므로 결과를 보는 것이 아니다.
- 합격 기준 (200px 기준, 이미지별 값의 중앙값 / 95 백분위수):

| 항목 | 중앙값 | 95 백분위수 | 근거 |
|---|---|---|---|
| 이동 | ≤ 2.0px | ≤ 5.0px | 2px는 200px의 1%, 모델 입력 128px에서 약 1.3px로 한 픽셀 수준이다. 공식 정렬본 안에서 눈 위치가 원래 3~4px 흩어지므로 그보다 작아야 의미가 있다 |
| 회전 | ≤ 1.0° | ≤ 3.0° | 공식 정렬본 안의 눈 기울기 표준편차가 2.34°(`eval/landmark_stats.py`)다. 파이프라인 차이는 그보다 확실히 작아야 한다 |
| 크기 | ≤ 2% | ≤ 5% | 눈 사이 거리 75px의 2%는 1.5px다. 공식 정렬본의 눈 사이 거리 표준편차는 5.48px(약 7%)다 |

- 95 백분위수는 소수의 큰 실패(다른 얼굴 검출, 정렬 실패)를 잡기 위해 둔다.

#### 6-3-2. 픽셀 유사도 기준

- 지표: 정합 전 두 크롭을 128px(모델 입력)로 줄여 회색조 SSIM을 계산한다. 정합 전에 재는 이유는 모델이 실제로 받는 차이를 보기 위해서다.
- 공식 정렬본은 JPEG로 저장되어 있어(압축 품질 미확인) 같은 기하라도 SSIM이 1이 되지 않는다. 우리 크롭은 공식 정렬본과 기하뿐 아니라 리샘플링(보간 방식, 원본에서 직접 vs 다른 경로)과 JPEG 인코딩에서도 다르다. 앞선 보정(공식 정렬본을 한계 변환만큼 비튼 것)은 기하 차이만 담고 이 두 가지는 담지 못한다.
- 그래서 기준을 두 값으로 정한다(모두 측정 전, 우리 파이프라인 출력 없이 구한다):
  - 상한 S_ref: 6-3-0의 dlib 재현 크롭과 공식 정렬본 사이 SSIM의 이미지별 값. 기하는 같고 리샘플링과 인코딩만 다른 경우로, 우리 파이프라인이 기대할 수 있는 최선이다.
  - 기하 한계 손실 Δ_geo: 시드 2 보정 표본에서 dlib 재현 크롭에 6-3-1의 중앙값 한계(2px, 1°, 2%)를 함께 걸었을 때 SSIM이 S_ref에서 떨어지는 양의 중앙값. 공식 정렬본 대신 dlib 재현 크롭을 비트는 이유는 리샘플링·인코딩 차이가 이미 들어간 상태에서 기하 한계의 몫만 따로 재기 위해서다.
- 합격(제안): 같은 이미지에서 SSIM(우리, 공식) ≥ S_ref − Δ_geo 인 이미지가 표본의 50% 이상(중앙값 조건), 그리고 SSIM(우리, 공식)의 중앙값 ≥ median(S_ref) − Δ_geo. 즉 "기하만 한계만큼 어긋나고 리샘플링·인코딩은 dlib 재현과 같은 수준"보다 나빠서는 안 된다.
- 판정의 주 기준은 기하 기준(6-3-1)이다. Δ_geo(0.1388, 6-3-0-4)가 커서 SSIM 기준은 느슨하므로, SSIM 기준은 색, 좌우 반전, 크롭 실수 같은 큰 오류를 막는 안전장치로 쓴다.
- 6-3-0에서 dlib 재현이 판정을 통과하지 못하면 S_ref를 상한으로 쓸 수 없다. 그 경우 이 기준은 판정 불가로 두고, 기하(6-3-1)와 하위(6-3-3) 기준으로만 판정한다는 점을 보고한다.

#### 6-3-3. 하위 기준 (평가 모델 기준, 앞선 제안 유지)

- 두 크롭을 128px 경로(`eval/age_eval.py`의 `MivoloAge.predict`)로 넣고 예측 나이 차이를 본다. 레이블은 쓰지 않는다.
- 합격: 예측 나이 차이의 절댓값 평균 ≤ 1.0년, 부호 있는 평균 차이의 절댓값 ≤ 0.5년.
- 근거: 평가 모델 자체의 MAE 5.69년, 편향 기준 5.0년보다 충분히 작아, 정렬 차이가 나이 판정을 눈에 띄게 바꾸지 않는다는 뜻이다. 부호 있는 평균은 크롭 크기 차이 같은 한쪽 방향 치우침을 잡는다.
- 연령대 × 인종별 수치를 함께 보고한다. 70대와 80대는 평가 모델이 낮은 신뢰도이지만, 같은 평가 모델로 두 크롭을 비교하는 상대 차이라 그대로 보고한다.

#### 6-3-4. 불합격 시

- 기준값은 바꾸지 않는다.
- 파이프라인(템플릿, padding, 검출기)을 고친 뒤 시드 1의 새 표본으로 다시 판정한다.
- 그래도 맞출 수 없으면 6-4의 선택지 B로 넘어간다.

#### 6-3-5. 6-3 측정 결과 (2026-12-03, 기준 그대로 판정)

판정: **불합격.** 기하(주 기준), SSIM 안전장치, MiVOLO 나이 기준 모두 통과하지 못했다. 진단 부분집합에서도 모두 불합격이다.

- 이 결과는 **브라우저 CPU 경로**를 나타낸다. Python MediaPipe 1.2.3(CPU)으로 측정했고, macOS에서 6-5를 통과한 것은 CPU 경로뿐이다(6-5-2, 6-5-3). GPU 경로의 결과로 볼 수 없다.
- 실행: `.venv/bin/python eval/alignment_check.py`, 기준 커밋 `d01a708`. 스크립트는 측정 전에 커밋되지 않았다(미추적 상태로 실행, SHA-256 `4b7c83d732537b301b51d19cd612d4589b89def3a3b8c0cecfcb3c5dac109c65`). 결과를 본 뒤 스크립트와 기준은 고치지 않았다.
- 이미지별 값: `eval/results/alignment/alignment_check_6-3.csv`(커밋하지 않음).

출력 그대로(MediaPipe·torch 경고 줄 제외):

```
sample: val seed 0, up to 20 per decade x race: 508 drawn, 504 judged
  excluded (registration failed): 1  20s White: 1
  excluded (no face (our pipeline)): 3  70s Black: 2, 80s White: 1
  pairs without dlib S_ref (no dlib face; kept for geometry and age, left out of SSIM): 4

[all judged pairs] n 504
  6-3-1 translation_px  median 4.095 (<= 2.0)  p95 11.420 (<= 5.0)  FAIL
  6-3-1 rotation_deg    median 1.096 (<= 1.0)  p95 4.958 (<= 3.0)  FAIL
  6-3-1 scale_pct       median 4.040 (<= 2.0)  p95 13.569 (<= 5.0)  FAIL
  6-3-2 SSIM: 70 of 500 images >= S_ref - 0.1388 (need >= 50%), median SSIM(ours) 0.6334 >= median S_ref 0.9847 - 0.1388  FAIL
  6-3-3 MiVOLO age (ours - official): mean |diff| 1.131 (<= 1.0), mean signed +0.225 (|.| <= 0.5)  FAIL

RESULT (all judged pairs): geometry FAIL (primary), SSIM guard FAIL, MiVOLO age FAIL

DIAGNOSTIC (not judged): pairs whose dlib reproduction is within all three 6-3-0 limits

[diagnostic subset] n 188
  6-3-1 translation_px  median 3.979 (<= 2.0)  p95 9.975 (<= 5.0)  FAIL
  6-3-1 rotation_deg    median 0.916 (<= 1.0)  p95 3.895 (<= 3.0)  FAIL
  6-3-1 scale_pct       median 3.927 (<= 2.0)  p95 10.972 (<= 5.0)  FAIL
  6-3-2 SSIM: 22 of 188 images >= S_ref - 0.1388 (need >= 50%), median SSIM(ours) 0.6578 >= median S_ref 0.9914 - 0.1388  FAIL
  6-3-3 MiVOLO age (ours - official): mean |diff| 1.029 (<= 1.0), mean signed +0.155 (|.| <= 0.5)  FAIL
```

연령대 × 인종별 MiVOLO 예측 나이 차이(우리 − 공식)는 33칸 중 절댓값 평균이 가장 큰 칸이 60대 Asian(n 10, 2.035년), 80대 Black(n 4, 1.922년), 60대 Indian(n 16, 1.764년)이다. 전체 칸 수치는 실행 로그와 CSV에 있다. 작은 칸(n ≤ 10)은 흔들림이 크다.

참고 사항:
- 분리 규칙으로 제외된 다중 얼굴 원본은 0건이다.
- "no face (our pipeline)" 3건과 "registration failed" 1건은 6-3 표본 규칙(얼굴이 검출된 것만 사용)에 따라 판정에서 뺐다. 판정은 이 4건과 관계없이 불합격이다.
- 진단 부분집합에서도 이동 중앙값이 약 4px로 전체와 거의 같다. 따라서 큰 잔여는 공식 정렬본 쪽 흔들림보다 우리 파이프라인에서 온다고 본다.
- 부호 있는 값(진단, 판정에 쓰지 않음): 회전 중앙값 +0.389°, 크기 중앙값 +1.004%(양수 57%). 절댓값 중앙값(1.1°, 4.0%)에 비해 치우침은 작아, 한 방향의 고정 오프셋보다는 이미지별 흩어짐이 크다.
- 추론: 공식 정렬본은 dlib 68점 중 33점을 템플릿에 맞추고, 우리 파이프라인은 MediaPipe 두 눈 중심만 맞춘다. 이 추론은 6-3-6에서 검증했다(처음 기록에서 "68점 전체"라고 쓴 것을 바로잡음).
- 다음(6-3-4): 기준값은 바꾸지 않는다. 기획 담당자의 결정(2026-12-03)에 따라 파이프라인을 고친 뒤 시드 1의 새 표본으로 다시 판정한다. 선택지 B로는 아직 넘어가지 않는다.

#### 6-3-6. 원인 검증 (2026-12-03, 진단, 판정 아님)

- 가설: dlib은 33점을 최소제곱으로 맞추므로, 공식 정렬본의 눈은 템플릿 주위로 흩어진다(약 3~4px, 눈 사이 거리 표준편차 약 7%). 우리 파이프라인은 두 눈을 평균 위치에 정확히 고정한다. 그렇다면 우리 잔여는 공식 정렬본 자신의 눈이 템플릿에서 벗어난 만큼이어야 한다.
- 방법: 6-3-5의 504쌍(val 시드 0, 이미 판정에 쓴 표본)에서 공식 정렬본에 MediaPipe를 돌려 눈 중심 E를 구한다. 템플릿 눈 T로 보내는 유사 변환 E → T를 6-3-1과 같은 방식으로 분해해 "예측 잔여"를 만들고, CSV의 실제 잔여와 비교한다. 새 판정을 하지 않았고, 이 결과로 정한 설정값도 없다. 재현: `.venv/bin/python eval/alignment_cause_check.py`(6-3-5의 CSV `eval/results/alignment/alignment_check_6-3.csv`가 있어야 한다).

```
pairs 504, official chip without MediaPipe face 5, used 499
official-chip eye deviation from template (mean of both eyes, px): median 3.199  p95 8.364

predicted (from official eye deviation) vs measured residual
  rotation_deg (signed)  pearson 0.871  spearman 0.892  slope 0.917  |measured| median 1.096  |measured - predicted| median 0.311
  scale_pct (signed)     pearson 0.939  spearman 0.961  slope 0.898  |measured| median 4.005  |measured - predicted| median 0.969
  translation_px (mag.)  pearson 0.946  spearman 0.946  |measured| median 4.062  predicted median 4.044
  translation vs eye dev pearson 0.861  spearman 0.890

if the eye-deviation part were removed (diagnostic, rotation and scale only):
  rotation_deg median 0.311  p95 1.824
  scale_pct    median 0.969  p95 3.694
```

- 결론: 가설과 맞는다. 공식 정렬본의 눈 편차로 예측한 잔여가 실제 잔여와 강하게 상관한다(회전 0.87, 크기 0.94, 이동 크기 0.95). 기울기도 약 0.9다. 예측분을 빼면 회전과 크기의 중앙값이 6-3-1 한계(1°, 2%) 안으로 들어온다. 큰 잔여의 대부분은 맞추는 점의 선택(두 눈 대 33점)에서 온다.
- 한계: 공식 정렬본의 눈 위치도 MediaPipe로 쟀으므로 MediaPipe의 측정 흔들림이 양쪽에 들어 있다. 이동은 CSV에 크기만 있어 부호로 비교하지 못했다. 예측분을 뺀 값은 판정이 아니며, 새 파이프라인의 성능을 뜻하지 않는다.

#### 6-3-7. 제안: 다점 정렬 (2026-12-03, 제안, 승인 전 구현하지 않음)

dlib의 점 선택 (원 소스 `dlib/image_transforms/interpolation.h`의 `get_face_chip_details`, 2026-12-03 확인):
- 68점 중 17번부터 쓰고, 눈썹(17~26)과 아랫입술(55~59, 65~67)을 뺀다. 턱선(0~16)도 쓰지 않는다. 남는 점은 33개(27~54, 60~64)로, 코, 두 눈, 바깥 입술 윗부분과 입꼬리, 안쪽 입술 윗부분이다.
- 이 점들을 평균 얼굴 모양(padding 반영)에 `find_similarity_transform`으로 맞춘다. 이 함수가 최소제곱(동일 가중)으로 푸는지는 이 파일에서 확인하지 못했다(미확인).
- 눈썹과 아랫입술을 뺀 이유는 소스에 적혀 있지 않다. 표정(눈썹 올림, 입 벌림)의 영향을 줄이기 위한 것으로 추정한다.

템플릿:
- train 분할의 공식 정렬본에 MediaPipe(CPU, 고정 버전과 모델)를 돌려 478점 각각의 평균 위치(x, y)를 정렬본 좌표(200px)로 구한다. 정렬본은 이미 공식 좌표계에 있으므로 단순 평균이 곧 그 좌표계의 템플릿이다.
- 표본: train, 시드 10, 연령대 × 인종 칸마다 최대 100장. 얼굴이 검출되지 않은 정렬본은 빼고 수를 보고한다.
- 결과는 `eval/parity/align_template.json`(생성 파일, 478점 좌표와 만든 표본 정보)에 두고, `align_config.json`에 그 파일의 SHA-256을 고정한다. Python과 브라우저가 같은 파일을 읽는다.

맞춤:
- 새 사진의 MediaPipe 랜드마크 중 아래 부분집합을 템플릿의 같은 점에 최소제곱 유사 변환(회전, 균일 크기, 이동, 반사 없음)으로 맞춘다. S0~S2는 동일 가중, S3는 아래 가중치를 쓴다. 닫힌 해(Umeyama 방식)라 Python과 JavaScript에서 같은 식으로 구현할 수 있다. 보간과 크롭(`warp`)은 지금 그대로 쓴다.
- 맞춤 방향(측정 전 고정, 2026-12-03): dlib과 같이 템플릿 → 사진 방향으로 맞춘 뒤(사진 좌표에서 오차 최소화, dlib 소스의 `find_similarity_transform(chip_points, img_points)`) 역변환해 크롭한다. 반대 방향(사진 → 템플릿)으로 맞추면 잡음이 있는 쪽이 원점이 되어 크기가 작게 추정되는 쏠림(회귀 희석)이 생길 수 있다. 두 점만 쓰는 S0은 정확히 맞으므로 방향과 관계없다.
- 부분집합 후보 (MediaPipe `FaceLandmarksConnections` 그룹 기준, 측정 전 고정):

| 후보 | 점 | 점 수 | 이유 |
|---|---|---|---|
| S0 (현재) | 두 눈 중심(33·133, 362·263 평균) | 2 | 비교용 기준선 |
| S1 (dlib 대응) | 두 눈 윤곽(LEFT_EYE, RIGHT_EYE) + 코(NOSE) + 윗입술(바깥 61,185,40,39,37,0,267,269,270,409,291, 안쪽 78,191,80,81,82,13,312,311,310,415,308) | 32 + 24 + 22 = 78 | dlib 33점과 같은 부위. 눈썹, 아랫입술, 얼굴 윤곽을 뺀다 |
| S2 | 두 눈 윤곽 + 코 | 56 | 입은 표정에 가장 민감하므로 뺐을 때를 비교 |
| S3 (가중 dlib 대응, 2026-12-03 추가) | S1과 같은 78점, 부위별 가중 | 78 | 부위마다 가중치 합이 dlib 33점 중 그 부위의 점 수와 같도록 한다. 동일 가중이면 점이 많은 부위가 지배한다 |

  - S3 가중치: dlib 33점의 부위별 점 수는 두 눈 12(36~47), 코 9(27~35), 윗입술 12(바깥 48~54의 7, 안쪽 60~64의 5)다. 점마다 가중치 = dlib 부위 점 수 / MediaPipe 부위 점 수이므로 두 눈 12/32 = 0.375, 코 9/24 = 0.375, 윗입술 12/22 ≈ 0.545다. 따라서 S1과의 차이는 사실상 윗입술 비중(S1 22/78 ≈ 28%, S3 12/33 ≈ 36%)이다.
  - S3는 개발 표본을 하나도 측정하기 전에 추가했다(기획 담당자 결정).

  - 윗입술·아랫입술 분할은 MediaPipe 입술 연결의 위·아래 경로를 따른 것이다. 두 집합을 합치면 LIPS 40점과 같고 겹치는 점은 없다(확인함).
  - 홍채(468~477)는 dlib에 대응 부위가 없어 넣지 않는다.

개발 규칙:
- 템플릿 제작과 모든 선택(부분집합 등)은 train 분할에서만 한다. train 원본과 train 정렬본을 쓴다.
- val의 시드 0~5 표본은 개발에 쓰지 않는다. val 시드 1은 마지막 6-3 판정에만 쓴다.
- 개발 표본: train, 시드 11, 칸마다 최대 20장(템플릿 표본 시드 10과 겹치지 않게). 6-3과 같은 측정(6-3-1 기하, 6-3-2 SSIM, 6-3-3 MiVOLO)을 후보마다 한다.
- 선택 규칙(측정 전 고정): 개발 표본에서 6-3-1의 세 항목을 모두 통과한 후보 중, 이동·회전·크기 중앙값을 각 한계로 나눠 더한 값이 가장 작은 것을 고른다. 통과한 후보가 없으면 고르지 않고 기획 담당자에게 보고한다.
- train 확인: 고른 후보를 train 시드 12의 새 표본(시드 10, 11과 겹치지 않게)에서 같은 측정으로 다시 확인한다. 통과해야 다음 단계로 간다. 통과의 뜻(측정 전 고정, 2026-12-03): 6-3 판정과 같이 6-3-1, 6-3-2, 6-3-3을 모두 통과하는 것. 6-3-2의 S_ref는 같은 train 이미지의 dlib 재현으로 구하고, 대응 제외는 6-3-0-3의 분리 규칙만 쓴다.
- 표본 크기(승인, 2026-12-03): 템플릿 칸당 100장, 개발과 확인 칸당 20장. 칸이 그보다 작으면 전부 쓰고 실제 장수를 기록한다.
- 최종 판정: val 시드 1, 6-3의 표본 규칙과 기준을 그대로 쓴다. 판정 전에 스크립트, 템플릿 파일, 설정을 커밋한다.
- 시드 1 표본 (결정, 2026-12-03, 기획 담당자): 시드 0 표본 파일을 뺀다. 시드 0 결과로 원인을 찾고 파이프라인을 바꿨기 때문이다. 시드 4 표본 파일은 빼지 않는다. 최종 판정 표본의 칸별 장수를 보고한다.

승인 뒤 할 일 (6-3-7 승인과 train 확인 통과 후):
- `eval/align.py`가 `align_config.json`의 `delegate`를 읽게 한다.
- 브라우저 일치 페이지(`eval/parity/`)에 같은 맞춤을 구현하고, 파이프라인이 바뀌었으므로 6-5를 다시 실행한다.
- 이제부터 판정 실행 전에는 스크립트를 먼저 커밋한다.

#### 6-3-8. train 개발 결과 (2026-12-03, train 분할만 사용)

결과: **S3 선택, train 시드 12 확인 통과.** 이 단계는 판정이 아니다. 최종 판정은 val 시드 1에서 한다. 모든 수치는 Python MediaPipe CPU 경로다.

실행(스크립트 `eval/align_dev.py`, 맞춤 함수 `eval/align.py`의 `similarity_from_points`):
- `.venv/bin/python eval/align_dev.py --template`
- `.venv/bin/python eval/align_dev.py --select`
- `.venv/bin/python eval/align_dev.py --confirm S3`

이미지별 값은 `eval/results/alignment/align_dev_select_seed11.csv`와 `align_dev_confirm_seed12_S3.csv`에 있다(커밋하지 않음).

템플릿 (train 시드 10, 칸당 최대 100장):
- 2,800장을 뽑아 2,763장을 썼다. 37장은 정렬본에서 MediaPipe 얼굴이 검출되지 않았다.
- 100장보다 작은 칸은 전부 썼다: 40대 Others 96, 50대 Asian 91, 50대 Others 45, 60대 Asian 75, 60대 Others 10, 70대 Asian 68, 70대 Black 70, 70대 Indian 37, 70대 Others 2, 80대 Asian 52, 80대 Black 33, 80대 Indian 17, 80대 Others 4. 나머지 22칸은 100장이다.
- 정렬본 사이 점 흩어짐(평균 표준편차 x, y): 눈 3.58, 2.97px, 코 4.65, 3.42px, 윗입술 4.63, 3.62px.
- 템플릿의 두 눈 중심은 (61.84, 60.50), (135.78, 60.40)으로, 기존 두 눈 템플릿 (61.22, 60.75), (136.31, 60.53)과 0.7px 안에서 같다.
- 파일 `eval/parity/align_template.json`, SHA-256 `475c45020c496546bd26bb4ced7abb063a0bd4526d13dc26b59e41a5dacc47be`. `align_config.json`의 `multipoint_template_sha256`에 고정했다.

선택 (train 시드 11, 칸당 최대 20장, 시드 10과 겹치지 않음): 440장을 뽑아 435쌍을 판정했다. 5장은 원본에서 우리 파이프라인이 얼굴을 찾지 못했다.

| 후보 | 이동 중앙값 / p95 (px) | 회전 중앙값 / p95 (°) | 크기 중앙값 / p95 (%) | 6-3-1 | SSIM (≥ 50%) | MiVOLO \|차이\| / 부호 | 점수 |
|---|---|---|---|---|---|---|---|
| S0 | 4.290 / 10.828 | 1.065 / 4.729 | 3.953 / 11.872 | FAIL | 64/434 FAIL | 1.168 / +0.055 FAIL | 5.187 |
| S1 | 1.105 / 2.957 | 0.530 / 1.898 | 0.979 / 3.897 | PASS | 359/434 PASS | 0.818 / +0.075 PASS | 1.572 |
| S2 | 2.138 / 4.776 | 1.015 / 4.134 | 2.416 / 7.017 | FAIL | 157/434 FAIL | 1.041 / +0.011 FAIL | 3.292 |
| S3 | 1.084 / 2.959 | 0.569 / 1.990 | 0.908 / 3.818 | PASS | 360/434 PASS | 0.814 / +0.038 PASS | 1.564 |

- 고정 규칙에 따라 S3를 골랐다. S1과의 점수 차이(0.008)는 아주 작다. 두 후보는 사실상 같은 수준이며, 규칙이 S3를 가리켰을 뿐이다.
- 입을 뺀 S2는 기하 기준을 통과하지 못했다. 윗입술 점이 크기와 회전을 잡는 데 기여하는 것으로 보인다(추정).

확인 (train 시드 12, 칸당 최대 20장, 시드 10, 11과 겹치지 않음): 413장을 뽑아 407쌍을 판정했다. 5장은 얼굴 미검출, 1장은 정합 실패로 뺐다.

```
[S3, train seed 12] n 407
  6-3-1 translation_px  median 1.127 (<= 2.0)  p95 3.261 (<= 5.0)  PASS
  6-3-1 rotation_deg    median 0.514 (<= 1.0)  p95 2.140 (<= 3.0)  PASS
  6-3-1 scale_pct       median 0.903 (<= 2.0)  p95 4.206 (<= 5.0)  PASS
  6-3-2 SSIM: 347 of 407 images >= S_ref - 0.1388 (need >= 50%), median SSIM(ours) 0.9184 >= median S_ref 0.9848 - 0.1388  PASS
  6-3-3 MiVOLO age (ours - official): mean |diff| 0.854 (<= 1.0), mean signed +0.076 (|.| <= 0.5)  PASS

by race (reported only):
  White   n 137  translation median 1.081  |rotation| median 0.512  |scale| median 0.857  age mean |diff| 0.823  signed +0.280
  Black   n  98  translation median 1.165  |rotation| median 0.570  |scale| median 1.135  age mean |diff| 1.059  signed -0.076
  Asian   n  45  translation median 0.992  |rotation| median 0.409  |scale| median 0.835  age mean |diff| 0.823  signed +0.082
  Indian  n  88  translation median 1.227  |rotation| median 0.592  |scale| median 1.060  age mean |diff| 0.751  signed -0.006
  Others  n  39  translation median 1.000  |rotation| median 0.377  |scale| median 0.642  age mean |diff| 0.720  signed -0.077

CONFIRMATION (S3, train seed 12): PASS (geometry PASS, SSIM PASS, age PASS)
```

한계:
- 칸 범위: 시드 10 템플릿 표본이 작은 칸의 train 이미지를 모두 가져갔다. 그래서 시드 11과 12에는 13칸이 비어 있다: 50대 이상 Asian(4칸), 40대 이상 Others(5칸), 70대·80대 Black과 Indian(4칸). 시드 12에서는 40대 Asian(5장)과 60대 Indian(8장)도 작다. 따라서 train 결과는 고령 비백인 얼굴을 거의 다루지 않는다. ~~val 시드 1 판정 표본은 따로 뽑으므로 이 칸들이 들어간다.~~ (바로잡음, 2026-12-03: 틀린 예상이었다. val 시드 1 표본에도 고령 비백인 14칸이 비어 있다. 6-6-3 참고.)
- 인종별 MiVOLO 나이 차이는 Black에서 절댓값 평균 1.059년으로, 전체 기준(1.0년)을 넘는다. 인종별 값은 판정 기준이 아니며 보고만 한다.
- 시드 11의 S0 결과(이동 중앙값 4.29px)는 val 시드 0의 결과(6-3-5, 4.10px)와 비슷하다.

다음(아직 하지 않음):
- `align.py`가 `align_config.json`의 `delegate`를 읽게 한다.
- S3의 점 목록과 가중치를 `align_config.json`에 옮기고, `align.align()`이 S3를 쓰게 한다.
- 브라우저 일치 페이지에 같은 맞춤을 구현하고 6-5를 다시 실행한다.
- `alignment_check.py`를 val 시드 1(시드 0 파일 제외)로 바꾸고 칸별 장수를 출력하게 한다. 스크립트를 커밋한 뒤 판정한다.

### 6-4. 두 선택지 비교와 결정

- 선택지 A: 공식 정렬본으로 학습하고, 브라우저 파이프라인을 공식 정렬 방식에 맞춘다(6-3으로 검증).
- 선택지 B: in-the-wild 원본에 브라우저 파이프라인 자체를 적용해 학습용 크롭을 다시 만든다.

| 기준 | A: 공식 정렬본 유지 | B: 브라우저 파이프라인으로 재생성 |
|---|---|---|
| 학습-서비스 일치 | 근사. 6-3 기준을 통과한 만큼만 보장 | 같은 파이프라인이라 구조적으로 일치. 단, 6-5의 Python-브라우저 일치가 전제 |
| 랜드마크 모델을 바꿀 때 | 정렬 일치 검사만 다시 한다. 통과하면 학습과 모델은 그대로 | 학습 크롭 전체를 다시 만들고 모든 모델을 다시 학습해야 한다 |
| 수용 측정 재실행 비용 | 없음. MiVOLO 수용 결과(4-6-1)를 그대로 쓴다 | 입력 분포가 바뀌므로 MiVOLO 수용 측정을 새 val 크롭으로 다시 해야 한다(측정 전 기준 커밋 절차 포함). 분할도 검출 실패로 바뀌면 다시 만든다 |
| 검출 실패로 인한 데이터 손실 | 없음. 공식 정렬본 23,705장을 그대로 쓴다 | 원본에서 검출에 실패하거나 얼굴이 여럿인 이미지는 빠진다. 정렬본에서는 MediaPipe가 1,000장 중 9장(0.9%)을 놓쳤으나, 원본에서의 실패율은 미측정이다. 얼굴이 여럿이면 어느 얼굴이 레이블의 주인인지 정할 방법이 필요하다. 손실이 연령대·인종별로 고르지 않으면 이미 작은 칸(고령, 비백인)이 더 줄어든다 |
| 문헌 베이스라인(CAAE 등)과의 비교 | 문헌이 쓰는 공식 정렬본과 같아 비교가 쉽다 | 입력이 문헌과 달라 수치를 문헌과 직접 비교하기 어렵다. 우리 베이스라인끼리는 같은 크롭으로 다시 학습하므로 내부 비교는 유지된다 |
| 원본 필요 | 검증에만 필요 | 학습 데이터 생성에 필요 |

- 결정 (2026-12-02, 기획 담당자): **선택지 A**(공식 정렬본으로 학습, 브라우저 파이프라인을 공식 정렬 방식에 맞춤), 랜드마크 모델은 **MediaPipe Face Landmarker**.
- 결정은 기획 담당자가 하고, 프론트엔드 담당자는 서비스 쪽 구현과 테스트를 맡는다.
- 근거 (기획 담당자 확인, 2026-12-02):
  - A의 전제였던 두 추론(정렬본 레시피, 파일 대응)이 6-3-0에서 사실로 확인되었다.
  - A는 MiVOLO 수용 결과(4-6-1)와 기존 분할을 그대로 쓰고, 데이터 손실이 없으며, 문헌 베이스라인과 비교하기 쉽다.
  - 선택지 B의 단점: 랜드마크 모델을 바꿀 때마다 학습 크롭을 다시 만들고 모든 모델을 다시 학습해야 한다. 또 검출 실패로 고령과 비백인 표본이 빠질 수 있다(이미 작은 칸이다).
  - MediaPipe Face Landmarker는 모델 카드상 Apache-2.0이고(6-2-1), 같은 모델을 Python과 브라우저에서 쓸 수 있으며, 정렬본에서 눈 템플릿을 이미 측정했다. dlib 68점 모델은 브라우저 실행이 불확실하고 상업 사용 불가 조건이 있어 검증 전용으로 둔다.
- 다음 순서: 6-5(Python-브라우저 일치)를 먼저 하고, 그 뒤 6-3(정렬 일치도)을 측정한다.

### 6-5. Python-브라우저 일치 단계 (기준은 제안, MediaPipe Face Landmarker에 적용)

Python에서 한 검증이 브라우저에도 적용되려면, 두 환경이 같은 입력에서 같은 랜드마크와 같은 크롭을 내야 한다.

- 같은 것을 고정한다: 모델 파일(SHA-256 기록), 런타임 버전(예: MediaPipe는 Python `mediapipe==1.2.3`과 웹 `@mediapipe/tasks-vision@1.2.3`), 정렬 코드의 템플릿 좌표와 보간 방식.
- 입력 이미지 디코딩 차이를 없앤다: 브라우저와 PIL의 JPEG 디코더 결과가 다를 수 있으므로, 비교용 입력은 무손실(PNG)로 바꾸거나 디코딩된 RGB 배열을 그대로 넘긴다.
- 표본: 6-3과 겹치지 않는 고정 시드 표본(예: val 시드 3, 30장). 이미지는 로컬에서만 읽고 어디에도 올리지 않는다.
- 비교 항목과 기준(제안):
  - 랜드마크: 정렬에 쓰는 점의 좌표 차이를 IOD로 나눈 값의 중앙값 ≤ 0.5%, 최댓값 ≤ 2%. 모델 자체 오차(재검출 모드 3.24% IOD)보다 충분히 작아야 한다.
  - 크롭: 같은 크기에서 픽셀 평균 절대 차이 ≤ 1/255 수준(8비트 한 단계 이하)의 중앙값.
- 브라우저는 WASM과 GPU 경로를 모두 잰다. GPU delegate가 WebGL인지 WebGPU인지 미확인이라 둘 다 확인 대상이다.
- 이 단계를 통과하지 못하면 Python에서 한 6-3 결과를 브라우저 결과로 간주하지 않는다.

#### 6-5-1. 준비 (2026-12-02, 아직 실행하지 않음)

고정값 (`eval/parity/align_config.json` 한 파일에 두고 Python과 브라우저가 같이 읽는다):
- 모델 파일: `ml/models/face_landmarker.task`, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. Python과 브라우저 모두 실행 전에 해시를 확인하고, 다르면 멈춘다.
- 런타임: Python `mediapipe==1.2.3`(`eval/requirements-alignment.txt`), 웹 `@mediapipe/tasks-vision@1.2.3`(jsDelivr에서 버전 고정으로 불러옴).
- 파이프라인: 얼굴 1개 검출, 눈 중심 = 눈 양 끝점 평균(왼쪽 33, 133 / 오른쪽 362, 263), 템플릿 왼쪽 눈 (61.22, 60.75), 오른쪽 눈 (136.31, 60.53), 크기 200px. 템플릿은 정렬본 991장에서 잰 MediaPipe 눈 중심 평균이다(`eval/landmark_stats.py`).
- 워프: 두 눈으로 정해지는 유사 변환, bilinear, 픽셀 중심은 i + 0.5, 원본 밖은 검정, 반올림은 floor(x + 0.5). cv2 대신 직접 구현해 JS와 같은 계산을 한다.

구현:
- Python: `eval/align.py`(파이프라인), `eval/parity.py`(표본 내보내기, Python 실행, 비교).
- 브라우저: `eval/parity/index.html`, `eval/parity/parity.js`. 제품 UI(`web/`)와 분리된 검증 전용 페이지다. 프론트엔드 담당자가 나중에 같은 파이프라인을 제품에 통합한다.
- 브라우저는 CPU(WASM)와 GPU delegate를 각각 실행한다. GPU 쪽 실제 백엔드(WebGL 또는 WebGPU)는 라이브러리가 알려 주지 않아, WebGL 렌더러 문자열과 `navigator.gpu` 유무를 결과에 함께 기록한다.
- 입력 디코딩: Python은 PIL, 브라우저는 `createImageBitmap(..., { colorSpaceConversion: "none" })`로 같은 무손실 PNG를 읽는다.

준비 중 확인한 것:
- `eval/align.py` 자체 검사: 두 눈이 템플릿으로 정확히 옮겨지고, 항등 변환이 원본을 그대로 돌려준다.
- 정렬본 한 장을 정렬한 뒤 다시 검출한 눈 위치는 (60.66, 60.79), (137.42, 60.69)로, 템플릿과 약 1px 안에서 맞았다.
- JS 워프와 Python 워프를 Node로 같은 합성 이미지에 돌린 결과, 변환 파라미터와 120,000개 출력값이 모두 같았다. 남는 차이의 원인은 랜드마크 검출(런타임, delegate)과 디코딩뿐이다.
- 표본: val 시드 3에서 원본이 있는 30장, 6-3 표본(시드 0)과 겹치지 않게 뽑아 `eval/results/parity/inputs/`에 PNG로 내보냈다(커밋 제외). Python 쪽은 30장 모두 얼굴을 검출했다.

브라우저 결과를 Python으로 가져오는 방법 (제안):
1. 저장소 루트에서 `python3 -m http.server 8000`을 실행하고 `http://localhost:8000/eval/parity/`를 연다. 로컬 서버라 이미지가 밖으로 나가지 않는다.
2. 페이지에서 `eval/results/parity/inputs` 폴더를 고르고 CPU, GPU 버튼을 누른다. 페이지가 결과를 JSON 파일(랜드마크 478점, 200px 크롭 원시 RGB의 base64, 브라우저와 GPU 정보)로 내려받게 한다.
3. 내려받은 파일을 `eval/results/parity/browser_*.json`으로 옮긴다.
4. `.venv/bin/python eval/parity.py --compare`로 Python 결과와 비교한다. 브라우저와 기기마다 파일을 하나씩 두면 한 번에 모두 비교한다.

#### 6-5-2. macOS 결과 (2026-12-02, 기준 그대로 판정)

실행: 사용자가 macOS(Apple M4)의 Chrome 158과 Safari 27.2에서 CPU, GPU 경로를 각각 실행했다. 각 결과 파일의 `userAgent`와 `delegate`가 파일 이름(`browser_{chrome,safari}_{cpu,gpu}.json`)과 일치하는 것을 확인했다. 네 파일 모두 모델 해시 일치, tasks-vision 1.2.3, 30장 모두 얼굴 검출.

`.venv/bin/python eval/parity.py --compare` 출력 (UA 줄 생략 없이 그대로):

```
browser_chrome_cpu.json: delegate CPU, tasks-vision 1.2.3, model hash ok True
  Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36
  compared 30, missing on either side 0
  eye-corner landmark diff / IOD: median 0.002 % (<= 0.5), max 0.028 % (<= 2.0)
  all-landmark diff / IOD (median per image), median over images: 0.001 % (reported only)
  crop mean abs pixel diff: median 0.004 (<= 1.0), max 0.091
  RESULT: PASS

browser_chrome_gpu.json: delegate GPU, tasks-vision 1.2.3, model hash ok True
  Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36
  compared 30, missing on either side 0
  eye-corner landmark diff / IOD: median 1.310 % (<= 0.5), max 2.877 % (<= 2.0)
  all-landmark diff / IOD (median per image), median over images: 1.077 % (reported only)
  crop mean abs pixel diff: median 2.945 (<= 1.0), max 7.246
  RESULT: FAIL

browser_safari_cpu.json: delegate CPU, tasks-vision 1.2.3, model hash ok True
  Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15
  compared 30, missing on either side 0
  eye-corner landmark diff / IOD: median 0.002 % (<= 0.5), max 0.028 % (<= 2.0)
  all-landmark diff / IOD (median per image), median over images: 0.001 % (reported only)
  crop mean abs pixel diff: median 0.004 (<= 1.0), max 0.091
  RESULT: PASS

browser_safari_gpu.json: delegate GPU, tasks-vision 1.2.3, model hash ok True
  Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15
  compared 30, missing on either side 0
  eye-corner landmark diff / IOD: median 1.310 % (<= 0.5), max 2.877 % (<= 2.0)
  all-landmark diff / IOD (median per image), median over images: 1.077 % (reported only)
  crop mean abs pixel diff: median 2.945 (<= 1.0), max 7.246
  RESULT: FAIL
```

| 브라우저 | 경로 | 판정 |
|---|---|---|
| Chrome 158 | CPU (WASM) | PASS |
| Chrome 158 | GPU | FAIL (눈 랜드마크 중앙값 1.310%, 최대 2.877%, 크롭 차이 중앙값 2.945) |
| Safari 27.2 | CPU (WASM) | PASS |
| Safari 27.2 | GPU | FAIL (같은 수치) |

- 결과 파일끼리 대조: Chrome GPU와 Safari GPU는 랜드마크 최대 차이 0px, 크롭 30장 모두 같다. Chrome CPU와 Safari CPU도 서로 완전히 같다. 같은 브라우저의 CPU와 GPU 사이 랜드마크 최대 차이는 6.62px다.
- 두 브라우저의 GPU 결과가 비트 단위로 같은 이유는 확인하지 않았다. WebGL 렌더러 문자열은 Chrome이 "ANGLE (Apple, ANGLE Metal Renderer: Apple M4)", Safari가 "Apple GPU"로 서로 다르게 기록되었다. 파일의 기록 시각과 UA도 서로 달라 같은 파일을 복사한 것은 아니다.
- 따라서 macOS에서는 CPU 경로만 6-5를 통과했다. 6-3을 Python에서 측정한 결과는 CPU 경로의 브라우저 결과로만 간주할 수 있다. GPU 경로를 쓸지, 쓴다면 어떻게 할지는 기획 담당자가 정한다.
- iPhone: HTTPS로 배포한 뒤 확인한다. 일반 http LAN 접속에서는 secure context가 아니어서 GPU 기능이 꺼질 수 있다. 확인 항목:
  - CPU 경로의 6-5 일치(같은 30장, 같은 기준).
  - iPhone에서 랜드마크 검출 시간(CPU). 휴대폰에서의 CPU 비용은 아직 측정하지 않았다.

#### 6-5-3. 결정: 랜드마크 검출은 CPU delegate만 쓴다 (2026-12-02, 기획 담당자)

- 결정: 얼굴 랜드마크 검출(MediaPipe Face Landmarker)은 CPU delegate로만 실행한다. 생성기는 계속 WebGPU를 쓴다.
- 이유: 랜드마크 검출은 사진마다 한 번만 하고 타임랩스 프레임마다 하지 않으므로 GPU로 얻는 속도 이득이 작다. 그리고 6-5를 통과한 것은 CPU 경로뿐이다.
- 고정: `eval/parity/align_config.json`에 `"delegate": "CPU"`와 프론트엔드 담당자용 안내를 넣었다. 제품은 랜드마크 검출기를 `baseOptions.delegate = "CPU"`로 만들어야 한다.
- 추론(확인 안 됨): Chrome GPU와 Safari GPU 결과가 비트 단위로 같고, 두 브라우저의 CPU 결과도 서로 같았다. 따라서 GPU 경로의 차이는 브라우저보다 GPU 계산 자체(정밀도나 연산 구현)에서 오는 것으로 보인다.

#### 6-5-4. S3 파이프라인으로 6-5 다시 실행 (2026-12-03, 준비 완료, 브라우저 결과 대기)

파이프라인이 두 눈 맞춤(S0)에서 S3로 바뀌었으므로 6-5를 다시 실행한다. 기준과 표본(val 시드 3, 30장)은 6-5 그대로다. 이 표본은 파이프라인 선택에 쓰지 않았고, Python과 브라우저의 일치를 확인하는 데만 쓴다.

바뀐 것:
- `align_config.json`: `fit_name: "S3"`와 `fit_regions`(부위별 점 목록과 dlib 점 수)를 넣었다. 점마다 가중치는 dlib 점 수 / 그 부위 점 개수다. Python과 JS가 같은 식으로 계산한다. 두 눈 템플릿은 S0 비교와 IOD 정규화용으로 남겼다.
- `eval/align.py`: `align()`의 기본이 S3다. 템플릿 파일 해시를 불러올 때 확인한다. 랜드마크 검출기는 설정의 `delegate`(CPU)로 만든다. 명시한 CPU와 이전 기본값(지정 안 함)은 6-5 입력 30장에서 478점 모두 차이가 0이었다.
- 설정의 S3 점 목록과 가중치는 train에서 고른 `eval/align_dev.py`의 S3와 정확히 같다(비교 확인).
- 브라우저 페이지(`eval/parity/`): 템플릿 파일을 불러와 해시를 확인하고, 같은 가중 최소제곱 맞춤을 한다. CPU 경로만 남겼다(실행 버튼 하나, 설정의 `delegate`). 결과 파일 이름은 `browser_S3_cpu_<시각>.json`이고, 메타에 `pipeline`과 템플릿 해시를 기록한다.
- `eval/parity.py`:
  - Python 결과를 `python_S3.npz`로 저장한다. 이전 S0 결과 `python.npz`는 덮어쓰지 않는다.
  - `--compare`는 메타의 `pipeline`이 현재 `fit_name`과 같은 브라우저 파일만 비교한다. 이전 S0 파일 4개는 건너뛰었다고 출력한다.
- 랜드마크 기준의 점: 6-5 기준은 "정렬에 쓰는 점"이다. S0에서는 눈 끝점 4개였고, S3에서는 맞춤에 쓰는 78점이다. 이미지마다 78점 중 최대 차이를 IOD로 나눠 같은 한계(중앙값 0.5%, 최댓값 2%)와 비교한다. 점이 많아져 S0 때보다 엄격하다. 측정 전에 정했다.

브라우저 전 확인:
- Python: 30장 모두 얼굴을 찾아 `eval/results/parity/python_S3.npz`를 만들었다.
- JS 맞춤과 워프를 Node에서 Python 랜드마크와 원본 픽셀에 그대로 돌렸다. 30장에서 변환 파라미터의 상대 차이는 최대 9.05e-14, 200px 크롭 3,600,000바이트 중 다른 바이트는 0이었다. 따라서 브라우저와 Python의 차이는 랜드마크 검출과 디코딩에서만 생길 수 있다.

실행 방법: 6-5-1과 같다. Chrome과 Safari에서 페이지를 열어 `eval/results/parity/inputs`를 고르고 Run을 누른다. 내려받은 파일을 `eval/results/parity/`에 두고 `.venv/bin/python eval/parity.py --compare`로 비교한다.

#### 6-5-5. val 시드 1 판정에 더할 보고 항목 (2026-12-03, 기획 담당자, 판정 기준 아님)

판정 스크립트를 커밋하기 전에 아래 보고를 넣는다. 보고만 하고 판정 기준은 바꾸지 않는다.
- 연령대 × 인종 칸별 잔여(이동, |회전|, |크기|)의 중앙값과 95 백분위수. train 개발 표본에는 고령 비백인 13칸이 비어 있어, 시드 1이 그 칸들을 처음 확인하는 자리다. 전체 중앙값이 나쁜 칸을 가릴 수 있다.
- 인종별 MiVOLO 예측 나이 차이(절댓값 평균, 부호 있는 평균). train 시드 12에서 Black이 1.059년으로 1.0년을 넘었다.
- 최종 판정 표본의 칸별 장수(6-3-7 결정).

#### 6-5-6. S3 macOS 결과 (2026-12-03, 기준 그대로 판정)

판정: **Chrome CPU, Safari CPU 모두 통과.** S3 파이프라인에서 Python의 6-3 측정을 브라우저 CPU 경로의 결과로 볼 수 있다(macOS 한정, iPhone은 HTTPS 배포 뒤 확인).

브라우저는 결과 파일에 기록된 UA로 구분했다. 파일 이름은 바꾸지 않았다.

| 파일 | 브라우저 (UA) |
|---|---|
| `browser_S3_cpu_1796260363209.json` | Chrome 158 (`AppleWebKit/537.36 ... Chrome/158.0.0.0`) |
| `browser_S3_cpu_1796260380967.json` | Safari 27.2 (`AppleWebKit/605.1.15 ... Version/27.2 Safari/605.1.15`) |

`.venv/bin/python eval/parity.py --compare` 출력(두 파일 같은 값):

```
  compared 30, missing on either side 0
  fit-point landmark diff / IOD (78 points, max per image): median 0.003 % (<= 0.5), max 0.028 % (<= 2.0)
  all-landmark diff / IOD (median per image), median over images: 0.001 % (reported only)
  crop mean abs pixel diff: median 0.003 (<= 1.0), max 0.034
  RESULT: PASS
```

- 두 파일 모두 `pipeline` S3, 템플릿 해시 일치, 모델 해시 일치, tasks-vision 1.2.3, delegate CPU다.
- Chrome과 Safari의 결과는 서로 같다(랜드마크 최대 차이 0px, 크롭 30장 모두 같음). 6-5-2의 CPU 결과와 같은 양상이다.
- 이전 S0 결과 파일 4개는 비교에서 건너뛰었다.

### 6-6. val 시드 1 판정 (6-3 재판정, S3)

#### 6-6-1. 실행 규칙 (2026-12-03, 기획 담당자, 시드 1 실행 전 기록)

- 실행: `.venv/bin/python eval/alignment_check.py`(기본값이 val 시드 1, 시드 0 파일 제외). 스크립트를 커밋한 뒤에 실행한다.
- 실행이 지표를 하나도 출력하기 전에 오류로 멈추면, 버그를 고치고 다시 실행해도 된다. 이때 오류 내용, 고친 내용, 다시 실행한 사실을 이 절에 기록한다.
- 지표를 출력하기 전에 하는 수정은 실행을 멈추게 한 버그에만 한정한다. 파이프라인, 표본, 기준은 바꾸지 않는다.
- 지표를 하나라도 출력한 뒤 멈추면, 고치지 않고 멈춰서 기획 담당자에게 보고한다.
- 여기서 지표는 표본 장수와 제외 수가 아니라 6-3-1, 6-3-2, 6-3-3 값과 보고용 칸별·인종별 값을 말한다.

#### 6-6-2. 판정 스크립트 검증 (2026-12-03, val 데이터 사용 안 함)

- 방법: `alignment_check.py`에 `--train-seed12` 옵션을 넣어, 6-3-8 확인 표본(train 시드 12, 시드 10, 11과 겹치지 않음)에 그대로 실행했다. 기본값은 계속 val 시드 1(시드 0 파일 제외)이다.
- 실행: `.venv/bin/python eval/alignment_check.py --train-seed12`. 결과는 `eval/results/alignment/alignment_check_train_seed12.csv`(커밋하지 않음)에 저장된다.
- 결과: 6-3-8에 기록한 값과 모두 같다. 차이는 없다.
  - 표본: 413장 추출, 407쌍 판정. 제외는 얼굴 미검출 5, 정합 실패 1.
  - 이동 1.127 / 3.261px, 회전 0.514 / 2.140°, 크기 0.903 / 4.206%(중앙값 / p95).
  - SSIM 347/407, 중앙값 0.9184, S_ref 중앙값 0.9848.
  - MiVOLO 0.854 / +0.076년, 인종별 값(Black 1.059 등)도 같다.
- 쌍 단위: 407쌍 모두 이동, 회전, 크기, SSIM, S_ref, 두 예측 나이가 `align_dev_confirm_seed12_S3.csv`와 저장 자릿수에서 같다.
- 새로 추가한 보고(칸별 장수, 칸별 잔여, 인종별 나이 차이)도 이 실행에서 오류 없이 출력되었다.

#### 6-6-3. val 시드 1 판정 결과 (2026-12-03, 기준 그대로 판정)

판정: **통과.** 6-3-1(기하, 주 기준), 6-3-2(SSIM 안전장치), 6-3-3(MiVOLO 나이)를 모두 통과했다. 진단 부분집합도 모두 통과했다.

- 이 결과는 **macOS의 브라우저 CPU 경로**를 나타낸다. Python MediaPipe 1.2.3 CPU로 측정했고, S3 파이프라인은 Chrome과 Safari의 CPU 경로에서 6-5를 통과했다(6-5-6). iPhone 확인은 HTTPS 배포 뒤로 남아 있다(6-5-2의 확인 항목).
- 실행: `.venv/bin/python eval/alignment_check.py`(기본값). 커밋 `61048a3`(스크립트는 `6fedadf`에서 커밋됨)에서 작업 트리에 변경이 없는 상태로 실행했다. 스크립트 SHA-256은 `0385808aa9769320e810ed302167b69826cfa97e47ba227ffd29cfd60a8ae3c0`이다.
- 6-6-1 규칙: 실행은 오류 없이 한 번에 끝났다. 수정하거나 다시 실행한 것은 없다.
- 이미지별 값: `eval/results/alignment/alignment_check_6-3_seed1.csv`(커밋하지 않음).

출력 그대로(MediaPipe·torch 경고 줄 제외):

```
6-3 alignment check: our pipeline (S3, MediaPipe CPU, represents the browser CPU path) vs official chips
sample: val seed 1, seed 0 files excluded, up to 20 per decade x race: 356 drawn, 350 judged
  per cell (judged / drawn): 20s Asian: 20/20, 20s Black: 20/20, 20s Indian: 20/20, 20s Others: 20/20, 20s White: 18/20, 30s Asian: 20/20, 30s Black: 19/20, 30s Indian: 19/20, 30s Others: 8/8, 30s White: 20/20, 40s Black: 20/20, 40s Indian: 20/20, 40s White: 20/20, 50s Black: 11/11, 50s Indian: 20/20, 50s White: 20/20, 60s White: 19/20, 70s White: 19/20, 80s White: 17/17
  excluded (no face (our pipeline)): 6  20s White: 2, 30s Black: 1, 30s Indian: 1, 60s White: 1, 70s White: 1
  pairs without dlib S_ref (no dlib face; kept for geometry and age, left out of SSIM): 0

[all judged pairs] n 350
  6-3-1 translation_px  median 1.018 (<= 2.0)  p95 3.061 (<= 5.0)  PASS
  6-3-1 rotation_deg    median 0.483 (<= 1.0)  p95 1.795 (<= 3.0)  PASS
  6-3-1 scale_pct       median 0.833 (<= 2.0)  p95 3.463 (<= 5.0)  PASS
  6-3-2 SSIM: 298 of 350 images >= S_ref - 0.1388 (need >= 50%), median SSIM(ours) 0.9228 >= median S_ref 0.9847 - 0.1388  PASS
  6-3-3 MiVOLO age (ours - official): mean |diff| 0.764 (<= 1.0), mean signed +0.122 (|.| <= 0.5)  PASS

RESULT (all judged pairs): geometry PASS (primary), SSIM guard PASS, MiVOLO age PASS

DIAGNOSTIC (not judged): pairs whose dlib reproduction is within all three 6-3-0 limits

[diagnostic subset] n 130
  6-3-1 translation_px  median 0.897 (<= 2.0)  p95 2.047 (<= 5.0)  PASS
  6-3-1 rotation_deg    median 0.401 (<= 1.0)  p95 1.402 (<= 3.0)  PASS
  6-3-1 scale_pct       median 0.777 (<= 2.0)  p95 2.767 (<= 5.0)  PASS
  6-3-2 SSIM: 114 of 130 images >= S_ref - 0.1388 (need >= 50%), median SSIM(ours) 0.9384 >= median S_ref 0.9908 - 0.1388  PASS
  6-3-3 MiVOLO age (ours - official): mean |diff| 0.773 (<= 1.0), mean signed +0.126 (|.| <= 0.5)  PASS

Residual by decade x race (reported only, not a criterion):
  20s Asian   n  20  translation px median 0.938 p95 2.129  |rotation| deg median 0.392 p95 1.863  |scale| % median 0.770 p95 4.634
  20s Black   n  20  translation px median 1.057 p95 2.595  |rotation| deg median 0.471 p95 1.613  |scale| % median 1.254 p95 3.281
  20s Indian  n  20  translation px median 1.129 p95 2.277  |rotation| deg median 0.713 p95 1.418  |scale| % median 0.660 p95 2.725
  20s Others  n  20  translation px median 1.363 p95 4.583  |rotation| deg median 0.762 p95 1.828  |scale| % median 1.064 p95 3.423
  20s White   n  18  translation px median 1.139 p95 2.936  |rotation| deg median 0.299 p95 3.145  |scale| % median 0.940 p95 2.873
  30s Asian   n  20  translation px median 0.795 p95 2.004  |rotation| deg median 0.363 p95 0.915  |scale| % median 0.445 p95 2.392
  30s Black   n  19  translation px median 1.141 p95 2.811  |rotation| deg median 0.586 p95 1.334  |scale| % median 1.389 p95 3.413
  30s Indian  n  19  translation px median 0.947 p95 2.257  |rotation| deg median 0.225 p95 1.002  |scale| % median 0.678 p95 2.273
  30s Others  n   8  translation px median 0.731 p95 1.301  |rotation| deg median 0.444 p95 0.973  |scale| % median 0.660 p95 1.179
  30s White   n  20  translation px median 1.155 p95 3.624  |rotation| deg median 0.589 p95 2.130  |scale| % median 1.037 p95 3.435
  40s Black   n  20  translation px median 0.946 p95 6.275  |rotation| deg median 0.827 p95 2.753  |scale| % median 0.643 p95 6.315
  40s Indian  n  20  translation px median 0.827 p95 4.286  |rotation| deg median 0.447 p95 1.791  |scale| % median 0.632 p95 2.706
  40s White   n  20  translation px median 0.846 p95 2.317  |rotation| deg median 0.482 p95 1.707  |scale| % median 0.920 p95 3.379
  50s Black   n  11  translation px median 1.046 p95 3.005  |rotation| deg median 0.305 p95 0.979  |scale| % median 0.371 p95 2.818
  50s Indian  n  20  translation px median 1.316 p95 2.844  |rotation| deg median 0.943 p95 1.532  |scale| % median 1.143 p95 3.631
  50s White   n  20  translation px median 0.911 p95 1.667  |rotation| deg median 0.263 p95 1.517  |scale| % median 0.576 p95 2.238
  60s White   n  19  translation px median 0.924 p95 1.656  |rotation| deg median 0.588 p95 1.664  |scale| % median 0.983 p95 2.284
  70s White   n  19  translation px median 1.010 p95 3.177  |rotation| deg median 0.437 p95 1.524  |scale| % median 0.909 p95 2.476
  80s White   n  17  translation px median 1.839 p95 2.835  |rotation| deg median 0.727 p95 2.966  |scale| % median 1.100 p95 7.000

MiVOLO age difference (ours - official) by race (reported only):
  White   n 133  mean |diff| 0.701  mean signed +0.181
  Black   n  70  mean |diff| 0.626  mean signed -0.025
  Asian   n  40  mean |diff| 0.785  mean signed +0.273
  Indian  n  79  mean |diff| 0.968  mean signed +0.142
  Others  n  28  mean |diff| 0.798  mean signed -0.059

MiVOLO age difference by decade x race (reported only):
  20s Asian   n  20  mean |diff| 0.824  mean signed +0.393
  20s Black   n  20  mean |diff| 0.573  mean signed -0.079
  20s Indian  n  20  mean |diff| 0.697  mean signed +0.264
  20s Others  n  20  mean |diff| 0.873  mean signed -0.188
  20s White   n  18  mean |diff| 0.522  mean signed +0.113
  30s Asian   n  20  mean |diff| 0.746  mean signed +0.153
  30s Black   n  19  mean |diff| 0.577  mean signed +0.040
  30s Indian  n  19  mean |diff| 0.903  mean signed +0.063
  30s Others  n   8  mean |diff| 0.610  mean signed +0.263
  30s White   n  20  mean |diff| 0.707  mean signed +0.003
  40s Black   n  20  mean |diff| 0.590  mean signed -0.011
  40s Indian  n  20  mean |diff| 0.798  mean signed +0.070
  40s White   n  20  mean |diff| 0.509  mean signed -0.011
  50s Black   n  11  mean |diff| 0.874  mean signed -0.066
  50s Indian  n  20  mean |diff| 1.472  mean signed +0.167
  50s White   n  20  mean |diff| 0.483  mean signed -0.232
  60s White   n  19  mean |diff| 1.061  mean signed +0.824
  70s White   n  19  mean |diff| 0.835  mean signed +0.101
  80s White   n  17  mean |diff| 0.817  mean signed +0.541
wrote /Users/m2nwo079/Desktop/browser-face-aging/eval/results/alignment/alignment_check_6-3_seed1.csv
```

칸 범위의 한계:
- val 분할에는 33칸이 있지만 판정 표본에는 19칸만 들어갔다. 비어 있는 14칸: 40대 Asian, 40대 Others, 50대 Asian, 50대 Others, 60대 Asian, 60대 Black, 60대 Indian, 60대 Others, 70대 Asian, 70대 Black, 70대 Indian, 80대 Asian, 80대 Black, 80대 Indian.
- 원인: 이 14칸의 val 이미지는 모두 20장 이하라 시드 0 표본에 전부 들어갔다. 시드 0 파일을 빼기로 했으므로(6-3-7) val에서 이 칸에 남는 이미지가 없다. 결정 당시 이 결과를 확인하지 않았다.
- 따라서 6-5-5에서 기대한 "고령 비백인 칸의 첫 확인"은 이루어지지 않았다. 이 칸들은 train 개발(6-3-8)에서도, val 시드 1 판정에서도 S3로 측정되지 않았다. 이 칸들에서 S3가 측정된 적은 없다. 시드 0 표본에서 측정한 것은 S0(두 눈) 파이프라인이다.
- 보고용 칸별 값에서 6-3-1 한계를 넘은 값(판정 기준 아님): 40대 Black의 이동 p95 6.275px(한계 5.0), 크기 p95 6.315%(한계 5.0), 80대 White의 크기 p95 7.000%(한계 5.0), 20대 White의 회전 p95 3.145°(한계 3.0). 모든 칸의 중앙값은 한계 안이다. 칸당 20장 이하라 p95는 상위 한두 장으로 정해진다.
- 인종별 MiVOLO 나이 차이는 모두 1.0년 아래다(Indian 0.968년이 가장 크다). train 시드 12에서 1.059년이던 Black은 0.626년이다. 칸별로는 50대 Indian 1.472년, 60대 White 1.061년이 1.0년을 넘었다.

#### 6-6-4. 비어 있던 14칸의 S3 보충 측정 (2026-12-03, 기획 담당자 결정, 측정 전 기록)

- 목적: 6-6-3에서 비어 있던 고령 비백인 14칸을 S3로 잰다. 6-3 판정(6-6-3, 통과)은 바꾸지 않는다.
- 상태: **보고만 한다. 판정이 아니다.**
- 표본: 그 14칸에 속한 val 시드 0 표본 파일 전부. 이 칸들은 val 이미지가 모두 시드 0 표본에 들어 있으므로 곧 그 칸의 val 이미지 전부다. 칸별 장수: 40대 Asian 16, 40대 Others 12, 50대 Asian 12, 50대 Others 6, 60대 Asian 10, 60대 Black 20, 60대 Indian 16, 60대 Others 1, 70대 Asian 8, 70대 Black 9, 70대 Indian 5, 80대 Asian 7, 80대 Black 4, 80대 Indian 2(합계 128).
- 주의:
  - 시드 0은 두 눈 맞춤(S0)의 실패 원인을 찾는 데 쓰였다(6-3-6).
  - 그러나 S3의 점, 가중치, 템플릿은 train에서만 정했다(6-3-7, 6-3-8). 따라서 오염은 제한적이다.
  - train 이미지는 쓸 수 없다. 템플릿(시드 10)이 이 칸들의 train 이미지를 모두 썼기 때문이다.
  - test 분할은 최종 모델 보고용으로 남겨 둔다.
- 규칙(측정 전 고정): 어떤 칸의 이동, 회전, 크기 중앙값 중 하나라도 6-3-1의 중앙값 한계(2.0px, 1.0°, 2.0%)를 넘으면, 그 칸을 모든 보고에서 "alignment low confidence"로 표시한다. 평가 모델이 70대와 80대를 낮은 신뢰도로 표시하는 것과 같은 방식이다. 모든 값 옆에 칸별 n을 함께 적는다.
- 비교: 같은 파일의 이전 두 눈(S0) 결과(6-3-5의 CSV)를 칸별로 나란히 보고한다.
- 기록 정정: 시드 1 표본에서 시드 0 파일을 빼는 안은 Claude가 6-3-7에서 제안했고, 기획 담당자가 결정했다. 그 결정이 작은 칸에 미치는 영향은 결정 전에 두 쪽 모두 확인하지 않았다. 6-6-3에 "결정 당시 이 결과를 확인하지 않았다"고만 적은 것을 이렇게 바로잡는다.
- 스크립트: `eval/alignment_supplement.py`. 측정은 `eval/alignment_check.py`의 `measure()`를 그대로 쓴다. 이 함수는 판정 스크립트의 측정 반복문을 동작 변경 없이 함수로 옮긴 것이다. 실행 전에 커밋한다.
- 측정 전 확인(측정값을 보지 않음):
  - 표본 선택만 실행했다. 시드 1 표본에 없는 칸이 위 14칸과 정확히 같고, 시드 0 표본이 그 칸의 val 이미지를 모두 담고 있다(128장, 칸별 장수도 위와 같다).
  - 함수로 옮긴 뒤 `alignment_check.py --train-seed12`를 다시 실행했다. 이미지별 CSV가 옮기기 전과 바이트 단위로 같았다.

#### 6-6-5. 14칸 S3 보충 측정 결과 (2026-12-03, 보고만, 판정 아님)

- 6-3 판정(6-6-3, 통과)은 바뀌지 않는다. 규칙은 6-6-4에 측정 전 고정한 그대로 적용했다.
- 실행: `.venv/bin/python eval/alignment_supplement.py`, 커밋 `ad42372`, 작업 트리 변경 없음. 스크립트 SHA-256 `f95b37d97958f01bdfea836c50d4a10078f4e737c5da1caa5f035a714f4a8ee9`(`alignment_check.py`는 `de41b04d94ae35431b91873405531ec4a74de6fc8b9bdf159b7c999aedb77180`). 오류 없이 한 번에 끝났다.
- 결과는 macOS 브라우저 CPU 경로를 나타낸다(6-5-6). 이미지별 값: `eval/results/alignment/alignment_supplement_14cells.csv`(커밋하지 않음).

출력 그대로(MediaPipe·torch 경고 줄 제외):

```
6-6-4 supplementary measurement (reporting only, not a judgement): S3 on the 14 cells empty in val seed 1
sample: val seed 0 files in those cells: 128 drawn, 126 measured with S3
  per cell (measured / drawn): 40s Asian: 16/16, 40s Others: 12/12, 50s Asian: 12/12, 50s Others: 6/6, 60s Asian: 10/10, 60s Black: 20/20, 60s Indian: 16/16, 60s Others: 1/1, 70s Asian: 8/8, 70s Black: 7/9, 70s Indian: 5/5, 80s Asian: 7/7, 80s Black: 4/4, 80s Indian: 2/2
  excluded (no face (our pipeline)): 2  70s Black: 2
  median limits for the low-confidence rule: translation 2.0 px, rotation 1.0 deg, scale 2.0 %
  values: median / p95; S0 = earlier two-eye pipeline on the same files (6-3-5 CSV), n given separately

Per cell:
  40s Asian   S3 n  16  translation px 0.912 / 3.185  |rotation| deg 0.409 / 1.319  |scale| % 0.926 / 4.102  age |diff| 1.140 signed +0.454
              S0 n  16  translation px 3.125 / 6.815  |rotation| deg 1.142 / 2.106  |scale| % 2.985 / 7.461  age |diff| 0.979 signed -0.046
  40s Others  S3 n  12  translation px 0.770 / 1.389  |rotation| deg 0.566 / 1.107  |scale| % 0.667 / 1.293  age |diff| 0.347 signed +0.088
              S0 n  12  translation px 2.442 / 6.657  |rotation| deg 0.654 / 1.703  |scale| % 2.202 / 6.251  age |diff| 0.564 signed +0.437
  50s Asian   S3 n  12  translation px 1.008 / 2.646  |rotation| deg 0.393 / 1.292  |scale| % 0.959 / 2.318  age |diff| 0.684 signed -0.378
              S0 n  12  translation px 3.183 / 5.956  |rotation| deg 0.822 / 2.070  |scale| % 3.717 / 6.412  age |diff| 0.955 signed -0.029
  50s Others  S3 n   6  translation px 0.905 / 1.619  |rotation| deg 0.274 / 0.995  |scale| % 1.034 / 1.496  age |diff| 0.703 signed +0.616
              S0 n   6  translation px 5.778 / 8.723  |rotation| deg 0.605 / 2.146  |scale| % 6.722 / 14.509  age |diff| 0.891 signed +0.546
  60s Asian   S3 n  10  translation px 1.048 / 2.409  |rotation| deg 0.345 / 1.180  |scale| % 1.133 / 2.274  age |diff| 1.324 signed +0.738
              S0 n  10  translation px 5.169 / 8.079  |rotation| deg 0.874 / 2.630  |scale| % 5.743 / 13.177  age |diff| 2.035 signed +1.133
  60s Black   S3 n  20  translation px 1.138 / 4.166  |rotation| deg 0.961 / 3.280  |scale| % 1.736 / 6.320  age |diff| 0.821 signed -0.139
              S0 n  20  translation px 4.981 / 13.223  |rotation| deg 1.351 / 4.755  |scale| % 4.167 / 12.994  age |diff| 1.291 signed +0.622
  60s Indian  S3 n  16  translation px 1.587 / 3.312  |rotation| deg 0.972 / 1.409  |scale| % 1.915 / 3.950  age |diff| 0.885 signed -0.208
              S0 n  16  translation px 2.401 / 10.045  |rotation| deg 1.336 / 3.289  |scale| % 2.428 / 14.501  age |diff| 1.764 signed -0.041
  60s Others  S3 n   1  translation px 0.924 / 0.924  |rotation| deg 1.538 / 1.538  |scale| % 0.140 / 0.140  age |diff| 0.376 signed +0.376  ALIGNMENT LOW CONFIDENCE
              S0 n   1  translation px 7.648 / 7.648  |rotation| deg 1.673 / 1.673  |scale| % 12.601 / 12.601  age |diff| 0.635 signed +0.635
  70s Asian   S3 n   8  translation px 1.251 / 3.727  |rotation| deg 0.871 / 4.231  |scale| % 0.689 / 3.948  age |diff| 1.014 signed +0.136
              S0 n   8  translation px 5.273 / 16.675  |rotation| deg 1.100 / 7.754  |scale| % 4.167 / 26.428  age |diff| 1.068 signed +0.571
  70s Black   S3 n   7  translation px 1.000 / 1.839  |rotation| deg 0.825 / 1.410  |scale| % 2.081 / 5.764  age |diff| 0.552 signed -0.275  ALIGNMENT LOW CONFIDENCE
              S0 n   7  translation px 2.372 / 8.302  |rotation| deg 2.193 / 4.284  |scale| % 2.049 / 6.449  age |diff| 1.062 signed -0.318
  70s Indian  S3 n   5  translation px 1.164 / 3.507  |rotation| deg 0.883 / 1.265  |scale| % 1.064 / 4.156  age |diff| 0.474 signed -0.405
              S0 n   5  translation px 1.336 / 6.090  |rotation| deg 0.846 / 1.869  |scale| % 1.846 / 2.693  age |diff| 0.891 signed -0.280
  80s Asian   S3 n   7  translation px 0.864 / 2.731  |rotation| deg 0.897 / 8.412  |scale| % 2.105 / 4.852  age |diff| 1.375 signed +1.018  ALIGNMENT LOW CONFIDENCE
              S0 n   7  translation px 4.360 / 8.796  |rotation| deg 1.701 / 9.117  |scale| % 2.925 / 8.194  age |diff| 1.255 signed +0.870
  80s Black   S3 n   4  translation px 2.307 / 4.407  |rotation| deg 0.966 / 1.893  |scale| % 3.982 / 8.041  age |diff| 1.081 signed +1.081  ALIGNMENT LOW CONFIDENCE
              S0 n   4  translation px 3.597 / 10.213  |rotation| deg 1.172 / 4.855  |scale| % 3.229 / 5.236  age |diff| 1.922 signed +1.922
  80s Indian  S3 n   2  translation px 1.135 / 1.342  |rotation| deg 0.425 / 0.453  |scale| % 0.790 / 1.317  age |diff| 2.479 signed -0.107
              S0 n   2  translation px 2.118 / 2.910  |rotation| deg 0.638 / 1.068  |scale| % 2.578 / 3.352  age |diff| 0.793 signed -0.793

All 14 cells together:
  S3 n 126  translation px 1.049 / 3.818  |rotation| deg 0.658 / 2.013  |scale| % 1.129 / 4.804  age |diff| 0.891 signed +0.139
  S0 n 126  translation px 3.375 / 10.399  |rotation| deg 1.079 / 3.910  |scale| % 2.991 / 13.420  age |diff| 1.212 signed +0.352

alignment low confidence cells: 60s Others (n 1), 70s Black (n 7), 80s Asian (n 7), 80s Black (n 4)
wrote /Users/m2nwo079/Desktop/browser-face-aging/eval/results/alignment/alignment_supplement_14cells.csv
```

**alignment low confidence 칸** (6-6-4 규칙: 이동, 회전, 크기 중앙값 중 하나라도 한계 2.0px, 1.0°, 2.0% 초과. 앞으로 모든 보고에서 이 표시를 붙인다):

| 칸 | n | 넘은 항목 (중앙값) |
|---|---|---|
| 60대 Others | 1 | 회전 1.538° |
| 70대 Black | 7 | 크기 2.081% |
| 80대 Asian | 7 | 크기 2.105% |
| 80대 Black | 4 | 이동 2.307px, 크기 3.982% |

- 네 칸 모두 n이 7 이하다. 60대 Others는 한 장이라 중앙값이 그 한 장의 값이다.
- 14칸 합계(n 126): S3 이동 1.049px, 회전 0.658°, 크기 1.129%(중앙값)로 6-3-1 중앙값 한계 안이다. 같은 파일의 S0은 3.375px, 1.079°, 2.991%였다. 합계 p95는 S3 3.818px, 2.013°, 4.804%다.
- MiVOLO 나이 차이(보고만): 14칸 합계 절댓값 평균 0.891년(S0 1.212년). 칸별로는 40대 Asian 1.140(n 16), 60대 Asian 1.324(n 10), 70대 Asian 1.014(n 8), 80대 Asian 1.375(n 7), 80대 Black 1.081(n 4), 80대 Indian 2.479(n 2)가 1.0년을 넘었다. 50대 이상 Asian 네 칸 중 50대를 뺀 세 칸이 1.0년을 넘는다.
- 칸별로 S3는 S0보다 대부분 잔여가 작다. 예외도 있다.
  - 잔여: 70대 Black의 크기 중앙값은 S3 2.081%, S0 2.049%다. 80대 Black의 크기 중앙값도 S3 3.982%, S0 3.229%다.
  - 나이 차이: 80대 Indian(n 2)은 S3 2.479년, S0 0.793년이다. 40대 Asian은 S3 1.140년, S0 0.979년이다.
- 한계: 이 칸들은 시드 0 표본 전체이며, 시드 0은 S0 실패 원인 분석에 쓰였다(6-6-4 주의 사항). 칸당 n이 작아 p95와 칸별 값의 흔들림이 크다.

#### 6-6-6. 이후 규칙과 관찰 항목 (2026-12-03, 기획 담당자)

- 최소 표본 수 규칙: 6-6-4의 low confidence 규칙에는 최소 표본 수가 없어서 n이 1인 칸(60대 Others)까지 표시되었다. 신중한 쪽으로 틀린 것이므로 표시는 그대로 둔다. 앞으로 새로 만드는 칸별 규칙에는 반드시 최소 표본 수를 넣는다.
- 관찰 항목: 보충 측정(6-6-5)에서 Asian 세 칸(40대 n 16, 60대 n 10, 80대 n 7)의 MiVOLO 나이 차이가 1.0년을 넘었고 대부분 양수였다(+0.454, +0.738, +1.018). n이 작고 원인은 확인하지 않았다. 주 사용자가 한국인이므로, 모든 생성기 평가에서 Asian 칸을 따로 보고한다.

## 7. 데이터 중복 점검 (2026-12-03)

impostor 기준선(4-7-5)에서 코사인 1.000인 쌍이 나왔다. 같은 이미지가 분할(train, val, test)을 넘어 들어 있으면 데이터 누수다. 바꾸기 전에 먼저 조사한다.

### 7-1. 방법과 임계값 (제안, 실행 전 고정)

- 대상: 분할 CSV(`ml/outputs/split/utkface_split.csv`)의 18,943장 전부(train 15,149, val 1,897, test 1,897). 원본 데이터는 읽기만 한다.
- 완전 중복: 정렬본 파일(200×200)을 디코딩한 RGB 픽셀 배열의 SHA-256이 같은 이미지. 파일 바이트가 아니라 픽셀을 비교하므로, 다시 저장했지만 픽셀이 같은 경우도 잡는다.
- 유사 중복: ArcFace(buffalo_l, `eval/arcface.py`) 임베딩의 코사인이 **0.5 이상**인 모든 쌍. 칸이나 분할과 관계없이 모든 쌍을 비교한다. 같은 사람이 다른 나이나 레이블로 들어 있어도 잡기 위해서다.
  - 근거: val 칸 안의 impostor 기준선에서 p99는 모든 칸에서 0.363 이하였다(4-7-5). 0.5는 그보다 충분히 높다. 또 val 칸 안 쌍 약 11만 개 중 0.5 이상은 88쌍(약 0.08%)이라 사람이 볼 수 있는 규모다. 같은 사람인지는 사람이 라벨로 판단하므로, 놓치지 않는 쪽(낮은 임계값)을 택했다. 0.5는 검증된 같은 사람 판정 기준이 아니다.
  - 예비 규칙: 0.5 이상 쌍이 3,000개를 넘으면 쌍 이미지를 만들지 않는다. 대신 0.5, 0.6, 0.7, 0.8, 0.9 이상의 쌍 수를 보고하고 결정을 받는다.
- 임베딩 경로: 128px 경로(`ml/data.py` → BGR uint8 → `eval/arcface.py`)에서 검출 해상도를 128 하나만 쓴다.
  - 기본 경로(128과 640)는 장당 313ms, 128만 쓰면 115ms였다(train 50장). 50장 모두 임베딩이 비트 단위로 같았다.
  - 실행 중에 고정 표본 200장(시드 0)을 기본 경로로도 돌려, 임베딩이 같은지 다시 확인하고 보고한다.
  - 하네스와 impostor 기준선은 기본 경로를 그대로 쓴다.
- 보고: 완전 중복과 유사 중복 각각에 대해 분할 안(train, val, test)과 분할 사이(train-val, train-test, val-test)의 쌍 수를 낸다. 다른 분할에 짝이 있는 val·test 이미지 수도 낸다. 인종별로는 원시 개수만 내며, 칸별 비율 같은 요약은 최소 표본 수(10) 이상일 때만 낸다.
- 검토용 출력(커밋 제외, `eval/results/duplicates/`): 유사 중복 쌍마다 두 정렬본을 나란히 붙인 이미지를 만든다. 라벨 열이 빈 CSV도 함께 만든다. 라벨 값은 same photo, same person, different person 중 하나이며 기획 담당자가 채운다.
- impostor 검토(4-7-5의 0.5 이상 쌍): val 칸 안 쌍 중 0.5 이상인 모든 쌍도 같은 형식으로 저장한다. 이번 실행의 임베딩으로 다시 센 칸별 0.5 이상 쌍 수가 4-7-5 결과(합계 88)와 같은지 확인한다.

### 7-2. 정책 제안 (제안, 기획 담당자 결정 전)

- 분할은 그대로 고정한다. MiVOLO 수용 측정(4-6-1)과 정렬 검사(6장)가 현재 val 분할에서 측정되었기 때문이다.
- 생성기 평가 제외 목록을 만든다. train 이미지와 중복으로 확인된 val·test 이미지는 val과 test 평가에서 뺀다. "확인"은 기획 담당자의 라벨이 same photo 또는 same person인 경우를 말하며, 완전 중복은 라벨과 같은 뜻으로 본다(제안).
- 이미 끝난 측정은 다시 하지 않는다. 각 측정에 중복이 몇 장 들어 있었는지 기록한다(4-6-1 수용 측정, 6-3·6-6 정렬 판정과 보충 측정, 4-7-5 impostor 기준선).
- impostor 기준선: 기획 담당자가 same person으로 라벨한 쌍은 기준선에서 빼고, 라벨이 끝난 뒤 다시 계산한다.

### 7-3. 결과 (2026-12-03, 실행 `eval/duplicate_check.py`, 커밋 전 작업 트리)

출력 그대로(경고 줄 제외):

```
duplicate check over 18943 images: train 15149, val 1897, test 1897
path check: 200 of 200 sampled embeddings identical to the default detector sizes
undetected faces: train 5, val 0, test 1

exact duplicates (same decoded pixels): 344 pairs
  train          223
  val              5
  test             3
  train-val       50
  train-test      55
  val-test         8
  val images with a train partner: 45  (White 22, Black 11, Asian 2, Indian 7, Others 3)
  test images with a train partner: 50  (White 15, Black 7, Asian 7, Indian 15, Others 6)

near duplicates (ArcFace cosine >= 0.5, exact pairs included): 16051 pairs
  train         9589
  val            234
  test           183
  train-val     3004
  train-test    2607
  val-test       434
  val images with a train partner: 605  (White 213, Black 155, Asian 105, Indian 91, Others 41)
  test images with a train partner: 586  (White 210, Black 142, Asian 90, Indian 103, Others 41)
  pairs at cosine >= 0.5: 16051
  pairs at cosine >= 0.6: 8519
  pairs at cosine >= 0.7: 3069
  pairs at cosine >= 0.8: 1127
  pairs at cosine >= 0.9: 838
  pairs at cosine >= 0.99: 370

16051 pairs exceed 3000: review images not written (7-1 fallback rule).

impostor review: 88 within-cell val pairs at >= 0.5; per-cell counts match 4-7-5 summarized cells: True 
  (4-7-5 counts cover only cells with >= 10 detected images; smaller cells are listed here too)
wrote 88 pairs to /Users/m2nwo079/Desktop/browser-face-aging/eval/results/impostor_review/pairs and /Users/m2nwo079/Desktop/browser-face-aging/eval/results/impostor_review/impostor_review.csv
```

- 완전 중복만으로도 분할 사이 누수가 있다: train-val 50쌍, train-test 55쌍, val-test 8쌍. train에 완전 중복 짝이 있는 이미지는 val 45장, test 50장이다.
- 유사 중복(0.5 이상)은 16,051쌍으로 7-1 예비 규칙의 3,000을 넘었다. 그래서 검토 이미지를 만들지 않았다. 임계값별 쌍 수는 0.7 이상 3,069, 0.8 이상 1,127, 0.9 이상 838, 0.99 이상 370이다.
- 128 전용 경로 확인: 200장 모두 기본 경로와 임베딩이 같았다.
- impostor 검토: val 칸 안 0.5 이상 88쌍이며, 칸별 수가 4-7-5와 모두 같다. 검토 이미지와 라벨 CSV는 `eval/results/impostor_review/`에 있다(커밋 제외).
- 이미 끝난 측정에 들어 있는 중복 수(7-2)는 아직 세지 않았다.
- 결정 필요: 유사 중복 검토 범위(임계값). 예: 0.8 이상 1,127쌍은 3,000 이하다.

### 7-4. 결정과 후속 작업 (2026-12-03, 기획 담당자)

결정:
- 분할은 그대로 고정한다(승인).
- train 이미지와 중복으로 확인된 val·test 이미지는 제외 목록으로 생성기 평가에서 뺀다(승인).
- 끝난 측정은 다시 하지 않는다. 측정마다 중복이 몇 장 들어 있었는지 기록한다(승인).
- 같은 사람의 다른 사진은 빼지 않는다. 한계로 기록한다. 대신 train에 같은 사람 짝이 없는 val·test 부분집합에서 생성기 결과를 따로 보고하는 진단을 둔다.
- train 안의 중복은 학습 데이터 로더에서만 정리한다. 중복 묶음마다 정해진 규칙으로 한 장만 남긴다. 정렬 템플릿(6-3-8)은 다시 만들지 않고, train 중복을 포함했다는 사실과 그 수를 기록한다.
- 유사 중복 검토는 모든 쌍 대신 코사인 구간별 층화 표본으로 한다. 라벨이 끝나면 구간별 구성을 보고하고, 기획 담당자가 "같은 사진"으로 볼 구간 규칙을 정한다.
- impostor 검토 88쌍(`eval/results/impostor_review/`)은 그대로 두고, 구간 표본과 함께 라벨한다.

구간별 검토 표본 (`.venv/bin/python eval/duplicate_followup.py --bands`, 분할 사이 쌍만, 구간마다 30쌍, 시드 0):

| 구간(코사인) | 분할 사이 쌍 | 표본 | 표본 중 픽셀 완전 일치 |
|---|---|---|---|
| ≥ 0.99 | 124 | 30 | 27 |
| 0.9~0.99 | 152 | 30 | 0 |
| 0.8~0.9 | 94 | 30 | 0 |
| 0.7~0.8 | 743 | 30 | 0 |
| 0.5~0.7 | 4,932 | 30 | 0 |

- 분할 사이 쌍 합계 6,045는 7-3의 train-val 3,004, train-test 2,607, val-test 434를 합한 수와 같다.
- 출력: `eval/results/duplicates/band_review/pairs/`(나란히 붙인 이미지)와 `band_review.csv`(라벨 열이 비어 있음). 커밋하지 않는다.

끝난 측정에 들어 있던 완전 중복 (`.venv/bin/python eval/duplicate_followup.py --counts`, 픽셀이 같은 경우만 셈. 유사 중복은 구간 규칙이 정해진 뒤 센다):

| 측정 | 이미지 | train에 같은 이미지 있음 | 어딘가에 같은 이미지 있음 | 측정 안의 중복 쌍 |
|---|---|---|---|---|
| 4-6-1 MiVOLO 수용 측정 (val 전체) | 1,897 | 45 | 63 | 5 |
| 4-7-5 impostor 기준선 (val 전체) | 1,897 | 45 | 63 | 5 |
| 6-3-5 정렬 S0 (val 시드 0) | 508 | 17 | 20 | 0 |
| 6-6-3 정렬 S3 판정 (val 시드 1) | 356 | 7 | 9 | 0 |
| 6-6-5 보충 14칸 (val 시드 0 일부) | 128 | 1 | 2 | 0 |
| 6-5, 6-5-6 일치 확인 (val 30장) | 30 | 0 | 0 | 0 |
| 4-7-3 ArcFace 일치 확인 (val 시드 20, 30장) | 30 | 0 | 0 | 0 |
| 6-3-8 템플릿 (train 시드 10) | 2,800 | 90 | 108 | 16 |
| 6-3-8 선택 (train 시드 11) | 440 | 14 | 15 | 0 |
| 6-3-8 확인 (train 시드 12) | 413 | 13 | 14 | 0 |

- train 표본에서 "train에 같은 이미지 있음"은 다른 train 이미지와 픽셀이 같은 경우다.
- 정렬 템플릿(시드 10)에는 다른 train 이미지와 픽셀이 같은 이미지가 90장, 표본 안의 중복 쌍이 16개 들어 있다. 결정에 따라 템플릿은 다시 만들지 않는다.
- 6-3 정렬 판정과 MiVOLO 수용 측정은 원본과 공식 정렬본, 또는 원본과 레이블을 비교하는 측정이다. 중복이 train에 있어도 학습한 모델을 쓰지 않으므로 누수의 영향은 없다고 본다(추정). 중복만큼 같은 얼굴이 두 번 세어졌을 수는 있다.

구간 규칙이 정해진 뒤 할 일(아직 하지 않음):
- 평가 제외 목록(train과 중복인 val·test 이미지)을 만든다.
- train 로더의 중복 정리 규칙을 정한다(제안: 묶음마다 파일 이름 정렬 순서의 첫 장을 남긴다).
- same person 진단 부분집합을 정의한다.
- 유사 중복을 포함한 측정별 중복 수를 다시 센다.

### 7-5. 라벨 정의와 라벨링 도구 (2026-12-03, 라벨링 전 기록)

라벨 정의 (기획 담당자 결정, 라벨링 페이지에도 그대로 표시):
- same photo: 같은 촬영본. 크기, 크롭, 압축, 색, 좌우 반전이 달라도 같은 사진이면 여기에 넣는다.
- same person: 같은 사람의 다른 촬영본.
- different person: 다른 사람.
- unsure: 판단할 수 없음. 따로 세며, 다른 라벨에 합치지 않는다.

도구 (`eval/labeling/`, 제품 UI와 분리):
- 대상: 구간 표본 150쌍(`band_review.csv`)과 impostor 검토 88쌍(`impostor_review.csv`), 합계 238쌍.
- 순서: 두 파일을 합쳐 고정 시드(0)로 섞는다.
- 표시: 나란히 붙인 이미지만 보여 준다. 판단에 영향을 주지 않도록 유사도, 구간, 출처 파일, 파일 이름(나이와 인종이 들어 있음)은 숨긴다.
- 조작: 키 1~4로 라벨, ←(또는 Backspace)로 이전, →(또는 S)로 건너뛰기.
- 저장: 라벨마다 `eval/results/labeling/progress.json`(커밋 제외)에 저장하므로, 멈췄다가 이어서 할 수 있다. 내보내기 버튼을 누르면 두 CSV의 라벨 열에 기록한다.
- 서버: Python 표준 라이브러리만 쓰고 127.0.0.1에만 바인딩한다. 이미지는 두 CSV에 적힌 경로만 내보낸다.
- 라벨 값은 기획 담당자만 채운다.

### 7-6. 라벨 결과와 구간 규칙 제안 (2026-12-03)

라벨은 기획 담당자가 238쌍 모두에 붙였다(빈 라벨 0). 라벨 정의는 7-5다.

구간 표본 라벨 구성 (분할 사이 쌍, 구간마다 30쌍; 괄호 안은 비율):

| 구간 | same photo | same person | different person | unsure | same photo 비율의 95% 구간(Clopper-Pearson) |
|---|---|---|---|---|---|
| ≥ 0.99 | 30 (1.000) | 0 | 0 | 0 | 0.884~1.000 |
| 0.9~0.99 | 29 (0.967) | 1 (0.033) | 0 | 0 | 0.828~0.999 |
| 0.8~0.9 | 16 (0.533) | 14 (0.467) | 0 | 0 | 0.343~0.717 |
| 0.7~0.8 | 3 (0.100) | 14 (0.467) | 13 (0.433) | 0 | 0.021~0.265 |
| 0.5~0.7 | 0 | 6 (0.200) | 22 (0.733) | 2 (0.067) | 0.000~0.116 |

- ≥ 0.99 구간 30쌍 중 픽셀 완전 일치는 27쌍이고, 나머지 3쌍도 same photo로 라벨되었다.
- 0.8 이상 90쌍에는 different person이 없다.

#### 7-6-1. 제안: 분할 사이 쌍을 same photo로 볼 구간 규칙 (제안, 기획 담당자 결정 전, 목록은 만들지 않음)

- 픽셀 완전 일치는 구간과 관계없이 same photo로 본다.
- 코사인 ≥ 0.9(276쌍)는 same photo로 본다. 표본 60쌍 중 59쌍이 same photo였고, 나머지 1쌍도 same person이었다. 따라서 잘못 들어가더라도 같은 사람이다.
- 코사인 0.8~0.9(94쌍)는 자동으로 정하지 않는다. 표본에서 same photo와 same person이 반씩 섞였다(different person 0). 남은 64쌍을 사람이 라벨해 same photo만 넣는 것을 제안한다. 대안은 94쌍 전부를 same photo로 보는 것이다. 이 경우 같은 사람의 다른 사진 약 절반도 평가에서 빠진다. 같은 사람은 빼지 않는다는 결정(7-4)과 어긋난다.
- 코사인 0.8 미만은 same photo로 보지 않는다. 다만 0.7~0.8 표본에서 30쌍 중 3쌍이 same photo였다. 이 비율대로라면 743쌍 중 약 74쌍(95% 구간으로 약 16~197쌍)이 빠질 수 있다. 이는 한계로 기록한다. 더 줄이려면 0.7~0.8 전체를 라벨해야 한다.
- same person 진단 부분집합(7-4)에도 같은 표본을 참고할 수 있다. 0.8 이상은 표본 전부가 같은 사람이었다(same photo 또는 same person). 0.7~0.8은 57%, 0.5~0.7은 20%였다. 정의는 구간 규칙이 정해진 뒤 따로 제안한다.

#### 7-6-2. impostor 검토 라벨과 기준선 재계산

impostor 검토 88쌍 라벨(연령대 × 인종): 합계 different person 56, same person 23, same photo 6, unsure 3.

| 칸 | same photo | same person | different person | unsure |
|---|---|---|---|---|
| 20대 Asian | 1 | 2 | 9 | 1 |
| 20대 Black | 1 | 1 | 3 | 0 |
| 20대 Indian | 0 | 3 | 3 | 0 |
| 20대 Others | 0 | 0 | 2 | 0 |
| 20대 White | 0 | 0 | 4 | 0 |
| 30대 Asian | 0 | 2 | 1 | 0 |
| 30대 Black | 3 | 5 | 21 | 0 |
| 30대 White | 0 | 1 | 4 | 0 |
| 40대 Black | 0 | 2 | 6 | 1 |
| 50대 White | 0 | 4 | 1 | 1 |
| 60대 White | 0 | 3 | 1 | 0 |
| 80대 White | 1 | 0 | 1 | 0 |

- 칸마다 표본이 10쌍 미만인 칸이 많으므로 비율은 내지 않고 개수만 적는다.
- 재계산: same photo 또는 same person으로 라벨된 29쌍을 빼고 다시 계산했다(`.venv/bin/python eval/duplicate_followup.py --impostor`). unsure 3쌍은 빼지 않고 따로 셌다.
- 임베딩은 중복 점검 때 저장한 128 전용 경로의 것을 썼다. 이 임베딩으로 다시 계산한 기존 값이 4-7-5 `cells.csv`와 모든 칸에서 같았다(쌍 수, 중앙값, p99, 최댓값).

출력 그대로:

```
impostor baseline: old (4-7-5) vs new (review pairs labeled same photo or same person removed)
removed pairs 29, unsure pairs kept 3; cells need >= 10 detected images
decade race          pairs  median     p95     p99     max  high  removed  unsure
20s    Asian    old   8778   0.023   0.176   0.260   1.000    13
                new   8775   0.023   0.175   0.259   0.684    10        3       1
20s    Black    old  17205   0.017   0.143   0.208   1.000     5
                new  17203   0.017   0.143   0.208   0.645     3        2       0
20s    Indian   old  11175   0.024   0.159   0.229   0.679     6
                new  11172   0.024   0.159   0.228   0.629     3        3       0
20s    Others   old   2211   0.012   0.133   0.199   0.599     2
                new   2211   0.012   0.133   0.199   0.599     2        0       0
20s    White    old  19701   0.011   0.115   0.168   0.686     4
                new  19701   0.011   0.115   0.168   0.686     4        0       0
30s    Asian    old   1378   0.017   0.143   0.197   0.698     3
                new   1376   0.017   0.142   0.194   0.639     1        2       0
30s    Black    old   7875   0.013   0.139   0.222   1.000    29
                new   7867   0.013   0.138   0.214   0.752    21        8       0
30s    Indian   old   2556   0.018   0.142   0.193   0.496     0
                new   2556   0.018   0.142   0.193   0.496     0        0       0
30s    Others   old    378   0.014   0.124   0.190   0.261     0
                new    378   0.014   0.124   0.190   0.261     0        0       0
30s    White    old  15225   0.009   0.110   0.163   0.792     5
                new  15224   0.009   0.110   0.163   0.792     4        1       0
40s    Asian    old    120   0.025   0.115   0.207   0.232     0
                new    120   0.025   0.115   0.207   0.232     0        0       0
40s    Black    old    861   0.016   0.145   0.363   0.747     9
                new    859   0.015   0.140   0.212   0.714     7        2       1
40s    Indian   old    903   0.025   0.173   0.238   0.312     0
                new    903   0.025   0.173   0.238   0.312     0        0       0
40s    Others   old     66   0.003   0.127   0.186   0.218     0
                new     66   0.003   0.127   0.186   0.218     0        0       0
40s    White    old   6216   0.007   0.111   0.155   0.320     0
                new   6216   0.007   0.111   0.155   0.320     0        0       0
50s    Asian    old     66   0.029   0.141   0.183   0.234     0
                new     66   0.029   0.141   0.183   0.234     0        0       0
50s    Black    old    465   0.021   0.149   0.191   0.269     0
                new    465   0.021   0.149   0.191   0.269     0        0       0
50s    Indian   old    990   0.020   0.164   0.223   0.321     0
                new    990   0.020   0.164   0.223   0.321     0        0       0
50s    White    old   9316   0.010   0.117   0.163   0.649     6
                new   9312   0.010   0.117   0.161   0.627     2        4       1
60s    Asian    old     45   0.022   0.139   0.244   0.320     0
                new     45   0.022   0.139   0.244   0.320     0        0       0
60s    Black    old    190   0.025   0.156   0.224   0.258     0
                new    190   0.025   0.156   0.224   0.258     0        0       0
60s    Indian   old    120   0.022   0.164   0.217   0.287     0
                new    120   0.022   0.164   0.217   0.287     0        0       0
60s    White    old   3570   0.014   0.117   0.167   0.688     4
                new   3567   0.014   0.117   0.165   0.688     1        3       0
70s    White    old   1128   0.006   0.116   0.177   0.273     0
                new   1128   0.006   0.116   0.177   0.273     0        0       0
80s    White    old    666   0.027   0.168   0.261   0.671     2
                new    665   0.027   0.167   0.249   0.594     1        1       0

per race, pooled over within-cell pairs
White           old  55822   0.010   0.115   0.166   0.792    21
                new  55813   0.010   0.115   0.166   0.792    12
Black           old  26638   0.016   0.143   0.212   1.000    43
                new  26626   0.016   0.143   0.210   0.752    31
Asian           old  10436   0.023   0.172   0.255   1.000    16  (main audience)
                new  10431   0.023   0.171   0.252   0.684    11
Indian          old  15755   0.023   0.158   0.225   0.679     6
                new  15752   0.023   0.158   0.225   0.629     3
Others          old   2670   0.012   0.130   0.200   0.599     2
                new   2670   0.012   0.130   0.200   0.599     2

cached embeddings reproduce 4-7-5 cells.csv (pairs, median, p99, max): True
```

- 최댓값 1.000이던 세 칸(20대 Asian, 20대 Black, 30대 Black)은 각각 0.684, 0.645, 0.752가 되었다. 40대 Black의 p99는 0.363에서 0.212로 내려갔다.
- 중앙값과 p95는 거의 바뀌지 않았다. 바뀐 것은 주로 상위 꼬리(p99, 최댓값)다.
- 새 값을 생성기 신원 점수의 기준선으로 쓸지는 기획 담당자가 정한다. unsure 3쌍의 처리도 기획 담당자가 정한다.

### 7-7. 결정과 0.8~0.9 구간 전체 라벨 준비 (2026-12-03, 기획 담당자)

결정:
- 구간 규칙 승인: 픽셀 완전 일치와 코사인 0.9 이상인 분할 사이 쌍은 same photo로 본다. 0.8 미만은 기본적으로 same photo로 보지 않는다.
- 0.8~0.9 구간의 남은 64쌍은 기획 담당자가 라벨한다.
- 0.7~0.8 구간은 한계로 받아들이기 전에, 이미지 수준의 same photo 판별을 먼저 제안하고 검증한다(라벨이 끝난 뒤 진행).
- 새 impostor 기준선(7-6-2)을 생성기 신원 평가에 채택한다. unsure 3쌍은 포함한 채로 두고 그 수를 기록한다. 포함하면 기준선이 높아지는 쪽이라 엄격한 쪽으로 틀린다.

0.8~0.9 남은 쌍 준비:
- `.venv/bin/python eval/duplicate_followup.py --band-rest`로 만들었다. 0.8~0.9 분할 사이 쌍 94개 중 구간 표본(30쌍)에 없는 64쌍이다. 출력은 `eval/results/duplicates/band_08_09_rest/`(나란히 붙인 이미지와 빈 라벨 CSV, 커밋 제외)다.
- 라벨링 페이지에 `--set band-rest` 세트를 추가했다. 라벨 정의, 숨기는 항목(유사도, 구간, 출처, 파일 이름), 고정 시드(0) 섞기, 키 조작은 7-5와 같다. 진행 상황은 `eval/results/labeling/progress_band_08_09_rest.json`에 따로 저장한다. 기존 세트(`--set review`, 기본값)의 238개 라벨은 그대로다.

### 7-8. 0.8~0.9 구간 전체 구성과 픽셀 수준 same photo 판별 (2026-12-03, 결정 전)

0.8~0.9 구간 전체 라벨 구성 (기획 담당자 라벨):

| 묶음 | 쌍 | same photo | same person | different person | unsure |
|---|---|---|---|---|---|
| 처음 표본 | 30 | 16 (0.533) | 14 (0.467) | 0 | 0 |
| 남은 쌍 | 64 | 25 (0.391) | 39 (0.609) | 0 | 0 |
| 합계 | 94 | 41 (0.436) | 53 (0.564) | 0 | 0 |

- 남은 64쌍 중 픽셀 완전 일치는 0쌍이다.

제안한 지표 (`.venv/bin/python eval/duplicate_followup.py --pixel`):
- NCC: 정렬본을 회색조로 바꿔 64px로 줄이고(면적 평균), 가우시안 흐림(σ 1, 5×5)을 건 뒤 가운데 48×48(전체의 75%)에서 정규화 상호상관을 구한다. 한쪽을 좌우 반전한 값과 비교해 큰 값을 쓴다.
- 근거:
  - 정규화 상호상관은 밝기와 대비(색 차이)에 영향을 받지 않는다.
  - 64px로 줄이고 흐리면 JPEG 압축 잡음과 1~2px 어긋남이 흡수된다.
  - 가운데만 쓰면 크롭 차이로 바뀌는 가장자리 배경이 빠진다.
  - 반전과 비교해 큰 값을 쓰면 좌우 반전된 같은 사진을 잡는다.
  - 같은 사진은 표정과 머리카락까지 같아 1에 가까워야 한다. 다른 촬영본은 표정, 조명, 자세가 달라 낮아질 것이라는 가정이다.
- 비교용으로 기존 128px 회색조 SSIM(반전 포함 최댓값)도 함께 쟀다.
- 대상: 라벨된 0.7~0.9 쌍 124개(0.8~0.9 94쌍, 0.7~0.8 30쌍). 임계값은 정하지 않았다.

출력 그대로:

```
labeled pairs at cosine 0.7-0.9: 124  same photo 44, same person 67, different person 13, unsure 0

NCC (proposed): 64 px gray, light blur, central 48x48, max with mirror
  label                n     min      p5  median     p95     max
  same photo          44  -0.057   0.631   0.995   0.999   0.999
  same person         67   0.172   0.397   0.795   0.934   0.999
  different person    13   0.143   0.193   0.628   0.829   0.857
  AUC same photo vs same person: 0.840
  same-photo pairs at or below the highest same-person score (0.999): 42 of 44
  same-person pairs at or above the lowest same-photo score (-0.057): 67 of 67
  histogram (lower bin edge: same photo / same person / different person)
    0.10    0 /   0 /   1
    0.15    0 /   1 /   0
    0.20    0 /   1 /   1
    0.30    0 /   1 /   1
    0.35    0 /   1 /   0
    0.45    0 /   1 /   0
    0.50    0 /   5 /   1
    0.55    1 /   2 /   2
    0.60    1 /   4 /   1
    0.65    2 /   6 /   0
    0.70    0 /   3 /   2
    0.75    1 /   9 /   1
    0.80    3 /   8 /   2
    0.85    2 /  12 /   1
    0.90    2 /  11 /   0
    0.95   31 /   2 /   0
    below 0: 1

SSIM 128 px gray (comparison), max with mirror
  label                n     min      p5  median     p95     max
  same photo          44   0.310   0.436   0.884   0.940   0.943
  same person         67   0.305   0.338   0.517   0.696   0.944
  different person    13   0.219   0.290   0.412   0.563   0.564
  AUC same photo vs same person: 0.843
  same-photo pairs at or below the highest same-person score (0.944): 44 of 44
  same-person pairs at or above the lowest same-photo score (0.310): 66 of 67
  histogram (lower bin edge: same photo / same person / different person)
    0.20    0 /   0 /   1
    0.30    2 /   6 /   1
    0.35    0 /   5 /   3
    0.40    2 /   6 /   3
    0.45    1 /  11 /   3
    0.50    3 /  18 /   0
    0.55    2 /  13 /   2
    0.60    2 /   2 /   0
    0.65    2 /   3 /   0
    0.70    3 /   0 /   0
    0.75    2 /   0 /   0
    0.80    2 /   0 /   0
    0.85    6 /   1 /   0
    0.90   17 /   2 /   0

wrote /Users/m2nwo079/Desktop/browser-face-aging/eval/results/duplicates/pixel_check.csv
```

관찰 (결정 아님):
- NCC에서 same photo 44쌍 중 31쌍이 0.95 이상이고, same person은 67쌍 중 2쌍만 0.95 이상이다. 그러나 same photo 13쌍은 same person과 같은 범위(−0.057~0.897)에 있다. 두 분포는 크게 겹친다(AUC 0.840). SSIM도 비슷하다(AUC 0.843).
- 판별이 필요한 0.7~0.8 구간의 same photo 3쌍은 NCC가 0.816, −0.057, 0.694다. 셋 모두 same person 분포 안에 있다. 이 표본에서는 이 지표가 바로 그 구간의 same photo를 잡지 못했다.
- 같은 사진인데 NCC가 낮은 쌍은 두 정렬본의 기하(크롭, 위치)가 다를 가능성이 있다(확인 안 함). 이미지끼리 정합(6-3-1의 정합처럼)을 한 뒤 비교하면 나아질 수 있으나, 시험하지 않았다.
- NCC 0.95 이상인 same person 2쌍(0.999, 0.992)과 same photo 중 가장 낮은 쌍(−0.057)의 파일 이름은 `eval/results/duplicates/pixel_check.csv`에 있다. 라벨을 다시 볼지는 기획 담당자가 정한다.

결정 (2026-12-03, 기획 담당자):
- 픽셀 수준 판별은 쓰지 않는다. 정합을 먼저 하는 변형도 시도하지 않는다.
  - 같은 124쌍 라벨로 방법을 고치면 과적합 위험이 있다.
  - 지표가 표시한 쌍만 검토하는 방식으로는 놓친 같은 사진을 드러낼 수 없다.
- 0.8~0.9 구간은 전부 라벨되었으므로, 이 구간의 same photo는 구간 규칙 없이 기획 담당자의 라벨을 그대로 쓴다.
- NCC 값이 의외였던 세 쌍(same person 0.999, 0.992 두 쌍과 same photo −0.057 한 쌍)은 라벨을 그대로 둔다. 지표와 어긋나는 라벨만 다시 보면 라벨이 지표 쪽으로 쏠린다.
- 일반 규칙(2026-12-03 추가): 기획 담당자가 same photo로 라벨한 train-val, train-test 쌍은 구간과 관계없이 val·test 쪽 이미지를 제외한다. 따라서 0.7~0.8 표본에서 same photo로 라벨된 2쌍도 제외 목록에 넣는다.

### 7-9. 0.7~0.8 구간에서 남은 검토 대상 (2026-12-03, 기획 담당자 기준으로 집계, 결정 전)

기준 (기획 담당자):
- train-val, train-test 쌍만 남긴다. val-test 쌍은 둘 다 평가 데이터이므로 누수가 아니다.
- val·test 이미지가 이미 제외 목록에 오른 쌍은 뺀다. 제외 목록의 근거는 세 가지다: 픽셀 완전 일치, 코사인 0.9 이상, 0.8~0.9 구간에서 기획 담당자가 same photo로 라벨한 쌍(train 짝이 있는 경우).

출력 그대로 (`.venv/bin/python eval/duplicate_followup.py --remaining-07-08`):

```
val/test images on the exclusion list so far (train partner judged same photo):
  val: 130  pixel-identical 45, 0.8-0.9 labeled same photo 16, cosine >= 0.9 69
  test: 128  pixel-identical 50, cosine >= 0.9 61, 0.8-0.9 labeled same photo 17

0.7-0.8 cross-split pairs: 743; train-val or train-test: 689; after dropping pairs whose val/test image is already excluded: 603
  remaining per split pair: train-val 329, train-test 274
  of these, already labeled in the band sample: 26  different person 10, same person 14, same photo 2
  still unlabeled: 577
  distinct val/test images in the remaining pairs: 286
```

- 지금까지 제외 목록에 오를 val 이미지는 130장, test 이미지는 128장이다. 한 이미지에 근거가 여럿이면 처음 해당한 근거 하나만 센다.
- 0.7~0.8 구간의 남은 쌍은 603개다(train-val 329, train-test 274). 이 중 26개는 구간 표본에서 이미 라벨되었다(same photo 2, same person 14, different person 10). 아직 라벨되지 않은 쌍은 577개이고, 관련된 val·test 이미지는 286장이다.
- 0.7~0.8 표본에서 same photo로 라벨된 2쌍은 위 기준의 제외 근거에 들어 있지 않아 아직 제외 목록에 반영하지 않았다. 반영할지는 기획 담당자가 정한다.

### 7-10. 주 평가 집합과 엄격 진단 부분집합 (2026-12-03, 기획 담당자 결정, 목록은 아직 만들지 않음)

결정:
- 0.7~0.8 구간의 남은 577쌍은 라벨하지 않는다.
- 주 평가 집합: val·test에서 확인된 train 중복만 뺀다. 확인된 중복은 train 짝과의 쌍이 다음 중 하나인 경우다.
  - 픽셀 완전 일치
  - 코사인 0.9 이상
  - 어느 구간이든 기획 담당자의 same photo 라벨
- 엄격 진단 부분집합: 주 평가 집합에서 아래 이미지를 더 뺀다. same person 진단(7-4)도 여기에 합쳐 보고를 하나로 줄인다.
  - 0.7~0.8 구간에서 라벨되지 않은 train 짝이 있는 이미지
  - train 짝이 same person으로 라벨된 이미지(어느 구간이든)
- 생성기 결과는 주 평가 집합과 엄격 부분집합 둘 다에서 보고한다. 둘의 차이로 남은 누수의 영향을 잰다.
- 한계: 주 평가 집합에는 0.7~0.8 구간의 same photo 쌍이 남아 있을 수 있다. 앞선 추정은 743쌍 중 약 74쌍이다(표본 3/30, 95% 구간 약 16~197쌍, 7-6-1). 또 0.5~0.7 구간은 표본에서 same person이 20%였다. 이 구간의 같은 사람 짝은 엄격 부분집합에서도 다 빠지지 않는다.

칸별 장수 (`.venv/bin/python eval/duplicate_followup.py --subset-counts`, 목록 파일은 쓰지 않음):

```
main = split minus confirmed duplicates of train (pixel-identical, cosine >= 0.9, same-photo labels)
strict = main minus images with an unlabeled 0.7-0.8 train match or a same-person-labeled train match
decade race       val split    val main  val strict    val lost  test split   test main test strict   test lost
20s    White            199         186         175          11         199         190         176          14
20s    Black            186         167         153          14         186         170         160          10
20s    Asian            133         125         120           5         133         124         122           2
20s    Indian           150         142         135           7         150         134         123          11
20s    Others            67          60          56           4          67          61          53           8
30s    White            175         163         150          13         175         168         161           7
30s    Black            126         120          99          21         126         117         102          15
30s    Asian             53          52          44           8          53          50          46           4
30s    Indian            72          67          62           5          72          68          65           3
30s    Others            28          26          24           2          28          25          24           1
40s    White            112         111         102           9         112         107          98           9
40s    Black             42          36          29           7          42          37          32           5
40s    Asian             16          16          15           1          16          16          15           1
40s    Indian            43          40          39           1          43          41          36           5
40s    Others            12          12          10           2          12          11          10           1
50s    White            137         129         114          15         137         128         114          14
50s    Black             31          26          25           1          31          29          26           3
50s    Asian             12          11          10           1          12          11           9           2
50s    Indian            45          42          38           4          45          43          41           2
50s    Others             6           5           4           1           6           5           5           0
60s    White             85          77          64          13          85          77          63          14
60s    Black             20          18          17           1          20          19          17           2
60s    Asian             10           9           8           1          10          10          10           0
60s    Indian            16          16          14           2          16          16          16           0
60s    Others             1           1           1           0           1           1           1           0
70s    White             48          42          38           4          48          43          42           1
70s    Black              9           7           7           0           9           7           6           1
70s    Asian              8           7           7           0           8           8           6           2
70s    Indian             5           5           3           2           5           5           5           0
70s    Others             0           0           0           0           0           0           0           0
80s    White             37          35          31           4          37          36          32           4
80s    Black              4           4           4           0           4           3           3           0
80s    Asian              7           7           6           1           7           6           6           0
80s    Indian             2           2           2           0           2           2           2           0
80s    Others             0           0           0           0           0           0           0           0
all                    1897        1766        1606         160        1897        1768        1627         141

per race (val + test)
  White    split  1586  main  1492  strict  1360  lost  132
  Black    split   836  main   760  strict   680  lost   80
  Asian    split   478  main   452  strict   424  lost   28  (main audience)
  Indian   split   666  main   623  strict   581  lost   42
  Others   split   228  main   207  strict   188  lost   19

images removed only in strict: 301 (val 160, test 141)
```

- 주 평가 집합은 val 1,766장(분할 대비 131장 제외), test 1,768장(129장 제외)이다.
- 엄격 부분집합은 주 평가 집합보다 val 160장, test 141장이 적다. 앞서 센 286장(7-9)보다 많은 것은, train 짝이 same person으로 라벨된 이미지가 더해졌기 때문이다.
- 엄격 부분집합에서 최소 표본 수(10) 아래로 내려가는 칸: test 50대 Asian(주 11장 → 엄격 9장). 다른 칸은 주 평가 집합에서 이미 10장 미만이거나, 엄격에서도 10장 이상이다.
- 인종별(val + test) 엄격에서 빠지는 수: White 132, Black 80, Asian 28, Indian 42, Others 19.

### 7-11. 라벨 보존, 목록, train 중복 정리, 하네스 반영 (2026-12-03)

라벨 보존 (`eval/labels/`, 추적 대상):
- `band_review_labels.csv`(150쌍), `band_08_09_rest_labels.csv`(64쌍), `impostor_review_labels.csv`(88쌍).
- 열은 pair_id, file_a, file_b, label뿐이다. 이미지와 유사도는 넣지 않았다.
- 다시 만들 수 없는 사람의 판정이고, 제외 목록의 근거다.

목록 (`.venv/bin/python eval/build_lists.py`, 결과는 `eval/lists/`, 추적 대상):
- 입력: 고정 분할 CSV, 정렬본 픽셀 해시(스크립트 안에서 다시 계산), `eval/duplicate_check.py`가 저장한 ArcFace 임베딩, `eval/labels/`의 라벨.
- `main_exclusions.csv`: 주 평가 집합에서 빼는 val·test 이미지. val 131장, test 129장.
- `strict_exclusions.csv`: 엄격 부분집합에서 빼는 이미지 전부. 주 평가 제외분도 포함하며, `in_main_exclusions` 열로 구분한다. val 291장, test 270장.
- 행마다 해당하는 근거를 모두 적는다(pixel-identical, cosine>=0.9, labeled same photo, labeled same person, unlabeled 0.7-0.8 match). 유사도가 가장 높은 train 짝도 함께 적는다.
- 두 번 실행해 세 파일이 바이트 단위로 같음을 확인했다.
- 결과 집합: val 주 평가 1,766장, 엄격 1,606장. test 주 평가 1,768장, 엄격 1,627장. 7-10의 집계와 같다.

train 중복 정리:
- train 안에서 픽셀 완전 일치 또는 코사인 0.9 이상으로 이어지는 묶음을 만든다. 묶음마다 파일 이름 정렬 순서의 첫 장만 남긴다.
- 결과: 묶음 470개, 507장 제외, 14,642장 남김(15,149장 중). 목록은 `eval/lists/train_dedup_drop.csv`(남긴 파일과 묶음 크기 포함)다.
- 적용 위치: 학습 데이터 로더뿐이다. `ml/data.py`의 `UTKFace`는 `exclude`를 주지 않으면 train에서만 이 목록을 뺀다. val·test는 그대로다.
- 모든 이미지가 필요한 `eval/duplicate_check.py`는 `exclude=set()`을 명시한다.
- 정렬 템플릿(6-3-8)은 다시 만들지 않는다. 템플릿 표본에 train 중복이 90장 포함된 사실은 7-4에 있다.

하네스 (`eval/harness.py`):
- 기본으로 주 평가 집합을 평가한다(`UTKFace(subset, exclude=main_exclusions)`).
- 모든 표를 주 평가 집합과 엄격 부분집합에 대해 차례로 출력하고, 마지막에 인종별 핵심 지표(n, ρ 중앙값, 기울기 비율, 나이 MAE, 신원 유사도 중앙값, 미검출 프레임)를 나란히 보여 준다.
- 최소 표본 수, low confidence 표시, Asian 별도 표시, 인종 사이 비교 금지는 그대로다.
- 이미지별 CSV에 `in_strict_subset` 열을 추가했다.
- smoke 체크포인트로 `--limit 1` 실행이 끝까지 도는 것만 확인했다.

## 8. Kaggle에서 일반 cGAN 베이스라인 학습 (제안, 2026-12-03, 학습 전, 승인 전)

브랜치 `feat/kaggle-cgan-baseline`. 이 장은 모두 제안이며, 기획 담당자 승인 전에는 학습하지 않는다.

### 8-1. Kaggle로 데이터 옮기기와 검증

- 방식(제안): 로컬 `data/utkface-cropped/UTKFace/`에서 분할에 든 18,943장(95.5MB)만 묶어, Kaggle **비공개** 데이터셋으로 올린다. 고정 분할 CSV도 함께 올린다.
  - 공개 Kaggle의 UTKFace 데이터셋은 쓰지 않는다. 출처와 파일 구성이 우리 미러와 같은지 알 수 없다.
  - UTKFace는 비상업 연구용이다. 비공개 데이터셋은 공개 재배포가 아니지만, 원 출처 조건이 이를 허용하는지는 확인하지 않았다(미확인).
- 검증(학습 셀보다 먼저, 실패하면 중단):
  - 고정 분할 CSV의 SHA-256이 `3fd7db7e99446a70ad027b0e851059ecd940bdd80d468861d0c079ca49479a73`(로컬, 2026-12-03 확인)과 같아야 한다.
  - 파일별 SHA-256 목록(manifest)과 비교해, 18,943장 모두 이름과 해시가 같아야 한다. 빠진 파일, 더 있는 파일, 다른 해시가 하나라도 있으면 중단한다.
  - manifest는 로컬에서 만드는 스크립트(제안: `ml/make_manifest.py`)와 함께 저장소에 둔다. 파일 이름과 해시만 담고 이미지는 담지 않는다.
  - train 중복 정리 목록(`eval/lists/train_dedup_drop.csv`)의 SHA-256도 노트북에 기록한다. 로더가 14,642장을 읽는지 확인한다.
- 발견한 문제: 고정 분할 CSV(`ml/outputs/split/utkface_split.csv`)는 지금 git에 들어 있지 않다. 이 파일은 파일 이름과 레이블만 담는다(`ml/make_split.py` 설명). 제외 목록과 중복 정리 목록이 이 파일에 기대므로, 저장소에 추적하는 것을 제안한다(결정 필요).
- 코드 전달(제안): 저장소의 필요한 파일(`ml/*.py`, `eval/lists/train_dedup_drop.csv`, manifest)을 git 커밋 해시를 이름에 넣은 비공개 Kaggle 데이터셋으로 올린다. 노트북은 그 커밋 해시를 출력하고 체크포인트에 저장한다. 저장소가 공개라면 노트북에서 정해진 커밋을 `git clone`하는 방법도 있다(저장소 공개 여부 미확인).

결정 (2026-12-03, 기획 담당자):
- 고정 분할 CSV를 저장소에 추적한다. Kaggle 검증용 파일 이름·SHA-256 목록도 커밋한다.
  - `.gitignore`의 `ml/outputs/`를 `ml/outputs/*`와 `!ml/outputs/split/`로 바꿨다. 체크포인트와 ONNX는 계속 제외된다.
  - manifest: `ml/outputs/split/utkface_manifest.csv`(18,943행, 파일 이름과 파일 바이트의 SHA-256). `.venv/bin/python ml/make_manifest.py`로 만들며, manifest 자체의 SHA-256은 `50c0ded72b83f75da3cedb4a4027acc3563211d03a94444adf19e8a1831d2051`이다.
  - 분할 CSV의 SHA-256은 `3fd7db7e99446a70ad027b0e851059ecd940bdd80d468861d0c079ca49479a73`로 위와 같다.
- 데이터: 제안대로 비공개 Kaggle 데이터셋에 올린다. UTKFace 원 출처 조건이 비공개 업로드를 허용하는지는 확인하지 못했다(미확인).
- 코드: 저장소가 공개이므로 Kaggle에서 고정한 커밋 해시로 `git clone`한다. 노트북은 `git rev-parse HEAD`를 그 해시와 대조한 뒤 출력하고, 체크포인트에 저장한다.
- Kaggle CLI를 쓸 경우, 인증 CLI 규칙에 따라 출력은 보지 않고 종료 코드만 확인한다.

### 8-2. 버전 처리

- 첫 셀에서 다음을 출력하고, 같은 값을 체크포인트에 저장한다: Python, torch, torchvision, CUDA(`torch.version.cuda`), cuDNN, GPU 이름, 드라이버(`nvidia-smi`), numpy, pillow.
- 순서(기획 담당자가 말한 이전 제안. 문서에서는 원문을 찾지 못했다):
  1. 프로젝트 고정 버전(`torch==2.15.0`, `torchvision==0.29.2`)을 먼저 설치해 본다. Kaggle GPU 드라이버와 맞는 CUDA 빌드여야 한다.
  2. 설치나 GPU 실행이 안 되면 Kaggle에 깔린 버전으로 학습한다. 실제 버전은 체크포인트에 저장한다.
- 로컬 확인(학습 후, 결과 비교 전):
  - 체크포인트를 고정 버전(torch 2.15.0)에서 불러온다.
  - `ml/export_onnx.py`로 opset 17 ONNX를 내보내고 WebGPU 연산자 검사를 통과해야 한다.
  - val 주 평가 집합의 고정 표본(제안: 32장, 시드 0)에서 Kaggle GPU 출력과 로컬 ONNX 출력의 차이를 잰다. 제안 기준은 픽셀 평균 절대 차이의 중앙값 ≤ 1/255(8비트 한 단계)다.

### 8-3. 학습 설정 (제안)

Kaggle 한도 (제3자 자료 기준, Kaggle 공식 문서에서 확인하지 못함, 미확인. 실제 값은 기획 담당자 계정 설정에서 확인):
- 주당 GPU 약 30시간, 세션 최대 12시간.
- GPU는 T4 16GB 두 장. P100은 2026-09-15에 종료되었다고 하나 미확인이다.
- 출처: [fastero.com Kaggle Notebooks 2026](https://fastero.com/blog/kaggle-notebooks), [aifree.dev Kaggle free GPU](https://aifree.dev/offer/kaggle-free-gpu-tpu), [gabrubuilds.com Kaggle free GPU](https://gabrubuilds.com/guides/kaggle-free-gpu/).

| 항목 | 제안 | 근거 |
|---|---|---|
| 모델 | 기존 `ml/cgan.py` 그대로(G, D 각 ch 32, 나이 채널 결합) | 최소 베이스라인. 구조는 바꾸지 않는다 |
| GPU | T4 한 장 | 모델이 작아 두 장 병렬의 이득이 작고 코드가 단순하다 |
| 배치 | 64 | 128px와 작은 모델이라 T4 16GB에 충분하다(메모리 미측정). 14,642장 기준 에폭당 228스텝 |
| 학습률 | G, D 모두 2e-4, Adam β (0.5, 0.999) | DCGAN·pix2pix 계열의 통상값. 기존 코드 기본값 |
| 손실 | hinge 적대 손실 + L1 복원 가중 10 | 기존 코드 그대로 |
| 스텝 | 30,000(약 131 에폭)을 상한으로 제안. 실제 값은 시간 측정 뒤 확정 | 한 세션(12시간) 안에서 여유를 두고 8시간 이내로 끝내는 것이 목표다 |
| 시간 측정 | 본 학습 전에 500스텝 축소판을 돌려 스텝당 시간과 체크포인트 저장을 확인 | 규칙(오래 걸리는 실행 전 축소판). 축소판 결과로 하이퍼파라미터를 고르지 않는다 |
| 시드 | 0 하나 | 할당량 안에서 시드 여러 개는 부담이 크다. 시드 간 편차는 측정하지 않았다는 한계를 기록한다 |
| 체크포인트 | 2,000스텝마다(15개), G·D·두 옵티마이저 상태·스텝·버전 포함. 세션이 끊기면 마지막 체크포인트에서 이어서 학습 | 파일이 작다(현재 smoke 체크포인트 1.8MB). 이어 학습이 가능해야 12시간 제한에 대비할 수 있다 |
| 데이터 | `UTKFace("train")` 기본값(중복 507장 제외, 14,642장) | 7-11 |
| 정밀도 | FP32 | 로컬 ONNX와의 비교를 단순하게 하기 위해서다 |

- 할당량 추정: 시간 측정 축소판(1시간 이내 예상, 미측정)과 본 학습(8시간 이내)을 합쳐 주당 할당량의 약 3분의 1이다.

추가 항목 (2026-12-03, 기획 담당자 요청, 학습 전 기록):

| 항목 | 제안 | 근거 |
|---|---|---|
| Adam β | (0.5, 0.999), G와 D 같음 | DCGAN 논문(Radford 외, arXiv 1511.06434)이 β1 0.9가 학습을 흔들고 0.5가 안정적이었다고 보고했다. pix2pix 등 이후의 조건부 GAN도 같은 값을 쓴다. 적대 학습에서는 모멘텀이 크면 G와 D가 서로를 따라가며 진동하기 쉽다. 이 데이터에서 따로 비교하지는 않았다 |
| 데이터 증강 | 좌우 반전, 확률 0.5, train에만 | 얼굴은 대체로 좌우 대칭이고, 반전해도 나이 레이블은 그대로다. 정렬 템플릿도 거의 대칭이라 정렬 기준이 유지된다(추정). 머리 가르마나 점 같은 비대칭 특징은 바뀌지만 노화 학습과는 관계가 작다고 본다. 반전 외의 증강(색, 크기, 회전)은 정렬 기준을 흔들 수 있어 쓰지 않는다. 구현은 학습 스크립트에 넣으며, val·test·평가에는 쓰지 않는다 |
| 혼합 정밀도 | 쓰지 않음(FP32) | T4는 FP16 텐서 코어로 빨라질 수 있다. 하지만 GAN 손실과 정규화층이 FP16 범위에서 불안정해질 수 있고, 모델이 작아 시간 절약도 작을 것으로 본다(미측정). FP32면 로컬 ONNX(FP32)와의 비교도 단순하다. 시간 측정에서 FP32가 8시간 예산을 넘으면 그때 다시 정한다 |

- 시드: 이번 첫 실행은 시드 0 하나로 충분하다(기획 담당자 결정). CAAE와 HRFAE 방식 모델과의 최종 비교에서는 시드 여러 개로 학습해 편차를 함께 보고할 계획이다(시드 수는 그때 정한다).
- 500스텝 시간 측정은 스텝 수를 정하는 데만 쓴다. 그 실행의 출력(손실, 이미지, 체크포인트)은 해석하지 않는다.

### 8-4. 체크포인트 선택 규칙 (제안, 학습 전 고정 예정)

- 평가 데이터: val **주 평가 집합만** 쓴다. test는 최종 보고 전까지 쓰지 않는다.
- 후보: 4,000스텝마다의 체크포인트와 마지막 체크포인트(약 8개).
- 후보마다 로컬에서 ONNX로 내보내고 연산자 검사를 거친 뒤, 하네스를 15프레임, `--limit 10`(칸당 최대 10장, 시드 0)으로 돌린다. 전체 val 주 평가 집합을 후보마다 돌리면 ArcFace 때문에 한 번에 약 2시간 넘게 걸린다(이미지당 시간으로 계산한 추정).
- 관문(모두 통과해야 후보가 된다):
  1. 나이 순위 실패(정지 출력 또는 ρ 정의 불가)가 이미지의 5% 이하
  2. 생성 프레임 얼굴 미검출이 전체 프레임의 5% 이하. 전체와 Asian 각각에 적용한다.
  3. 인종마다(n ≥ 10) 이미지별 평균 신원 유사도의 중앙값이, 같은 인종의 새 impostor 기준선 p99(7-6-2 인종별 합계)보다 높다. 인종 사이 비교는 하지 않는다.
- 선택: 관문을 통과한 후보 중 전체 ρ 중앙값이 가장 높은 것을 고른다. ρ 차이가 0.01 이내면 신원 유사도 중앙값이 높은 것을 고른다.
- 관문 4(추가, 2026-12-03): 기울기 비율 중앙값 ≥ 0.5. 전체와, n ≥ 10인 인종마다 각각 적용한다.
  - 근거: ρ는 나이 변화의 방향만 보고 크기는 보지 않는다. 기울기 비율 1은 생성 프레임의 예측 나이가 실제 얼굴의 나이 차이만큼 변한다는 뜻이다(기준 기울기 0.7945, 4-6-3).
  - 0.5면 20세에서 89세까지의 타임랩스에서 예측 나이가 약 0.5 × 0.7945 × 69 ≈ 27년 변한다. 실제 얼굴이면 약 55년이 변할 차이다. 그 절반도 못 미치면 노화 효과가 서비스 목적에 비해 너무 약하다고 본다.
  - 위쪽 한계(과노화)는 관문으로 두지 않고 보고만 한다.
  - 0.5는 결과를 보기 전에 정한 값이며, 승인 전에 기획 담당자가 바꿀 수 있다.
- 관문을 통과한 후보가 없으면 고르지 않고 보고한 뒤 멈춘다. 어떤 관문도 완화하지 않는다(기획 담당자 결정).
- 고른 체크포인트만 전체 val 주 평가 집합과 엄격 부분집합으로 다시 평가해 보고한다. 선택에 쓴 표본이 이 집합의 일부라 약간의 선택 편향이 있다는 점도 함께 적는다.
- 5%, 0.01, `--limit 10`, 기울기 비율 관문 0.5는 승인되었다(2026-12-03).
- 일반 cGAN 베이스라인 전용 예외(2026-12-03, 기획 담당자, 학습 전 고정): 모든 관문을 통과한 체크포인트가 없으면, 평가한 모든 체크포인트 중에서 같은 순위 규칙(ρ 중앙값, 0.01 이내면 신원 유사도)으로 하나를 고른다. 이 체크포인트는 모든 보고에 "gate-failing baseline"으로 표시한다.
  - 이유: 일반 cGAN은 이후 모델과 비교하기 위한 기준점이라, 약하더라도 체크포인트가 하나 있어야 한다.
  - CAAE와 HRFAE 방식 모델에는 이 예외를 적용하지 않는다. 그 모델들은 관문을 통과하지 못하면 보고하고 멈춘다.

### 8-5. 학습 준비 (2026-12-03, 학습은 아직 하지 않음)

학습 스크립트 (`ml/cgan.py`):
- `--flip`: 좌우 반전, 확률 0.5. 학습 스크립트 안에서만 적용하므로 val·test·평가에는 쓰지 않는다.
- 이어 학습: 체크포인트 `step_XXXXXX.pt`에 G, D, 두 옵티마이저 상태, 스텝, 인자, 버전(Python, torch, torchvision, CUDA, cuDNN, GPU, 커밋)을 담는다. `--resume`은 출력 폴더의 마지막 체크포인트에서 이어 간다.
  - 에폭마다의 순서, 목표 나이, 반전 여부는 에폭·스텝 번호로 시드를 정한 생성기에서 뽑는다. 그래서 이어 간 실행도 같은 데이터 순서를 본다.
  - 버전 값은 모두 문자열로 저장해 `torch.load(weights_only=True)`로 읽힌다.
- 그 밖의 인자: `--ckpt-every`, `--out-dir`, `--data-dir`, `--workers`, `--log-every`(스텝당 평균 시간 출력), `--commit`.
- 로컬 확인(손실은 해석하지 않음):
  - 배치 4, 반전 켬. 처음부터 6스텝 돈 결과와, 3스텝 체크포인트에서 이어 6스텝까지 돈 결과의 G 가중치 최대 차이가 MPS와 CPU 모두 0이었다.
  - 새 형식 체크포인트로 `ml/export_onnx.py`가 통과했다(연산자 검사 통과, FP32 최대 차이 4.30e-06).

데이터 묶음 (`.venv/bin/python ml/pack_kaggle_dataset.py`):
- `ml/outputs/kaggle_dataset/utkface-split.zip`(커밋 제외, 101.6MB). 내용은 `UTKFace/` 18,943장, `utkface_split.csv`, `utkface_manifest.csv`다.
- 압축 전에 각 파일이 manifest와 같은지 확인한다. 항목을 정렬하고, 다시 압축하지 않고, 시각을 고정해 두 번 만들어도 바이트 단위로 같다. SHA-256은 `e574312eb7debe98f16701e1bce99146f9d1d540adb3d4fbcd6daecf7c133f0e`다.

노트북 (`ml/kaggle/cgan_baseline.ipynb`):
1. 설정: `COMMIT`은 비워 두었다. 푸시한 커밋의 40자 해시를 넣어야 실행된다.
2. 기본 환경의 버전 출력과 `nvidia-smi`.
3. 고정 버전 torch(`torch==2.15.0`, `torchvision==0.29.2`)를 `/tmp`의 별도 폴더에 설치한다. CUDA 연산까지 되면 그것으로, 아니면 Kaggle 기본 버전으로 학습한다.
4. 공개 저장소를 clone하고 `COMMIT`으로 체크아웃한 뒤 `rev-parse`로 대조한다.
5. 데이터 검증. 하나라도 다르면 "Not training"으로 멈춘다.
   - 분할 CSV와 manifest의 SHA-256(데이터셋 쪽과 저장소 쪽 모두)
   - 18,943장 전부의 이름과 해시(빠진 파일, 남는 파일, 해시 불일치)
   - 로더가 읽는 train 장수 14,642
6. 500스텝 시간 측정. 측정한 스텝당 시간으로 `min(30000, 8시간 ÷ 스텝당 시간)`을 2,000 단위로 내린 값을 본 학습 스텝 수로 정한다. 출력은 해석하지 않는다.
7. 본 학습. 배치 64, 반전, 2,000스텝마다 체크포인트, `--resume`. 로그는 `train.log`에 남긴다.
8. 실행 기록 `run_record.json`: 커밋, 버전, 고정 버전 사용 여부, 데이터 해시, 스텝당 시간, 스텝 수, 체크포인트별 SHA-256.

- 로컬 확인: Kaggle 경로만 임시 폴더로 바꿔 1, 2, 4, 5단계를 실행했다(설치 단계 제외, GPU 없음). 압축을 푼 데이터에서 모든 검증이 통과했고 train 14,642장을 읽었다. 이미지 한 장의 끝에 1바이트를 붙인 사본으로 다시 돌리자 "DATA VERIFICATION FAILED: ['hash 1']"로 멈췄다. 6~8단계는 CUDA가 없어 로컬에서 실행하지 않았다.

기획 담당자 작업 순서 (Kaggle 화면 구성은 바뀔 수 있다. 아래는 2026-12-03 기준 일반적인 순서이며 화면에서 확인하지는 않았다):
1. 이 브랜치의 커밋을 GitHub에 푸시한다. 노트북의 `COMMIT`에는 `ml/cgan.py`, 노트북, 목록 파일이 들어간 그 커밋의 40자 해시를 넣는다(`git rev-parse HEAD`).
2. 로컬에서 `.venv/bin/python ml/pack_kaggle_dataset.py`를 실행한다. 출력된 SHA-256이 위 값과 같은지 본다.
3. Kaggle에서 Datasets → New Dataset을 고르고 `utkface-split.zip`을 올린다. 제목은 예를 들어 `utkface-split`으로 하고, 공개 범위를 **Private**로 둔 채 만든다. Kaggle이 압축을 풀든 zip 그대로 두든 노트북이 둘 다 처리한다.
4. Code → New Notebook → File → Import Notebook에서 `ml/kaggle/cgan_baseline.ipynb`를 가져온다.
5. 노트북 오른쪽 패널에서 Add Input → Your Datasets로 3번 데이터셋을 붙인다. Accelerator는 GPU(T4)로, Internet은 On으로 둔다. 계정의 전화 인증이 필요할 수 있다(미확인).
6. 첫 셀의 `COMMIT`에 1번 해시를 넣는다.
7. Save Version → Save & Run All로 일괄 실행한다(세션 12시간 이내). 남은 GPU 할당량은 계정 설정에서 먼저 확인한다.
8. 끝나면 Output에서 `cgan/` 폴더(체크포인트, `train.log`, `run_record.json`)를 내려받아 로컬 `ml/outputs/cgan_kaggle/`(커밋 제외)에 둔다. 다운로드 폴더에서 터미널 `mv`가 `Operation not permitted`로 실패하면 Finder로 옮긴다.
- 내려받은 뒤의 로컬 확인(8-2)과 체크포인트 선택(8-4)은 그다음 단계다.

### 8-6. Kaggle 실행 결과와 로컬 확인 (2026-12-03, 체크포인트 선택 전)

실행 기록 (`ml/outputs/cgan_kaggle/cgan/run_record.json`, 커밋 제외):
- 코드 커밋 `36ff981febb764a1f04352a2e2ef0f2c7a649745`(clone한 저장소의 `rev-parse`와 같음).
- 버전: 고정 버전이 설치되고 GPU 확인을 통과해 학습에 쓰였다.
  - Python 3.13.16, torch 2.15.0+cu132, torchvision 0.29.2+cu132, CUDA 13.2, cuDNN 92600, GPU Tesla T4, numpy 2.5.5, pillow 13.0.0
- 데이터: 분할 CSV와 manifest 해시가 일치했고, train 14,642장을 읽었다.
- 시간 측정: 500스텝, 스텝당 0.2827초. 규칙대로 계산하면 min(30000, 8시간 ÷ 0.2827초 ≈ 101,874스텝)이 2,000 단위로 30,000이다. 따라서 본 학습은 상한인 30,000스텝이다. 본 학습의 평균은 스텝당 0.2886초였고, 약 2.4시간이다(로그의 스텝당 시간으로 계산).
- 완료: `train.log`(166줄)는 `step 30000`과 `saved .../step_030000.pt`로 끝난다. error, traceback, exception, warning이라는 단어는 없다. 체크포인트 15개(2,000스텝 간격)의 SHA-256이 실행 기록과 모두 같다. 손실 값은 해석하지 않는다.

기획 담당자가 물은 두 가지:
- GPU 한 장만 썼는가: 세션은 T4 두 장이었다.
  - `ml/cgan.py`는 `torch.device("cuda")` 하나에 모델을 올리고 `DataParallel`이나 분산 학습을 쓰지 않는다. 따라서 코드상으로는 0번 GPU 하나만 쓴다.
  - 학습 중의 GPU 사용량 기록(`nvidia-smi`)은 남지 않아 실행 중에 직접 확인하지는 못했다.
- numpy: 고정 버전 환경의 numpy는 2.5.5이고, Kaggle 기본은 2.1.3이었다(기획 담당자 확인). 로컬 `.venv`도 numpy 2.5.5라 버전이 같다.
  - 체크포인트에는 텐서와 문자열·숫자만 들어 있고 `weights_only=True`로 읽힌다. 따라서 numpy 버전은 불러오기에 영향을 주지 않는다.
  - 내보내기는 로컬 numpy로 한다.
  - 학습 쪽 Python은 3.13.16이고 로컬은 3.12.10이다. 불러오기는 이 차이와 관계없이 성공했다.

8-2 로컬 확인 (마지막 체크포인트 `step_030000.pt`):
- 고정 버전으로 불러오기: 통과. 로컬 torch 2.15.0, torchvision 0.29.2, CPU, `weights_only=True`.
- ONNX 내보내기와 연산자 검사: 통과(`ml/outputs/onnx/cgan_kaggle_s030000.onnx`). PyTorch(CPU) 대비 최대 차이는 FP32 1.52e-05, FP16 6.24e-03이다. Reshape는 WebGPU 표에 GPU 커널이 없어 CPU에서 돈다는 경고가 나왔다(이전 smoke와 같음).
- **Kaggle GPU 출력과 로컬 ONNX 출력의 차이: 확인할 수 없음.** 8-2는 val 주 평가 집합의 고정 표본 32장(시드 0)에서 이 차이를 재기로 했다. 그러나 노트북(`ml/kaggle/cgan_baseline.ipynb`)에 그 표본의 GPU 출력을 저장하는 단계를 넣지 않았다(구현 누락). 그래서 이 확인은 하지 않았고, 8-4 체크포인트 선택도 하지 않았다.
- 결정 필요(선택지):
  - A. Kaggle에서 짧은 추가 실행으로 체크포인트들의 GPU 출력을 표본 32장에 저장하고 내려받아 비교한다. 학습은 하지 않으므로 GPU 시간이 적게 든다(미측정).
  - B. 로컬 PyTorch(CPU)와 ONNX의 비교(위의 1.52e-05)로 대신한다. GPU에서의 수치 차이는 확인하지 못한 채로 남는다.

결정 (2026-12-03, 기획 담당자): B. 8-2에서 벗어나는 변경으로 기록한다.
- 근거: 평가와 브라우저는 둘 다 체크포인트에서 내보낸 ONNX를 돌린다. Kaggle GPU 출력은 어디에도 쓰이지 않는다. 평가하고 배포하는 대상을 지키는 비교는 같은 체크포인트의 PyTorch 대 ONNX이며, 이것은 통과했다(FP32 1.52e-05).
- 이 변경은 생성기 평가 결과를 하나도 보기 전에 했다.
- GPU 한 장만 썼는지는 직접 측정하지 않았다(코드상 한 장).

### 8-7. 체크포인트 선택 결과 (2026-12-04, val 주 평가 집합만, test 미사용)

- 실행: `eval/select_checkpoint.py` (커밋 ffed7c1, SHA-256 427c5ea6…5341), `eval/harness.py` (SHA-256 244b6fd8…f97e). 15프레임, seed 0. 8개 후보 모두 ONNX 내보내기와 연산자 검사를 통과했다.
- 후보 평가: 셀당 최대 10장, n 287. 규칙은 8-4 그대로이고, 결과를 본 뒤 바꾸지 않았다.

| 단계 | ρ 중앙값 | 신원 중앙값 | G2 미검출 (전체/동양인) | G4 slope ratio (전체/동양인) | 판정 |
|---|---|---|---|---|---|
| 4k | 0.586 | 0.834 | 0.000/0.000 | 0.034/0.022 | FAIL |
| 8k | 0.671 | 0.792 | 0.004/0.012 | 0.039/0.031 | FAIL |
| 12k | 0.600 | 0.789 | 0.002/0.002 | 0.031/0.027 | FAIL |
| 16k | 0.621 | 0.767 | 0.002/0.003 | 0.040/0.018 | FAIL |
| 20k | 0.593 | 0.765 | 0.001/0.000 | 0.034/-0.003 | FAIL |
| 24k | 0.818 | 0.745 | 0.002/0.002 | 0.060/0.029 | FAIL |
| 28k | 0.707 | 0.716 | 0.000/0.001 | 0.049/0.023 | FAIL |
| 30k | 0.686 | 0.711 | 0.008/0.015 | 0.058/-0.018 | FAIL |

- 모든 후보가 G1(순위 실패 0.000), G2, G3(다섯 인종 모두 신원 중앙값 0.661~0.842 > impostor p99 0.166~0.252)를 통과했다. G4는 모든 후보가 전체와 다섯 인종 모두에서 실패했다(-0.018~0.110, 기준 0.5).
- 선택: **24k, gate-failing baseline** (8-4 베이스라인 전용 예외). ρ 0.818로 가장 높고, 2위(28k 0.707)와 0.01 넘게 차이 나서 신원 동점 규칙은 쓰지 않았다.
- 24k 전체 재평가 (val 주 평가 집합 1,766장 / 엄격 부분집합 1,606장), 인종별:

| 인종 | n | ρ | slope ratio | MAE | 신원 | 미검출 프레임 | 엄격: ρ / ratio / 신원 |
|---|---|---|---|---|---|---|---|
| White | 743 | 0.754 | 0.045 | 20.94 | 0.717 | 38 | 0.752 / 0.046 / 0.718 |
| Black | 378 | 0.730 | 0.043 | 23.31 | 0.735 | 34 | 0.729 / 0.042 / 0.734 |
| Asian | 227 | 0.371 | 0.025 | 22.82 | 0.688 | 3 | 0.327 / 0.022 / 0.679 |
| Indian | 314 | 0.880 | 0.081 | 21.50 | 0.727 | 4 | 0.871 / 0.079 / 0.725 |
| Others | 104 | 0.807 | 0.062 | 22.22 | 0.691 | 4 | 0.789 / 0.061 / 0.677 |
| 전체 | 1766 | 0.757 | 0.050 | 21.86 | 0.719 | 83 | 0.750 / 0.050 / 0.718 |

- 관찰 (해석은 보류): 동양인 20대 셀(n 125)의 ρ가 0.036, ratio가 -0.001로 다른 인종 20대(0.729~0.877)보다 크게 낮다. 목표 나이별 bias는 20대 +16.56년, 80대 -42.61년으로, 출력 나이가 목표 나이를 거의 따라가지 않는다.
- 전체 로그: `eval/results/cgan_selection/` (커밋하지 않음). 24k의 셀당 10장 평가 CSV는 같은 이름의 전체 재평가 CSV로 덮어써졌다. 셀당 10장 요약은 `harness_s024000.log`에 남아 있다.
- 관찰 항목 (2026-12-04, 기획 담당자): Asian의 ρ는 0.371로 전체 0.757보다 낮고, Asian 20대 셀은 0에 가깝다(0.036). 하지만 생성기는 어느 집단에서도 나이를 거의 바꾸지 못한다(기울기 비율 0.025~0.081). 이 수준에서는 ρ가 생성기보다, 평가 모델이 각 집단의 거의 같은 프레임들을 얼마나 안정적으로 읽는지에 좌우될 수 있다. 결론을 내리지 않고, HRFAE 방식 모델에서 다시 확인한다.

## 9. 학습 손실용 나이 회귀 모델 학습 (제안 2026-12-04, 승인 2026-12-04, 학습 전)

4-3에서 승인한 모델의 학습 계획이다. 학습은 승인 뒤에 한다.

### 9-1. 용도 (다시 명시)

- 이 회귀 모델은 생성기 학습의 나이 손실에만 쓴다. **평가에는 절대 쓰지 않는다.** 나이 평가는 MiVOLO(4-6)가 맡는다. 생성기 체크포인트 선택, 하네스, 보고서의 어떤 수치에도 이 모델의 예측을 쓰지 않는다.
- 생성기 학습 중에는 가중치를 고정한다(4-3).

### 9-2. 구조와 학습 설정

| 항목 | 제안 | 근거 |
|---|---|---|
| 구조 | torchvision ResNet-18, `fc`를 출력 1개(나이, 년)로 교체 | 4-3 승인 |
| 초기화 | ImageNet 가중치(`ResNet18_Weights.IMAGENET1K_V1`) | 4-3 승인. 이용 조건은 아래 참고 |
| 입력 | 128×128, `[-1, 1]` 정렬 얼굴. 모델 안에서 `[0, 1]`로 바꾸고 ImageNet 평균·표준편차로 정규화한다 | 생성기 출력(`[-1, 1]`)을 그대로 넣고 기울기가 흐르게 하기 위해서다 |
| 목표값 | 분할 CSV의 실제 나이(년). `data.py`가 주는 정규화 나이를 `ml/age.py`의 `denormalize`로 되돌린다 | train과 val의 나이는 모두 20~89세 안에 있어 손실 없이 되돌아간다(확인함) |
| 손실 | L1 | 4-3 승인 |
| 최적화 | Adam, 학습률 1e-4, 모든 층 학습, 배치 64, FP32, 시드 0 | 사전학습 모델을 미세조정할 때 흔히 쓰는 작은 학습률이다. 이 데이터에서 비교하지는 않았다 |
| 증강 | 좌우 반전 0.5, train에만 | 8-3과 같은 근거 |
| 에폭 | 최대 30, val 주 평가 집합 MAE가 5에폭 동안 나아지지 않으면 멈춘다. MAE가 가장 낮은 에폭의 가중치를 남긴다 | 시간 예산 안에서 상한을 둔다 |

- ImageNet 가중치 이용 조건 (2026-12-04, 기획 담당자 결정): 조건은 미확인으로 기록한다. 이 가중치와, 이를 미세조정한 회귀 모델은 학습에만 쓰고 제품이나 브라우저로 배포하지 않는다. MiVOLO, ArcFace와 같은 이유다(4절, 4-7).
  - 파일: torchvision이 내려받은 `resnet18-f37072fd.pth`, SHA-256 앞 16자리 `f37072fd47e89c5e`(파일 이름의 해시 접두어와 같음). `~/.cache/torch/hub/checkpoints/`에 있으며 커밋하지 않는다.
- 구현: `ml/age_regressor.py`. 학습 뒤 가장 좋은 체크포인트를 `weights_only`로 다시 불러와 9-5 기준으로 채점한다. `--report-only`로 채점만 다시 할 수 있다. 이어 학습 기능은 없다(1시간 이내 로컬 실행이라 두지 않았다).

### 9-3. 데이터

- 학습: `UTKFace("train")` 기본값(중복 507장 제외, 14,642장, 7-11).
- 조기 종료: val 주 평가 집합(val 1,897장에서 `eval/lists/main_exclusions.csv` 131장 제외, 1,766장).
- test는 쓰지 않는다.
- 한계: 같은 val 주 평가 집합으로 조기 종료와 수용 판정을 함께 하므로, 수용 판정의 MAE가 약간 낙관적일 수 있다.

### 9-4. 학습 장소와 시간 (축소판 측정, 2026-12-04)

- 측정: 무작위 초기화 ResNet-18로 50스텝(워밍업 10스텝 제외), 배치 64, 실제 train 로더, Adam, L1. 출력은 저장하지 않았고 해석하지 않았다. 측정 스크립트: `ml/age_regressor_timing.py` (`.venv/bin/python ml/age_regressor_timing.py mps 4`). 측정할 때는 저장소 밖 임시 파일이었고, 경로 처리와 설명만 고쳐 옮겼다.
  - MPS, 로더 workers 0: 0.408초/스텝. val 1,897장 순전파 4.5초.
  - MPS, 로더 workers 4: 0.358초/스텝.
  - 에폭당 228스텝.
  - 측정 당시 이 Mac의 스왑 사용량이 많았다(4GB 중 약 3.4GB). 실제 속도는 다를 수 있다.
- 추정: 30에폭 상한이면 228 × 30 × 0.358초 ≈ 41분이다(workers 0이면 약 47분). 에폭마다 하는 val 확인은 몇 초로 작다.
- 제안: **로컬 MPS**. 1시간 안에 끝날 것으로 보이고, Kaggle 할당량과 데이터 업로드 과정이 필요 없다. Kaggle T4에서의 속도는 측정하지 않았다.
- 학습 전에 2에폭 축소판으로 체크포인트 저장과 다시 불러오기를 먼저 확인한다. 축소판의 출력은 해석하지 않는다.
  - 확인 (2026-12-04, 커밋 전 코드): `ml/age_regressor.py --epochs 2`를 저장소 밖 폴더로 실행했다. 종료 코드 0, 2에폭 완료, `best.pt` 저장 후 `weights_only`로 다시 불러와 채점까지 끝났다. 저장 시점의 val MAE와 다시 불러와 계산한 값의 차이는 0.002년이었다(출력 자리수 차이). 축소판의 MAE와 판정 결과는 해석하지 않으며 어떤 결정에도 쓰지 않는다.
- 결정 (2026-12-04, 기획 담당자): 로컬 MPS에서 학습한다.

### 9-5. 수용 기준 (승인, 2026-12-04, 학습 전 고정)

| 기준 | 값 (승인) | 근거 |
|---|---|---|
| val 주 평가 집합 전체 MAE | 6.0년 이하 | MiVOLO는 같은 128px 경로로 val 원본 전체에서 MAE 5.69년이었다(4-6-1, 주 평가 집합과 같은 집합은 아님). 나이 손실 모델의 오차는 생성기에 잘못된 나이 신호로 전달된다. 평가 모델보다 크게 나쁘면 생성기가 그 오차를 배운다. 그래서 평가 모델 수준에 작은 여유(약 0.3년)를 둔다 |
| 연령대별 편향(부호 있는 평균 오차) | n ≥ 30인 연령대마다 절댓값 5.0년 이하 | 4-6과 같은 기준이다. 편향이 있으면 생성기가 그 연령대를 계속 더 늙히거나 덜 늙히도록 밀린다 |

- 보고: 전체, 연령대별(20대~80대), 인종별(Asian을 따로 적는다), 연령대 × 인종별로 n, MAE, 편향, 표준편차를 보고한다.
  - 최소 표본: 연령대 판정은 n ≥ 30(4-6). 연령대 × 인종 칸은 n ≥ 10일 때만 요약하고, 그 밖은 n만 적는다.
  - 현재 val 주 평가 집합의 연령대별 n: 20대 680, 30대 428, 40대 215, 50대 213, 60대 121, 70대 61, 80대 48. 모두 30 이상이다. 인종별 n: White 743, Black 378, Asian 227, Indian 314, Others 104.
  - 인종별 기준은 두지 않고 보고만 한다(4-6과 같음).
  - "UTKFace 레이블과의 일치도이며 참 나이 정확도가 아니다"를 함께 적는다.
- 불합격 처리 (2026-12-04, 기획 담당자 결정, 학습 전 고정):
  - 전체 MAE 기준을 넘으면 이 모델을 쓰지 않는다. 보고하고 멈춘다. 기준은 완화하지 않는다.
  - 연령대 편향 기준을 넘는 연령대가 있어도 다시 학습하지 않고 회귀 모델을 채택한다. 이 모델은 평가 모델이 아니라 학습 손실이기 때문이다. 기준을 넘은 연령대는 기록한다.
  - 위험 (기록): 회귀 모델과 MiVOLO가 둘 다 고령 얼굴을 낮게 추정하면, 생성기는 고령 목표를 지나치게 늙히고 MiVOLO는 그 결과를 목표에 맞다고 읽을 수 있다. 두 편향이 서로를 가릴 수 있다.
  - 그래서 기준을 넘은 연령대가 있으면, HRFAE 방식 모델의 평가에 그 연령대를 목표로 한 출력을 사람이 눈으로 확인하는 절차를 반드시 넣는다.
  - 결과를 본 뒤 하이퍼파라미터를 바꿔 다시 학습하지 않는다. 다시 학습하려면 새 제안으로 기록한다.
- 6.0년과 5.0년은 결과를 보기 전에 정했고 승인되었다(2026-12-04).

### 9-6. 학습과 수용 판정 결과 (2026-12-04, val 주 평가 집합만, test 미사용)

- 실행: `caffeinate -i nice .venv/bin/python ml/age_regressor.py --commit 4465322d0c1f1dc3b2ad11eae2120c2edaed8b0d`, 로컬 MPS. 시작 전 작업 트리에 커밋되지 않은 변경이 없고 학습 스크립트가 이 커밋과 같음을 확인했다. `ml/age_regressor.py` SHA-256 `bc55449d…c1e2`.
- 학습: 14에폭에서 조기 종료(9에폭 뒤 5에폭 동안 나아지지 않음). 가장 좋은 체크포인트는 9에폭, 저장 시 val 주 평가 집합 MAE 5.245년. 에폭당 119~147초로, 9-4의 축소판 추정(약 82초)보다 느렸다. 전체 약 30분.
- 체크포인트: `ml/outputs/age_regressor/best.pt` (SHA-256 `41ae21e8…c388`, 커밋하지 않음). 로그 `train.log`, 이미지별 예측 `val_main_predictions.csv`.
- 수용 판정 출력 그대로:

```
age regressor acceptance (docs/model-plan.md 9-5), val main set, predicted - label, years
NOTE: agreement with UTKFace labels (DEX estimates checked by humans), not true age accuracy
NOTE: training loss only, never used for evaluation

overall  n 1766  MAE/bias/SD   5.24   -0.28   7.13  MAE <= 6.0: PASS

decade      n    MAE    bias     SD  |bias| <= 5.0 (judged when n >= 30)
20s      680   3.69   +3.03   4.84  PASS
30s      428   5.09   -0.22   6.16  PASS
40s      215   6.69   -1.75   7.96  PASS
50s      213   5.82   -2.52   7.04  PASS
60s      121   6.31   -4.10   7.20  PASS
70s       61   9.19   -8.05   7.70  FAIL
80s       48  11.87  -11.63   8.22  FAIL

race        n    MAE    bias     SD  (reported only, no criterion)
White      743   6.01   -0.26   7.89
Black      378   5.05   -0.68   7.17
Asian      227   3.84   -0.43   5.27  (main audience, always reported separately)
Indian     314   4.81   -0.24   6.59
Others     104   4.83   +1.24   6.23

decade race        n    MAE    bias     SD  (summarized when n >= 10)
20s    White      186   5.11   +4.65   6.29
20s    Black      167   3.38   +2.76   4.53
20s    Asian      125   2.34   +1.03   3.07
20s    Indian     142   3.36   +2.78   3.92
20s    Others      60   3.75   +3.50   3.76
30s    White      163   5.50   +0.94   6.74
30s    Black      120   4.68   -1.65   5.17
30s    Asian       52   4.61   -0.39   5.46
30s    Indian      67   4.89   -0.65   5.91
30s    Others      26   5.96   +0.49   7.30
40s    White      111   6.66   -0.47   7.97
40s    Black       36   6.56   -2.38   8.09
40s    Asian       16   7.56   -2.80   8.66
40s    Indian      40   6.26   -3.07   7.16
40s    Others      12   7.68   -5.91   7.77
50s    White      129   5.32   -1.71   6.63
50s    Black       26   6.39   -2.64   7.31
50s    Asian       11   7.73   -5.51   8.15
50s    Indian      42   6.63   -4.04   7.86
50s    Others       5 n < 10, not summarized
60s    White       77   5.82   -3.22   6.80
60s    Black       18  10.09   -9.23   8.25
60s    Asian        9 n < 10, not summarized
60s    Indian      16   6.06   -3.93   7.09
60s    Others       1 n < 10, not summarized
70s    White       42   8.93   -7.87   7.09
70s    Black        7 n < 10, not summarized
70s    Asian        7 n < 10, not summarized
70s    Indian       5 n < 10, not summarized
70s    Others       0 n < 10, not summarized
80s    White       35  10.65  -10.33   6.97
80s    Black        4 n < 10, not summarized
80s    Asian        7 n < 10, not summarized
80s    Indian       2 n < 10, not summarized
80s    Others       0 n < 10, not summarized

RESULT: overall MAE PASS; decades over the bias limit: 70s, 80s
Regressor adopted as the training-loss age model.
Bias-failing decades are recorded; the HRFAE-style evaluation must include a human
visual check of outputs targeting them (9-5 decision 2026-12-04).
```

- 판정: 전체 MAE 5.24년으로 6.0년 기준을 통과했다. 연령대 편향은 70대(-8.05년)와 80대(-11.63년)가 기준을 넘었다.
- 9-5 처리 규칙에 따라 다시 학습하지 않고 **학습 손실용 나이 모델로 채택**한다. 기준을 넘은 연령대: **70대, 80대**.
  - 이 두 연령대는 MiVOLO도 같은 방향으로 기준을 넘었다(4-6-1, 70대 -6.71년, 80대 -10.49년). 9-5에 적은 "두 편향이 서로를 가릴 수 있다"는 위험이 이 연령대에 해당한다.
  - 따라서 HRFAE 방식 모델의 평가에는 70대와 80대를 목표로 한 출력을 사람이 눈으로 확인하는 절차를 넣는다.
- 이 수치는 "UTKFace 레이블과의 일치도"이며 참 나이 정확도가 아니다. 조기 종료와 판정에 같은 집합을 썼으므로 약간 낙관적일 수 있다(9-3).
- 이 모델은 학습 손실 전용이며 평가에는 쓰지 않는다(9-1).

## 10. HRFAE 방식 모델 (제안 2026-12-04, 10-7 결정 2026-12-04(10-8), 학습 전)

출처: Yao 외, "High Resolution Face Age Editing", arXiv 2005.04410 v1(2026-12-04 확인, HTML 본문 기준). 공식 저장소의 코드와 가중치는 보지도 쓰지도 않는다(CLAUDE.md). 아래 "논문"은 이 arXiv 본문을 뜻한다.

### 10-1. 구조 (128px)

| 부분 | 논문 (1024px, 부록 표 2) | 제안 (128px) |
|---|---|---|
| 인코더 | Conv 9×9 s1 32 → Conv 3×3 s2 64 (skip 1) → Conv 3×3 s2 128 (skip 2) → 잔차 블록 4개(128). 각 conv 뒤 InstanceNorm + LeakyReLU 0.2, reflection padding | 같음. 특징 맵은 32×32×128 |
| 나이 변조 | 나이 one-hot → 완전연결 1층 + sigmoid → 128차원 w, 특징에 채널별 곱 | 정규화 나이 스칼라(`[1]`, 계약 그대로) → Linear(1, 64) → LeakyReLU → Linear(64, 128) → sigmoid → 채널별 곱. 입출력 계약 때문에 one-hot 대신 작은 네트워크를 쓴다. `ConstantOfShape` 없이 곱셈만 쓴다 |
| 디코더 | skip 2와 결합 → 최근접 2배 업샘플 → Conv 64 → skip 1과 결합 → 업샘플 → Conv 32 → Conv 9×9 3 | 같음. 마지막에 tanh(계약의 출력 범위 `[-1, 1]`). 논문은 마지막 활성화를 적지 않았다 |
| 판별기 | PatchGAN(pix2pix), 4×4 conv 6개, 나이 조건 없음. BatchNorm, spectral norm | PatchGAN에 나이 조건을 넣는다(10-2 참고) |

- 표 2에는 skip 행에 채널 수가 없다. skip 1을 64채널 conv 뒤(64×64), skip 2를 128채널 conv 뒤(32×32)로 읽었다. skip은 변조 전의 인코더 특징이다. 논문은 skip 특징을 변조하는지 적지 않았다. 변조를 거치지 않는 skip으로 나이 정보가 새어 나갈 수 있다는 위험이 있다(추정).
- 입출력 계약은 바꾸지 않는다: `image [1,3,128,128]`, `age [1]`(정규화), `output [1,3,128,128]`.
- 크기 (임시 스크립트로 측정, 무작위 가중치): 생성기 1,484,163 파라미터, FP16 약 2.97MB, FP32 약 5.94MB, 이미지 1장당 약 2.82 GMACs. 일반 cGAN 생성기는 269,699 파라미터, 0.39 GMACs다. 연산의 대부분은 32×32의 잔차 블록과 128×128의 9×9 conv다.
- 브라우저 벤치마크와의 비교: iPhone WebGPU에서 Medium FP16이 이미지당 32ms였다. 하지만 Medium 모델의 파라미터 수와 연산량은 저장소에 기록되어 있지 않다(미확보). 그래서 이 모델이 32ms보다 빠를지 느릴지 말할 수 없다.
  - 제안: 학습 전에 무작위 가중치로 이 구조를 ONNX(FP16)로 내보내 Mac의 Chrome과 Safari에서 속도를 잰다. iPhone은 HTTPS 배포 뒤에 잰다(남은 항목). 느리면 잔차 블록을 2개로 줄이는 안을 그때 따로 제안한다.
- 내보내기 위험: reflection padding은 ONNX `Pad`(reflect 모드)가 된다. `Pad`는 고정 버전 WebGPU 연산자 목록에 있지만, 목록 검사는 연산자 이름만 본다. reflect 모드의 브라우저 동작은 위 속도 측정 때 출력 비교로 확인한다. 안 되면 zero padding으로 바꾸는 안을 제안한다. spectral norm은 내보내기 전에 제거해 일반 가중치로 굳힌다.

### 10-2. 손실과 가중치

| 항목 | 제안 | 근거 |
|---|---|---|
| 복원 | `‖G(x, a_src) − x‖₁`, 가중치 10 | 논문 식 (4), 512px 단계의 λ_recon 10. 일반 cGAN의 L1 가중치 10과도 같다. 원본 나이 `a_src`는 UTKFace 레이블을 쓴다. 논문은 레이블 없는 FFHQ라 분류기 추정값을 썼지만, 우리는 레이블이 있고 회귀 모델의 편향이 원본 나이에 섞이지 않는다 |
| 적대 | LSGAN(논문 식 (2), (3)), 가중치 1, R1 정규화 γ 10 | 논문 그대로 |
| 판별기 나이 조건 | 입력에 나이 채널을 붙인다(`ml/cgan.py`의 판별기와 같은 방식) | 기획 담당자 요청. 단, 논문 4.5절의 비교 실험에서는 나이 조건 판별기(네 연령 집단, projection)를 시험했다가 조건 없는 판별기를 택했다. train 분할(중복 제거 전)의 연령대별 수는 20대 5,874, 70대 559, 80대 404장이다. 나이 조건 판별기는 진짜 고령 얼굴이 적어 고령 조건을 약하게 학습할 수 있다(추정). **결정됨(10-8): 조건 없는 판별기. 나이 조건 판별기 요청은 철회되었다** |
| 나이 | `|R(G(x, t)) − t| / 34.5`, 가중치 1. `R`은 9절의 고정된 회귀 모델, `t`는 `denormalize`한 목표 나이(년) | 논문 식 (1)은 DEX 분류기에 대한 교차 엔트로피, λ_class 0.1이다. 우리 회귀 모델은 년 단위 L1이라 그대로 옮길 수 없다. 34.5(정규화의 반폭)로 나눠 처음 값이 복원 손실(10 × 픽셀 L1)과 비슷한 크기가 되게 했다(추정, 측정하지 않음) |
| 신원 | 첫 학습에서는 넣지 않는다 | 논문 식 (5)에 신원 손실이 없다. 신원 보존은 복원 손실과 skip이 맡는다. 학습 손실용 신원 모델(FaceNet, VGGFace2)은 데이터 이용 조건이 미확보이고 새 의존성(`facenet-pytorch`, 현재 미설치)이 필요하다. 신원 보존은 8-4의 관문 3(ArcFace, 평가 전용)으로 확인한다 |

- 목표 나이 뽑기: 정수 20~89에서 `|t − a_src| ≥ 25`를 만족하는 값을 균등하게 뽑는다. 논문은 20~69에서 25 이상이다(4.2절). 우리 범위는 나이 계약(20~89)을 따른다. 논문이 69세에서 멈춘 이유는 분류기 학습 데이터가 주로 20~65세였기 때문이다(부록 B). 이 점은 10-3과 연결된다.
- 데이터 균형: 논문은 StyleGAN 합성 이미지로 나이 분포를 고르게 맞췄다. 우리는 합성 데이터를 쓰지 않는다. train은 고령 얼굴이 적다. 목표 나이는 균등하게 뽑으므로 나이 손실은 고령 목표에도 걸리지만, 판별기가 보는 진짜 고령 얼굴은 적다.
- 하이퍼파라미터는 위 값 하나로 고정한다. 탐색하지 않는다.

### 10-3. 회귀 모델과 MiVOLO의 같은 방향 편향 (선택지, 10-8에서 C + E로 결정)

회귀 모델(9-6: 70대 -8.05년, 80대 -11.63년)과 MiVOLO(4-6-1: 70대 -6.71년, 80대 -10.49년)는 둘 다 고령 얼굴을 7~12년 어리게 읽는다. 나이 손실은 85세 목표에서 회귀 모델이 85세로 읽을 때까지, 즉 실제로는 더 늙은 얼굴 쪽으로 생성기를 민다. MiVOLO도 같은 방향으로 어리게 읽으므로, 지나치게 늙은 결과를 목표에 맞다고 볼 수 있다. Claude는 고르지 않는다.

| 안 | 내용 | 장점 | 단점 |
|---|---|---|---|
| A. 목표 나이 재매핑 | 나이 손실의 목표를 `t` 대신 `m(t)`로 둔다. `m(t)`는 "실제 t세 얼굴을 회귀 모델이 읽는 평균값"이다. 회귀 모델이 실제 85세 얼굴을 74세 정도로 읽으면, 생성 결과도 74세 정도로 읽히는 것을 목표로 삼는다 | 회귀 모델의 편향을 손실 안에서 직접 상쇄한다. 구조 변경이 없다 | `m(t)`를 train으로 추정하면, 회귀 모델이 train에 맞춰져 있어 편향이 작게 나와 덜 보정된다. val로 추정하면 평가 집합의 정보가 학습 신호로 들어간다. 고령 표본이 적어 `m(t)`가 흔들린다(직선 맞춤 등으로 완화) |
| B. 고령 목표에서 나이 손실 줄이기 | 목표 70세 이상에서 나이 손실 가중치를 줄이거나 끈다. 70세 이상은 연속 변조와 판별기에 맡긴다 | 편향된 신호가 고령 목표에 들어가지 않는다. 단순하다 | 고령 쪽 노화 신호가 약해져, 70~89세 출력이 60대와 비슷하게 멈출 수 있다. 판별기 쪽 고령 데이터도 적다 |
| C. 학습 나이 범위를 20~69세로 줄이기 | 논문처럼 목표를 20~69세에서만 뽑는다. 계약은 20~89 그대로 두고, 70세 이상은 외삽으로 둔다 | 두 모델이 편향 기준을 통과한 구간만 학습에 쓴다 | 70~89세 출력은 학습되지 않은 외삽이라 품질을 보장할 수 없다. 서비스 나이 범위(미결정)와도 연결되는 결정이다 |
| D. 회귀 모델의 편향을 줄여 다시 학습 | 연령대별 가중치나 균형 표집으로 9절 회귀 모델을 새로 학습한다(새 제안으로 기록) | 원인 쪽을 고친다 | 시간이 들고, 고령 표본 자체가 적어 편향이 줄어든다는 보장이 없다. 9-5 규칙에 따라 새 제안과 새 수용 판정이 필요하다 |
| E. 손실은 그대로, 탐지만 | 손실은 바꾸지 않고 10-4의 사람 확인과 하네스의 `bias-eval` 열로 과노화를 탐지해 보고한다 | 추가 작업이 없다 | 위험을 줄이지 않고 드러내기만 한다 |

- A~D 중 무엇을 고르든 E의 사람 확인(10-4)은 9-5 결정에 따라 항상 한다.

### 10-4. 70대·80대 목표 출력의 사람 확인 (학습 전 고정 제안, 10-8에서 목표 65세로 변경되어 대체됨)

- 대상 체크포인트: 10-6에서 선택된 체크포인트 하나. 선택된 것이 없으면 하지 않는다.
- 생성 항목: val 주 평가 집합에서 원본 나이 20~49세 얼굴을 인종마다 10장씩, 50장 뽑는다(고정 시드, 층화). 각 얼굴로 목표 75세와 85세 출력을 만든다. 생성 항목 100개.
  - 원본 나이를 20~49세로 둔 이유: 목표(75, 85)와 25년 이상 떨어지게 하고(10-2와 같음), 젊은 사용자가 자기 미래 모습을 보는 서비스의 주 용도와 맞추기 위해서다.
  - val 주 평가 집합의 20~49세 인종별 표본은 모두 10장 이상이다(Others 98장이 가장 적다).
- 대조 항목: val 주 평가 집합의 실제 70대 얼굴 10장, 실제 80대 얼굴 10장. 인종은 있는 만큼 고루 뽑고 부족한 칸은 White로 채운다(val 70대·80대에 Others가 없다). 대조 항목은 판정자의 나이 판단 편향을 재는 데 쓴다.
- 판정 내용: 얼굴 한 장만 보고 "몇 살대로 보이는가"를 고른다. 목표 나이를 보여 주지 않는다(맞는지 묻는 방식은 판정을 목표 쪽으로 끌어당길 수 있다).
- 라벨: `60대 이하`, `70대`, `80대 이상`, `얼굴로 쓸 수 없음`(심한 깨짐 등), `판단 불가`. `판단 불가`는 다른 라벨로 합치지 않고 따로 센다.
- 판정자: 기획 담당자. Claude는 라벨을 채우거나 고치지 않는다.
- 가리는 정보: 목표 나이, 생성 항목인지 실제 얼굴인지, 원본 얼굴, 원본 나이와 인종, 모델과 단계, MiVOLO 예측, 회귀 모델 예측, 파일 이름(UTKFace 파일 이름에 나이와 인종이 있다). 120개 항목을 고정 시드로 섞는다.
- 라벨링 페이지 재사용: `eval/labeling/`에 새 세트(`--set aging-check`)를 더한다. 바꿀 점은 한 장 보기, 세트별 라벨 목록과 설명, 1~5 단축키다. 진행 상황 저장과 내보내기는 그대로 쓴다. 구현은 이 제안이 승인된 뒤에 한다.
- 보고 (라벨을 모두 단 뒤 MiVOLO 값을 공개한다):
  - 목표 연령대(75, 85)마다 라벨 분포(개수와 비율), "목표보다 어리게", "목표 연령대", "목표보다 늙게"의 비율과 95% 구간(7절의 이항 구간 계산 재사용).
  - 인종별(각 10장, 최소 표본 10 규칙 충족), Asian을 따로 적는다.
  - 대조 항목에서 판정자의 정답 비율과 치우침(실제 70대·80대를 몇 살대로 봤는지).
  - 같은 항목의 MiVOLO 예측과 나란히 놓고, "MiVOLO는 목표 연령대 이하로 읽었는데 사람은 목표보다 늙게 본" 항목 수를 센다(숨은 과노화).
  - 표시 규칙(제안): 숨은 과노화가 어느 목표 연령대에서 25% 이상이면, 모든 보고서에서 그 연령대의 나이 결과에 "과노화 의심"을 붙인다. 25%는 결과를 보기 전에 정하는 값이며 승인 전에 바꿀 수 있다.
  - 50장 기준 95% 구간의 폭은 비율 50% 근처에서 약 ±14%p다. 이 확인은 큰 차이를 잡는 용도이며 작은 차이는 가려내지 못한다.

### 10-5. Kaggle 학습

- 데이터: 8-1에서 만든 비공개 데이터셋(분할 이미지, 분할 CSV, 매니페스트)을 그대로 쓰고, 노트북에서 매니페스트 SHA-256을 확인한다. 하나라도 다르면 학습하지 않는다(8-5에서 확인한 동작).
- 회귀 모델: `ml/outputs/age_regressor/best.pt`(SHA-256 `41ae21e8…c388`, 9-6)를 별도 비공개 데이터셋으로 올리고, 노트북에서 SHA-256을 확인한 뒤 `weights_only`로 불러온다. 가중치는 고정하고 eval 모드로 둔다.
- 코드: 저장소를 고정 커밋으로 clone한다. 버전 기록 셀(8-2), 실행 기록 JSON, 2,000스텝마다 체크포인트, 정확한 이어 학습(8-5)을 일반 cGAN과 같게 둔다.
- 설정: T4 한 장, 배치 32(128px, 메모리 미측정), Adam 학습률 1e-4(논문), β (0.5, 0.999)(논문에 적혀 있지 않아 8-3과 같은 값), 좌우 반전 train에만, FP32, 시드 0, 판별기 1회 갱신마다 생성기 1회 갱신(논문).
- 시간 측정: 본 학습 전에 500스텝 축소판을 돌려 스텝당 시간과 체크포인트 저장, 이어 학습을 확인한다. 스텝 수는 `min(상한, 8시간 / 스텝당 시간)`을 2,000 단위로 내림해 정한다(8-5와 같음). 상한은 시간 측정 뒤 제안한다. 축소판의 출력은 해석하지 않는다.
- 로컬 사전 확인: Kaggle에 올리기 전에 MPS에서 몇 스텝 돌려 코드가 동작하는지, 체크포인트가 `weights_only`로 다시 불리는지, ONNX 내보내기와 연산자 검사를 통과하는지 확인한다.

### 10-6. 체크포인트 선택

- 8-4의 관문 1~4와 순위 규칙을 그대로 쓴다. val 주 평가 집합만 쓰고 test는 쓰지 않는다.
- 후보: 4,000스텝마다의 체크포인트와 마지막 체크포인트. 후보마다 ONNX 내보내기와 연산자 검사를 통과해야 평가한다.
- 일반 cGAN 전용 예외는 적용하지 않는다. 통과한 후보가 없으면 고르지 않고 보고한 뒤 멈춘다.
- 선택된 체크포인트는 전체 val 주 평가 집합과 엄격 부분집합으로 다시 평가하고, 10-4의 사람 확인을 한다.
- 8-7의 관찰 항목(Asian ρ가 평가 모델의 읽기 안정성에 좌우되는지)을 이 모델의 결과로 다시 확인해 보고한다.
- `eval/select_checkpoint.py`는 일반 cGAN용 후보 목록과 예외 처리를 담고 있다. 이 모델용으로 쓰려면 고쳐야 하며, 고친 스크립트는 학습 결과를 보기 전에 커밋한다.

### 10-7. 결정 필요 목록 (모두 결정됨, 10-8)

1. 판별기: 나이 조건(요청안) 또는 조건 없음(논문안) (10-2)
2. 같은 방향 편향 대응: A~E 중 선택(조합 가능) (10-3)
3. 사람 확인의 표본(50장 × 2 + 대조 20장), 라벨, 과노화 의심 기준 25% (10-4)
4. 신원 손실을 첫 학습에서 뺄지 (10-2)
5. 학습 전 Mac 브라우저 속도 측정을 할지 (10-1)

### 10-8. 결정 (2026-12-04, 기획 담당자)

1. **판별기: 조건 없음.** 논문 4.5절의 결과를 따른다. 나이는 고정된 회귀 모델의 손실로 강제한다. 나이 조건 판별기를 쓴 일반 cGAN은 나이를 거의 바꾸지 못했다(8-7, 기울기 비율 0.025~0.081). 앞서 기획 담당자가 요청한 나이 조건 판별기는 **철회**한다. 구현(`ml/hrfae.py`)은 조건 없는 PatchGAN이다.
2. **같은 방향 편향: 첫 학습은 C(학습 목표 20~69세) + E(탐지).**
   - 이유: 논문의 나이 범위가 20~69세다. MiVOLO는 60대까지만 편향 기준을 통과했다(4-6-1). 현재 서비스 나이 범위의 임시값이 20~69세다. 회귀 모델과 MiVOLO의 편향은 70대와 80대에서 가장 크게 겹친다.
   - 입출력 계약은 20~89 그대로 둔다. 좁히는 것은 학습 때 뽑는 목표 나이뿐이다. 목표 나이 뽑기는 10-11의 섞어 뽑기(비율 0.5)로 대체되었다(10-12 결정 2).
   - 70세 이상으로 넓힐 때는 A(목표 나이 재매핑)를 쓸 계획이다(별도 제안).
   - 70~89세 출력은 학습되지 않은 외삽이다. 하네스는 계약 범위 20~89의 15프레임을 그대로 평가하므로, 70대·80대 목표 결과는 기존 "연령대 낮은 신뢰도" 표시와 함께 외삽 구간으로 보고한다.
3. **사람 확인: 목표 65세로 옮긴다.** 학습 범위 안에서 두 모델의 공통 편향이 가장 큰 연령대다(60대 편향: MiVOLO -4.15년, 회귀 모델 -4.10년). 10-4는 아래로 대체한다. 나머지 설계(목표 가리기, 대조 항목 섞기, 라벨을 다 단 뒤 MiVOLO 공개, 25% 표시 규칙)는 유지한다.
   - 대상: 10-6에서 선택된 체크포인트 하나. 선택된 것이 없으면 하지 않는다.
   - 생성 항목: val 주 평가 집합에서 원본 나이 20~39세 얼굴을 인종마다 10장씩, 50장(고정 시드, 층화). 목표 65세 출력 50개. 원본을 20~39세로 둔 이유는 목표와 25년 이상 떨어지게 하기 위해서다(학습 조건과 같음). 20~39세 인종별 표본은 모두 10장 이상이다(Others 86장이 가장 적다).
   - 대조 항목: val 주 평가 집합의 실제 60대 얼굴 20장. 인종은 있는 만큼 고루 뽑고 부족한 칸은 White로 채운다(val 주 평가 집합 60대 Others는 1장).
   - 판정: 얼굴 한 장만 보고 연령대를 고른다. 라벨은 `50대 이하`, `60대`, `70대 이상`, `얼굴로 쓸 수 없음`, `판단 불가`.
   - 가리는 정보: 10-4와 같다(목표 나이, 생성/실제 여부, 원본 얼굴, 원본 나이와 인종, 모델과 단계, MiVOLO와 회귀 모델 예측, 파일 이름). 70개 항목을 고정 시드로 섞는다.
   - 판정자: 기획 담당자. Claude는 라벨을 채우거나 고치지 않는다.
   - 보고: 라벨 분포와 "목표보다 어리게 / 60대 / 늙게" 비율의 95% 구간, 인종별(각 10장), Asian 따로, 대조 항목에서 판정자의 정답 비율과 치우침. 라벨을 다 단 뒤 MiVOLO 값을 공개하고, "MiVOLO는 69세 이하로 읽었는데 사람은 70대 이상으로 본" 숨은 과노화 비율을 센다. 이 비율이 25% 이상이면 모든 보고서에서 60대 목표의 나이 결과에 "과노화 의심"을 붙인다.
   - 한계(기록): 판정자가 한 명이다. 판정자 사이의 일치도를 잴 수 없고, 대조 항목은 그 한 사람의 치우침만 보여 준다. 50장에서 95% 구간의 폭은 비율 50% 근처에서 약 ±14%p다.
4. **신원 손실: 첫 학습에서 넣지 않는다.**
5. **학습 전 브라우저 속도 확인: 한다.** 10-9.

추가로, 파라미터 수와 연산량 측정 스크립트를 저장소로 옮겼다: `ml/hrfae_count.py` (`.venv/bin/python ml/hrfae_count.py`). 이제 임시 스케치가 아니라 실제 구현(`ml/hrfae.py`, 내보내기 형태)을 잰다. 결과는 10-1과 같다: 생성기 1,484,163 파라미터, FP16 2.97MB, 2.822 GMACs. 판별기 2,797,921 파라미터(학습 전용, 내보내지 않음).

### 10-9. 학습 전 브라우저 속도와 출력 확인 (준비 완료, 측정 전)

- 모델: `ml/hrfae.py`의 생성기, 무작위 가중치(시드 0), spectral norm을 접은 내보내기 형태. `ml/export_onnx.py --arch hrfae --random`으로 FP32와 FP16을 내보내고 연산자 검사를 통과했다.
  - 처음 내보냈을 때 연산자 검사가 실패했다. reflection padding의 pads 값이 상수 부분 그래프(`ConstantOfShape`, `Slice`, `Transpose`, `Cast`)로 나왔고, 무작위 초기화에서 똑같은 InstanceNorm 값이 `Identity`로 묶였다. `ml/export_onnx.py`에 입력이 모두 상수인 노드를 미리 계산해 initializer로 바꾸는 단계(`fold_constant_nodes`)를 넣었다. 118개 노드가 접혔고, 남은 연산자는 `Add, Concat, Conv, Gemm, InstanceNormalization, LeakyRelu, Mul, Pad, Reshape, Resize, Sigmoid, Tanh`(FP16은 `Cast` 추가)로 모두 WebGPU 목록에 있다. PyTorch 대비 최대 차이는 FP32 3.43e-06, FP16 1.22e-03이다.
  - 같은 변경으로 일반 cGAN 24k 체크포인트를 다시 내보내 기존 ONNX와 비교했다. 접힌 노드 0개, 출력 최대 차이 0.0이다.
- 준비: `.venv/bin/python benchmark/hrfae_speed/prepare.py`. 모델 두 개, 합성 입력(얼굴이나 데이터셋 이미지가 아닌 그라디언트와 고정 시드 잡음), 확인용 나이 세 개(정규화 -1, 0.37, 1)에 대한 ONNX Runtime CPU(1.22.0) 기준 출력, 해시와 기준값을 담은 `meta.json`을 `ml/outputs/hrfae_speed/`(커밋 제외)에 쓴다.
- 페이지: `benchmark/hrfae_speed/` (`index.html`, `speed.js`), onnxruntime-web 1.22.0(jsDelivr). 모델과 입력의 SHA-256을 `meta.json`과 대조한 뒤, WebGPU와 WebAssembly 각각 FP32와 FP16에 대해 다음을 잰다.
  - 세션 생성 시간, 첫 실행 시간(WebGPU 셰이더 컴파일 포함).
  - 이미지 1장: 20회의 중앙값과 p90.
  - 15프레임 타임랩스(정규화 나이 -1~1 균등 15개를 차례로 실행): 5회 반복의 중앙값.
  - 출력 비교: 같은 정밀도 모델의 CPU 출력과의 최대 절대 차이를 전체, 바깥 8픽셀 띠, 안쪽으로 나눠 보고한다. reflect 모드 `Pad`가 다르게 동작하면 바깥 띠의 차이가 커진다.
  - 환경: User-Agent, `crossOriginIsolated`, WebAssembly 스레드 수, WebGPU 어댑터 정보와 `shader-f16` 지원 여부.
- 통과 기준 (측정 전 고정 제안): 같은 정밀도 CPU 출력과의 최대 절대 차이가 FP32 1e-3 이하, FP16 2e-2 이하. 바깥 띠에도 같은 기준이 적용된다(전체 최대에 포함). FP16 기준은 8-6의 PyTorch 대 FP16 ONNX 기준과 같은 값이고, FP32는 GPU와 CPU의 누적 순서 차이를 고려해 8-6(1e-4)보다 넓게 잡았다. 속도는 기준 없이 보고만 한다.
  - 불합격 처리(제안): 출력 기준을 넘으면 그 실행 경로(EP × 정밀도)를 배포 후보에서 빼고 보고한다. 바깥 띠에서만 크게 넘으면 reflect 패딩을 zero 패딩으로 바꾸는 안을 따로 제안한다.
- 32ms(iPhone, Medium FP16)와의 비교: 기기가 다르고 Medium 모델의 크기 기록이 없어(10-1) 직접 비교하지 않는다. Mac 수치는 같은 Mac에서 다른 모델(예: 일반 cGAN)과 비교하는 기준으로만 쓴다.
- 한계: `python3 -m http.server`는 COOP/COEP 헤더를 보내지 않아 페이지가 cross-origin isolated가 아니다. 그래서 WebAssembly는 단일 스레드로 돈다(CLAUDE.md). 결과 JSON에 그 상태를 기록한다. iPhone은 HTTPS 배포 뒤에 잰다.
- 실행 방법:
  1. `.venv/bin/python benchmark/hrfae_speed/prepare.py`
  2. 저장소 루트에서 `python3 -m http.server 8000 --bind 127.0.0.1`
  3. Chrome과 Safari에서 각각 `http://localhost:8000/benchmark/hrfae_speed/`를 열고 Run을 누른 뒤, 끝나면 "Download results JSON"으로 받은 파일을 `ml/outputs/hrfae_speed/`에 둔다. 측정하는 동안 탭을 앞에 두고 다른 무거운 작업을 멈춘다.

### 10-10. 브라우저 속도와 출력 확인 결과 (2026-12-04, macOS, 무작위 가중치)

- 실행: 기획 담당자가 커밋 `c2a4c54`(페이지)와 `62a3d61`(내보내기)에서 측정했다. 두 결과 파일의 `meta.sha256`이 현재 `meta.json`과 같다(같은 모델과 입력으로 측정).
- 파일과 브라우저(파일 내용의 User-Agent로 확인):
  - `ml/outputs/hrfae_speed/hrfae_speed_chrome.json`: Chrome 158.0.0.0, WebGPU 어댑터 apple / metal-3, `shader-f16` 지원, `hardwareConcurrency` 10.
  - `ml/outputs/hrfae_speed/hrfae_speed_safari.json`: Safari (Version/27.2, AppleWebKit/605.1.15), WebGPU 어댑터 apple / apple, `shader-f16` 지원, `hardwareConcurrency` 8.
  - 둘 다 `crossOriginIsolated` false, WebAssembly 스레드 설정 없음(단일 스레드).

출력 비교 (같은 정밀도 CPU 출력과의 최대 절대 차이, 기준 FP32 1e-3, FP16 2e-2):

| 브라우저 | 경로 | 전체 | 바깥 8px 띠 | 안쪽 | 판정 |
|---|---|---|---|---|---|
| Chrome | WebGPU FP32 | 4.11e-06 | 4.11e-06 | 3.53e-06 | PASS |
| Chrome | WebGPU FP16 | 3.30e-02 | 2.99e-02 | 3.30e-02 | **FAIL** |
| Chrome | WASM FP32 | 4.67e-06 | 4.46e-06 | 4.67e-06 | PASS |
| Chrome | WASM FP16 | 4.43e-06 | 4.43e-06 | 3.58e-06 | PASS |
| Safari | WebGPU FP32 | 4.11e-06 | 4.11e-06 | 3.53e-06 | PASS |
| Safari | WebGPU FP16 | 3.30e-02 | 2.99e-02 | 3.30e-02 | **FAIL** |
| Safari | WASM FP32 | 4.67e-06 | 4.46e-06 | 4.67e-06 | PASS |
| Safari | WASM FP16 | 4.43e-06 | 4.43e-06 | 3.58e-06 | PASS |

- reflect 모드 `Pad`: FP32의 바깥 띠 차이가 안쪽과 같은 크기(1e-6)라, 브라우저에서도 CPU와 같게 동작한다.
- WebGPU FP16 불합격은 바깥 띠가 아니라 안쪽에서 가장 크다(3.30e-02). 패딩 문제가 아니라 GPU의 FP16 연산 오차로 보인다(추정). 참고로 CPU FP16 출력과 CPU FP32 출력의 차이는 1.51e-03이고, WebGPU FP16과 CPU FP32의 차이는 3.32e-02다. 두 브라우저의 수치가 같다.
- 무작위 가중치에서의 결과다. 학습된 가중치에서 FP16 오차가 커질지 작아질지는 측정하지 않았다.
- 10-9의 불합격 처리(제안)대로라면 WebGPU FP16은 배포 후보에서 빠진다. 이것은 CLAUDE.md의 "WebGPU 기기에는 FP16을 배포한다"와 충돌한다. **결정 필요.**

속도 (ms, 이미지 1장은 20회, 타임랩스는 15프레임 5회 반복):

| 브라우저 | 경로 | 세션 생성 | 첫 실행 | 1장 중앙값 | 1장 p90 | 15프레임 중앙값 |
|---|---|---|---|---|---|---|
| Chrome | WebGPU FP32 | 210 | 41 | 20.1 | 22.5 | 315 |
| Chrome | WebGPU FP16 | 23 | 20 | 19.2 | 28.1 | 273 |
| Chrome | WASM FP32 | 18 | 248 | 230.3 | 230.5 | 3,452 |
| Chrome | WASM FP16 | 27 | 253 | 231.9 | 232.8 | 3,485 |
| Safari | WebGPU FP32 | 2,580 | 1,003 | 39.0 | 46.0 | 726 |
| Safari | WebGPU FP16 | 24 | 919 | 34.0 | 35.0 | 616 |
| Safari | WASM FP32 | 13 | 270 | 236.0 | 237.0 | 3,556 |
| Safari | WASM FP16 | 38 | 344 | 240.0 | 245.0 | 3,586 |

- 같은 페이지에서 WebGPU FP32 다음에 FP16을 재므로, FP16의 세션 생성과 첫 실행은 앞 실행의 GPU 초기화 덕을 봤을 수 있다. 첫 실행 시간은 순서에 따라 달라진다.
- WASM은 단일 스레드 측정이다. 15프레임에 약 3.5초다.
- 32ms(iPhone, Medium FP16)와는 기기와 모델이 달라 비교하지 않는다(10-9).

### 10-11. 목표 나이 섞어 뽑기 (승인 2026-12-04, 10-12, 학습 전)

10-8의 C안(목표 20~69세, 원본과 25년 이상)만 쓰면 두 가지 빈틈이 생긴다. 원본 45세 이상은 젊게 만들기만 배우고, 1~24년의 작은 간격은 한 번도 학습하지 않는다. 타임랩스는 바로 그 작은 간격의 연속이다(15프레임이면 약 5년 간격).

- 제안: 학습 샘플마다 확률 0.5로 논문 방식(20~69에서 `|t − a_src| ≥ 25`), 확률 0.5로 20~69 균등에서 목표를 뽑는다. 뽑기는 기존과 같이 단계별 시드 생성기를 써서 이어 학습해도 같게 한다.
- 섞기 비율별 목표 간격 분포 (중복 제거 train 14,642장의 실제 나이로 모의 계산, 모델 결과 아님):

| 25년 이상 비율 p | 간격 0 | 1~9년 | 10~24년 | 25년 이상 | 늙게 만들기 비율(전체) | 원본 45~69세 중 늙게 만들기 |
|---|---|---|---|---|---|---|
| 1.0 (C안 그대로) | 0.000 | 0.000 | 0.000 | 1.000 | 0.691 | 0.000 |
| 0.75 | 0.004 | 0.077 | 0.092 | 0.826 | 0.671 | 0.071 |
| **0.5 (제안)** | 0.009 | 0.153 | 0.183 | 0.654 | 0.652 | 0.142 |
| 0.25 | 0.014 | 0.231 | 0.275 | 0.480 | 0.631 | 0.212 |
| 0.0 (균등만) | 0.019 | 0.310 | 0.366 | 0.306 | 0.612 | 0.283 |

- 근거:
  - 큰 간격을 다수로 남기는 이유: 나이 신호는 고정된 회귀 모델에서 온다. 회귀 모델의 오차는 val 주 평가 집합에서 MAE 5.24년, 표준편차 7.13년이다(9-6). 간격이 이보다 작으면 나이 손실이 목표 차이보다 회귀 모델의 잡음에 더 좌우된다. 큰 간격이 노화 방향을 분명하게 가르친다. 또한 간격이 작으면 입력을 거의 그대로 내보내도 손실이 작아, 나이 입력을 무시하는 쪽으로 기울 수 있다(추정).
  - 균등 부분을 넣는 이유: p 0.5에서 1~24년 간격이 전체의 약 34%가 되어 타임랩스의 작은 단계가 학습된다. 원본 45~69세도 약 14%는 늙게 만들기를 배운다. 균등만 써도 이 비율은 28%가 상한이다(목표가 69세에서 멈추므로).
  - 0.5는 두 요구를 같은 무게로 둔 값이다. 0.75는 작은 간격이 17%로 적고, 0.25는 큰 간격이 절반 아래로 내려간다.
- 연속성은 하네스의 프레임 간 지표(step, jump, total)와 ρ로 확인한다. 비율은 학습 전에 고정하고, 결과를 본 뒤 바꾸지 않는다. 바꾸려면 새 제안으로 기록한다.
- 승인되면 10-8 결정 2의 목표 뽑기 문장은 이 절로 대체된다.

### 10-12. 결정과 Kaggle 학습 준비 (2026-12-04, 학습 전)

결정 (기획 담당자):
1. **이 모델은 WebGPU FP16을 배포하지 않는다.** 10-9 불합격 처리 규칙대로다. WebGPU와 WebAssembly 모두 FP32로 배포한다. FP16은 15프레임 타임랩스에서 약 13~15% 빨랐고(Chrome 315 → 273ms, Safari 726 → 616ms) 약 3MB를 줄였지만, 고정된 정확도 기준을 넘었다(10-10). 바뀐 것은 배포 형식이고, 기준은 바뀌지 않았다.
   - CLAUDE.md를 고쳤다. "WebGPU 기기에는 FP16을 배포한다"를 "모델마다 배포 정밀도는 그 모델의 브라우저 출력 확인으로 정하며, 현재 HRFAE 방식 모델은 FP32로 배포한다"로 바꿨다. 같은 내용을 담은 아키텍처 절의 "WebGPU용 FP16"도 함께 고쳤다.
2. **목표 나이 섞어 뽑기(비율 0.5)를 승인한다.** 10-8 결정 2의 목표 뽑기 문장을 대체한다(10-11).

학습 스크립트: `ml/hrfae_train.py`
- 손실: 판별기는 LSGAN과 진짜 이미지의 R1(γ/2 · E‖∇ₓD(x)‖², γ 10). 생성기는 LSGAN + 10 × 원본 나이 복원 L1 + 1 × `|R(G(x, t)) − t| / 34.5`. 신원 손실 없음. 판별기는 조건 없음.
  - R1의 1/2 계수는 Mescheder 외의 일반적인 정의를 따랐다. 논문은 γ = 10만 적었고 계수를 다시 적지 않았다(미확인).
- 목표 나이: 정수 20~69. 확률 0.5로 원본과 25년 이상 떨어진 값, 아니면 20~69 균등(10-11). 4만 개를 뽑아 확인한 간격 분포(1~24년 0.337, 25년 이상 0.654, 원본 45~69세 중 늙게 만들기 0.141)가 10-11의 모의 계산과 같다.
- 회귀 모델: SHA-256이 `41ae21e8…c388`(9-6)과 다르면 학습하지 않고 종료한다(다른 파일로 확인함). 가중치 고정, eval 모드.
- 설정: 배치 32, Adam 1e-4, β (0.5, 0.999), 좌우 반전(train만), FP32, 시드 0. 정확한 이어 학습 방식은 일반 cGAN과 같다(에폭별 고정 순서, 단계별 시드 생성기).
- 체크포인트에는 G, D, 두 옵티마이저, 단계, 인자, 버전, 회귀 모델 해시가 들어간다. spectral norm의 u, v 벡터는 상태에 포함된다.

내보내기: `ml/export_onnx.py`에 `--fp32-only`를 추가했다. FP16 모델을 만들지 않고 FP32의 연산자 검사와 PyTorch 대비 차이(1e-4)만 확인한다.

Kaggle 노트북: `ml/kaggle/hrfae_train.ipynb`
- 일반 cGAN 노트북(8-5)과 같은 순서다: 설정, 버전 기록, 고정 torch 시도, 고정 커밋 clone, 데이터 검증(분할 CSV, 매니페스트, 이미지 전부, train 14,642장), 500스텝 시간 측정, 본 학습(`--resume`), 실행 기록 JSON.
- 추가: 회귀 모델 확인 셀. `/kaggle/input` 아래의 `.pt` 파일 중 고정 SHA-256과 같은 것을 찾고, 없으면 멈춘다. 학습 스크립트도 같은 해시를 다시 확인한다. 실행 기록에 회귀 모델 해시와 목표 뽑기 설정을 남긴다.
- 스텝 수: `min(30,000, 8시간 / 스텝당 시간)`을 2,000 단위로 내림. 30,000 상한의 근거: 에폭당 457스텝(14,642 / 32)이라 약 66에폭이고, 본 샘플 수는 약 96만이다. 논문의 512px 단계와 1024px 단계를 합친 20에폭 × 학습 이미지 약 45,600장(47,990장의 95%) ≈ 91만 샘플과 비슷한 규모다. 논문은 반복 수를 적지 않았다.

회귀 모델을 Kaggle로 옮기는 방법 (제안):
- 8-1처럼 Kaggle 웹에서 비공개 데이터셋을 하나 새로 만들고(예: `age-regressor-9-6`), `ml/outputs/age_regressor/best.pt`(44,780,801 B) 하나만 올린다. 노트북의 Add Input에 UTKFace 분할 데이터셋과 함께 추가한다.
- 기존 UTKFace 분할 데이터셋에 넣지 않는 이유: 분할 데이터셋은 매니페스트와 해시가 고정되어 있고(8-1), 데이터와 모델 가중치를 섞지 않기 위해서다.
- 비공개로 두며 공개하지 않는다. 이 가중치는 UTKFace(비상업 연구용)와 ImageNet 가중치(조건 미확인, 9-2)에서 나왔고, 학습에만 쓴다.
- 확인은 해시로 한다. 노트북과 학습 스크립트가 둘 다 확인하므로, 잘못된 파일이 올라가면 학습이 시작되지 않는다.

체크포인트 선택 스크립트: `eval/select_checkpoint.py --model hrfae`
- 후보는 체크포인트 폴더(`ml/outputs/hrfae_kaggle/hrfae`)에서 4,000스텝마다와 마지막을 찾는다. 후보마다 `--arch hrfae --fp32-only`로 내보내고 연산자 검사를 통과해야 평가한다.
- 관문과 순위 규칙은 8-4 그대로다. 이 모델에는 예외가 없어, 통과한 후보가 없으면 고르지 않고 "report and stop"을 출력한다.
- 결과는 `eval/results/hrfae_selection/`에 쓴다. `--model cgan`(기본값)은 이전과 같은 후보 목록(4k~28k, 30k)과 예외 처리로 동작한다.
- 이 스크립트는 학습 결과를 보기 전에 커밋한다(기획 담당자).

로컬 확인 (MPS, 배치 8, 손실 값은 해석하지 않음):
- 4스텝을 한 번에 돌린 결과와 2스텝 후 이어서 2스텝 돌린 결과의 G, D 가중치 최대 차이: 0.0.
- 다른 파일을 회귀 모델로 주면 해시 불일치로 종료한다(종료 코드 1).
- 스모크 체크포인트를 `--arch hrfae --fp32-only`로 내보내 연산자 검사를 통과했다(PyTorch 대비 3.74e-06).
- 선택 스크립트의 후보 찾기를 일반 cGAN 폴더에 돌려 이전 목록과 같음을 확인했다. 하네스까지 도는 전체 실행은 하지 않았다.
- 배치 32의 T4 메모리와 스텝당 시간은 측정하지 않았다. Kaggle의 500스텝 시간 측정에서 정한다.

### 10-13. Kaggle 학습과 체크포인트 선택 결과 (2026-12-05, val 주 평가 집합만, test 미사용)

실행 기록 (`ml/outputs/hrfae_kaggle/hrfae/run_record.json`, 커밋하지 않음):
- 커밋 `42f3da310b0313fff285a042f83ea231ec7983b2`. Python 3.13.16, torch 2.15.0+cu132, torchvision 0.29.2+cu132, CUDA 13.2, cuDNN 92600, Tesla T4, numpy 2.5.5, Pillow 13.0.0. 고정 torch 사용: 예.
- 분할 CSV와 매니페스트 해시 일치, train 14,642장. 회귀 모델 해시 `41ae21e8…c388` 일치(로그 첫 줄 "regressor sha256 ok", 체크포인트에도 같은 해시).
- 시간 측정 0.8174초/스텝(500스텝) → 8시간 예산 34,000스텝, 상한 30,000스텝으로 결정. 본 학습 30,000스텝 완료, 평균 0.8323초/스텝(약 6.9시간). 이어 학습 없음.
- 체크포인트 15개 모두 저장, 파일 해시가 실행 기록과 일치. 로그에 error, traceback, warning, nan, exception, killed 없음. 손실 값은 해석하지 않았다.

로컬 확인 (마지막 체크포인트, 8-6 결정 B):
- 고정 버전(torch 2.15.0, torchvision 0.29.2)에서 `weights_only`로 불러짐, G와 D 키 모두 일치.
- FP32 ONNX 내보내기와 연산자 검사 통과. PyTorch 대비 최대 차이 2.35e-05(기준 1e-4).

체크포인트 선택 (`eval/select_checkpoint.py --model hrfae`):
- 실행 전에 `eval/select_checkpoint.py`(SHA-256 `9aef6e75…4651`), `eval/harness.py`, `ml/export_onnx.py`, `ml/hrfae.py`가 커밋 `42f3da3`의 파일과 같음을 확인했다. 결과를 본 뒤 규칙을 바꾸지 않았다.
- 8개 후보 모두 FP32 ONNX 내보내기와 연산자 검사를 통과했다. 셀당 최대 10장, n 287.

| 단계 | ρ 중앙값 | 신원 중앙값 | G1 | G2 (전체/Asian) | G3 | G4 전체 | G4 White | G4 Black | G4 Asian | G4 Indian | G4 Others | 판정 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4k | 1.000 | 0.834 | PASS | 0.000/0.000 | PASS | 0.448 F | 0.420 F | 0.427 F | 0.464 F | 0.464 F | 0.486 F | FAIL |
| 8k | 1.000 | 0.877 | PASS | 0.000/0.000 | PASS | 0.506 | 0.480 F | 0.445 F | 0.571 | 0.539 | 0.498 F | FAIL |
| 12k | 0.986 | 0.901 | PASS | 0.000/0.000 | PASS | 0.487 F | 0.456 F | 0.422 F | 0.522 | 0.528 | 0.485 F | FAIL |
| 16k | 0.996 | 0.904 | PASS | 0.000/0.000 | PASS | 0.498 F | 0.472 F | 0.426 F | 0.535 | 0.523 | 0.545 | FAIL |
| 20k | 0.986 | 0.908 | PASS | 0.000/0.000 | PASS | 0.514 | 0.495 F | 0.434 F | 0.565 | 0.546 | 0.521 | FAIL |
| 24k | 0.964 | 0.914 | PASS | 0.000/0.000 | PASS | 0.514 | 0.503 | 0.422 F | 0.566 | 0.520 | 0.582 | FAIL |
| 28k | 0.986 | 0.916 | PASS | 0.000/0.000 | PASS | 0.528 | 0.515 | 0.436 F | 0.584 | 0.539 | 0.583 | FAIL |
| 30k | 0.975 | 0.923 | PASS | 0.000/0.000 | PASS | 0.498 F | 0.458 F | 0.407 F | 0.570 | 0.507 | 0.531 | FAIL |

(F: 기울기 비율 0.5 미만으로 관문 4 실패)

- G1(순위 실패 0.000), G2(미검출 0.000), G3(다섯 인종 모두 신원 중앙값 0.798~0.927 > impostor p99)는 모든 후보가 통과했다.
- G4는 모든 후보에서 Black이 실패했다(0.407~0.445). 28k는 Black만 실패했다.
- **선택 없음.** 이 모델에는 예외가 없으므로(10-6) 고르지 않고 보고한 뒤 멈춘다. 전체 val 주 평가 집합 재평가와 10-8의 사람 확인은 선택된 체크포인트에만 하므로 하지 않았다.
- 관찰 (해석은 보류): 기울기 비율은 계약 범위 20~89세의 15프레임으로 계산한다. 학습 목표는 20~69세이므로 70~89세 프레임은 학습되지 않은 외삽 구간이다(10-8 결정 2). 관문 기준은 바꾸지 않는다.

8-7 관찰 항목 (Asian ρ) 재확인:
- 지시는 "선택된 체크포인트에서 재확인"이었으나 선택된 체크포인트가 없다. 대신 후보 평가(셀당 10장)의 수치를 참고로 적는다. 선택이나 결론에 쓰지 않는다.
- 인종별 ρ 중앙값: Asian 0.964~1.000, 전체 0.964~1.000으로 모든 후보에서 Asian이 전체와 같거나 0.01 이내다. Asian 20대 칸(n 10)의 ρ는 0.966~1.000이다.
- 같은 셀당 10장 조건의 일반 cGAN 24k는 Asian 0.650, 전체 0.818이었다(전체 재평가에서는 0.371과 0.757, 8-7).
- 생성기가 나이를 바꾸는 이 모델(기울기 비율 약 0.45~0.58)에서는 Asian ρ의 차이가 보이지 않는다. 이 관찰은 8-7의 가설(평가 모델이 거의 같은 프레임을 읽는 안정성의 차이)과 어긋나지 않지만, 가설을 검증한 것은 아니다.
- 결과 파일: `eval/results/hrfae_selection/` (커밋하지 않음).

### 10-14. 진단: 학습 범위와 평가 범위, 인종별 기준 기울기, 69세 이후 평탄화 (2026-12-05, 판정 불변)

- 이 진단은 10-13 판정(선택 없음)을 바꾸지 않는다. 관문은 바꾸지 않는다. 기존 후보 평가 파일(val 주 평가 집합, 셀당 10장, 287장, 15프레임)과 MiVOLO 수용 측정 CSV(val 원본 1,897장)만 읽었다. test는 쓰지 않았다.
- 스크립트: `eval/hrfae_diagnostics.py`, 출력 `eval/results/hrfae_diagnostics.txt`(커밋하지 않음). 이 스크립트로 다시 계산한 관문 값(15프레임, 전체 기준 기울기)은 10-13의 수치와 모두 같다.
- 정의(결과를 보기 전에 고정): "학습 범위 프레임"은 목표가 [20, 69] 안에 드는 앞의 10프레임(20.0~64.4세)이다. 69.3세 프레임부터는 외삽 구간으로 본다.
- **기록: 학습 목표를 20~69세로 좁힌 결정(10-8 결정 2)과, 관문 4가 20~89세 15프레임으로 기울기를 재는 방식이 어긋난다는 점을 측정 전에 잡지 못했다.** 10-8에 "70대·80대 목표 결과는 외삽 구간으로 보고한다"고만 적었고, 관문 4의 계산 범위는 검토하지 않았다.

기준 기울기 (MiVOLO 예측 나이를 레이블 나이에 회귀, 실제 val 얼굴):

| 집단 | 20~89 기울기 | n | 20~69 기울기 | n |
|---|---|---|---|---|
| 전체 | 0.7945 | 1,897 | 0.7968 | 1,777 |
| White | 0.8012 | 793 | 0.8082 | 708 |
| Black | 0.6511 | 418 | 0.6855 | 405 |
| Asian | 0.8721 | 239 | 0.8974 | 224 |
| Indian | 0.7583 | 333 | 0.7503 | 326 |
| Others | 0.7011 | 114 | 0.7011 | 114 |

- 수용 측정 CSV는 val 원본 전체(주 평가 집합 제외분 131장 포함)다. 관문의 기준 기울기 0.7945도 같은 파일로 계산한다(4-6-3).
- MiVOLO는 실제 Black 얼굴의 나이 차이를 다른 집단보다 평평하게 읽는다(기울기 0.6511, 전체 0.7945).

진단 1: 학습 범위 프레임의 기울기 비율 (이미지별 중앙값, 분모는 관문과 같은 전체 기준 0.7945)

| 단계 | 전체 | White | Black | Asian | Indian | Others |
|---|---|---|---|---|---|---|
| 4k | 0.547 | 0.517 | 0.466 | 0.616 | 0.620 | 0.557 |
| 8k | 0.592 | 0.592 | 0.440 | 0.724 | 0.634 | 0.547 |
| 12k | 0.609 | 0.562 | 0.524 | 0.715 | 0.644 | 0.619 |
| 16k | 0.635 | 0.635 | 0.489 | 0.701 | 0.661 | 0.640 |
| 20k | 0.632 | 0.618 | 0.534 | 0.761 | 0.672 | 0.625 |
| 24k | 0.649 | 0.626 | 0.538 | 0.743 | 0.669 | 0.691 |
| 28k | 0.682 | 0.676 | 0.521 | 0.789 | 0.684 | 0.736 |
| 30k | 0.631 | 0.616 | 0.513 | 0.749 | 0.666 | 0.679 |

- 분모를 전체 20~69 기준(0.7968)으로 바꿔도 값은 0.003 이내로 같다(출력 파일 D1b).

진단 2: 자기 인종 기준 기울기로 나눈 비율

| 단계 | 15프레임 / 자기 인종 20~89 기준: White | Black | Asian | Indian | Others | 학습 범위 프레임 / 자기 인종 20~69 기준: White | Black | Asian | Indian | Others |
|---|---|---|---|---|---|---|---|---|---|---|
| 4k | 0.417 | 0.521 | 0.422 | 0.486 | 0.551 | 0.508 | 0.540 | 0.545 | 0.657 | 0.632 |
| 8k | 0.476 | 0.543 | 0.520 | 0.565 | 0.564 | 0.582 | 0.510 | 0.641 | 0.672 | 0.620 |
| 12k | 0.452 | 0.515 | 0.475 | 0.553 | 0.550 | 0.552 | 0.608 | 0.633 | 0.682 | 0.701 |
| 16k | 0.468 | 0.519 | 0.488 | 0.547 | 0.618 | 0.624 | 0.567 | 0.621 | 0.700 | 0.725 |
| 20k | 0.491 | 0.529 | 0.515 | 0.572 | 0.590 | 0.608 | 0.618 | 0.674 | 0.711 | 0.708 |
| 24k | 0.498 | 0.514 | 0.516 | 0.545 | 0.660 | 0.615 | 0.624 | 0.658 | 0.709 | 0.783 |
| 28k | 0.510 | 0.532 | 0.532 | 0.564 | 0.661 | 0.664 | 0.604 | 0.698 | 0.724 | 0.834 |
| 30k | 0.454 | 0.496 | 0.520 | 0.531 | 0.601 | 0.605 | 0.595 | 0.663 | 0.705 | 0.770 |

- 자기 인종 기준으로 나누면 Black의 15프레임 값은 0.496~0.543으로 올라가고, 대신 White(0.417~0.510)와 Asian(0.422~0.532)이 낮아진다.
- 학습 범위 프레임을 자기 인종 20~69 기준으로 나누면 모든 후보, 모든 인종이 0.508 이상이다.

진단 3: 69세 이후 평탄화
- 외삽 구간(69.3~89세)의 이미지별 기울기를 학습 범위 프레임의 기울기로 나눈 값의 중앙값(1이면 평탄화 없음): 전체 0.027~0.202, 12k 이후는 모든 집단이 0.126 이하다.
- 목표 나이별 예측 나이 중앙값(전체, MiVOLO): 69.3세 목표에서 58.7~60.9세, 89세 목표에서 59.4~62.2세로, 69세 이후 거의 변하지 않는다. 인종별, 후보별 전체 표는 출력 파일 D3a에 있다.
- 같은 표에서 20세 목표의 예측 나이 중앙값은 33.2~37.3세다(전체).

### 10-15. 서비스 나이 범위 확정과 관문 4 프로토콜 변경 (2026-12-05, 기획 담당자, 새 표본 측정 전)

결정 1: **서비스 나이 범위 20~69세 확정.**
- 근거: MiVOLO는 60대까지 편향 기준을 통과했다(4-6-1). 모델은 20~69세 목표로 학습했다(10-8). 예측 나이는 69세 이후 평탄해진다(10-14 진단 3).
- `web/config.js`의 `AGE_MAX`는 이미 69(임시값)였다. 값은 그대로 두고 주석을 확정으로 바꿨다. `normalizeAge`의 계약 정규화(20~89)는 바꾸지 않는다. CLAUDE.md의 서비스 나이 범위 문장도 고쳤다.
- 관찰 항목 (프론트엔드 참고): 젊게 만들기가 약하다. 목표 20세 프레임의 예측 나이 중앙값이 33.2~37.3세였다(10-14). 그래서 슬라이더는 현재 나이 이상의 목표만 고를 수 있게 한다. 구현과 시험은 프론트엔드 담당자가 한다. 현재 나이를 어떻게 얻을지(사용자 입력 등)는 정하지 않았다.

결정 2: **관문 4 새 프로토콜 (HRFAE 방식 모델, 측정 전 고정).**
- 기울기는 목표가 20~69 안에 드는 프레임(15프레임 중 앞 10개, 20.0~64.4세)으로만 잰다.
- 이미지마다 그 기울기를 자기 인종의 기준 기울기로 나눈다. 기준은 MiVOLO 수용 측정의 실제 val 얼굴(레이블 20~69세)에서 예측 나이를 레이블 나이에 회귀한 값이다: **White 0.8082, Black 0.6855, Asian 0.8974, Indian 0.7503, Others 0.7011** (10-14). 선택 스크립트는 실행할 때 이 값을 다시 계산해, 다르면 멈춘다.
- 기준은 0.5 그대로다. 전체(모든 이미지의 중앙값)와 n ≥ 10인 인종마다 적용한다. 관문 1~3과 선택 규칙(ρ 중앙값, 0.01 이내면 신원 유사도)은 바꾸지 않는다. 예외 없음(10-6)도 그대로다.
- **투명성 기록: 이 프로토콜은 10-13의 결과와 10-14의 진단을 본 뒤에 바꿨다.** 이유는 두 가지다. (1) 옵션 C로 정한 학습 범위(20~69)와 평가 범위를 맞추기 위해서다. 이 어긋남은 측정 전에 잡지 못했다(10-14). (2) 평가 모델이 인종마다 실제 얼굴의 나이 차이를 다른 기울기로 읽는다는 것이 측정되었기 때문이다(Black 0.6855, Asian 0.8974 등).
- 결과를 본 뒤 바꾼 규칙이므로, 같은 표본으로 판정하지 않고 10-13과 겹치지 않는 새 표본으로 판정한다(아래).
- 옛 관문 4 값(8-4 방식)을 새 값 옆에 참고로 함께 출력한다. 일반 cGAN(`--model cgan`)은 8-4 방식 그대로다.

결정 3: **새 표본으로 같은 8개 후보를 다시 평가.**
- 표본: val 주 평가 집합에서 10-13의 287장을 뺀 나머지(1,479장)에서 칸(연령대 × 인종)마다 최대 10장, 시드 1. 10-13 표본 목록은 `eval/lists/hrfae_sample_10-13.csv`로 고정했다. 하네스에 `--exclude-sample` 옵션을 추가했다.
- 새 표본 구성(모델을 돌리지 않고 계산): 213장, 10-13 표본과 겹침 0장. 인종별 White 70, Black 48, Asian 27, Indian 46, Others 22. 10장 미만 칸: 40대 Asian 6, 40대 Others 2, 50대 Asian 1, 60대 Black 8, 60대 Indian 6. 빈 칸: 50대 Others, 60대 Asian, 60대 Others, 70대 Asian·Black·Indian, 80대 Asian·Black·Indian.
- 한계: 작은 고령 칸은 10-13 표본이 이미 대부분 가져가, 새 표본은 비백인 고령 얼굴이 적다. 특히 Asian 27장은 대부분 20~40대다. 모든 인종이 n ≥ 10이라 인종별 판정은 된다.
- 이 한계를 안고 진행한다 (2026-12-05, 기획 담당자). 이유: 모든 인종이 n ≥ 10이다. 젊은 쪽으로 치우친 Asian 입력은 서비스가 사용자를 현재 나이 이상으로 늙히는 방식과 맞는다. 고령 Asian 얼굴은, 통과한 후보가 있으면 전체 val 주 평가 집합 재평가에서 다룬다.
- 10-13의 후보별 CSV는 새 실행이 같은 파일 이름을 덮어쓰므로 `eval/results/hrfae_selection/csv_10-13/`에 복사해 두었다. 10-13의 선택 결과 폴더도 그대로 남는다. 새 결과는 `eval/results/hrfae_selection_10-15/`에 쓴다. `eval/hrfae_diagnostics.py`는 `eval/results/`의 후보별 CSV를 읽으므로, 새 실행 뒤에 다시 돌리면 새 표본의 값이 나온다.
- 실행 명령(커밋 뒤): `caffeinate -i nice .venv/bin/python eval/select_checkpoint.py --model hrfae --seed 1 --exclude-sample eval/lists/hrfae_sample_10-13.csv --out-name hrfae_selection_10-15`
- 통과한 후보가 있으면 스크립트가 전체 val 주 평가 집합과 엄격 부분집합으로 다시 평가한다(이 재평가는 10-13 표본도 포함한 전체 집합이다). 그다음 10-8의 65세 사람 확인을 준비한다. test는 최종 보고까지 쓰지 않는다.

측정 전 확인 (이미 본 데이터로만):
- 기준 기울기 재계산이 고정값과 같다.
- 10-13 표본 CSV에 새 관문 4를 적용하면 10-14 진단 D2b와 같은 값이 나온다(예: 28k 전체 0.698, Black 0.604). 옛 관문 4 값은 10-13과 같다(28k 전체 0.528, Black 0.436). 이 값들은 판정에 쓰지 않는다.
- `--model cgan`의 관문 4는 이전과 같은 값을 낸다(30k: 0.058, Asian -0.018).

### 10-16. 새 표본 선택 결과, 전체 재평가, 65세 사람 확인 준비 (2026-12-05, val만, test 미사용)

실행: `eval/select_checkpoint.py --model hrfae --seed 1 --exclude-sample eval/lists/hrfae_sample_10-13.csv --out-name hrfae_selection_10-15`. 실행 전에 `eval/select_checkpoint.py`(`14c8d966…78d8`), `eval/harness.py`, `ml/export_onnx.py`, `ml/hrfae.py`, `eval/lists/hrfae_sample_10-13.csv`가 커밋 `5fd87b3`의 파일과 같음을 SHA-256으로 확인했다. 기준 기울기 재계산이 고정값과 같았다. 결과를 본 뒤 규칙을 바꾸지 않았다.

후보 평가 (새 표본 213장, 셀당 최대 10장, 시드 1, 10-13 표본과 겹침 0). 8개 모두 FP32 내보내기와 연산자 검사 통과. G1(0.000), G2(0.000, 전체와 Asian), G3(신원 0.807~0.921 > impostor p99)는 모든 후보가 통과했다. 관문 4는 새 프로토콜(10-15), 괄호는 옛 8-4 값(참고만):

| 단계 | ρ | 신원 | G4 전체 | White | Black | Asian | Indian | Others | 판정 |
|---|---|---|---|---|---|---|---|---|---|
| 4k | 1.000 | 0.825 | 0.570 (0.459) | **0.491** (0.420) | 0.599 (0.450) | 0.573 (0.515) | 0.588 (0.437) | 0.591 (0.465) | FAIL |
| 8k | 1.000 | 0.865 | 0.604 (0.505) | 0.572 (0.517) | 0.617 (0.424) | 0.608 (0.520) | 0.631 (0.490) | 0.677 (0.599) | PASS |
| 12k | 0.989 | 0.890 | 0.628 (0.495) | 0.563 (0.472) | 0.545 (0.409) | 0.684 (0.629) | 0.675 (0.515) | 0.827 (0.579) | PASS |
| 16k | 0.996 | 0.893 | 0.676 (0.521) | 0.651 (0.464) | 0.660 (0.473) | 0.707 (0.650) | 0.699 (0.509) | 0.855 (0.555) | PASS |
| 20k | 0.975 | 0.900 | 0.661 (0.507) | 0.616 (0.472) | 0.594 (0.426) | 0.729 (0.645) | 0.745 (0.528) | 0.851 (0.552) | PASS |
| 24k | 0.971 | 0.904 | 0.679 (0.526) | 0.650 (0.496) | 0.618 (0.453) | 0.679 (0.653) | 0.755 (0.527) | 0.869 (0.598) | PASS |
| 28k | 0.986 | 0.906 | 0.705 (0.531) | 0.625 (0.492) | 0.651 (0.495) | 0.710 (0.622) | 0.718 (0.528) | 0.949 (0.638) | PASS |
| 30k | 0.975 | 0.914 | 0.681 (0.512) | 0.601 (0.459) | 0.608 (0.437) | 0.712 (0.645) | 0.763 (0.525) | 0.822 (0.609) | PASS |

- 인종별 n: White 70, Black 48, Asian 27, Indian 46, Others 22.
- **선택: 16k.** 통과 후보 중 ρ가 가장 높은 것은 8k(1.000)다. 0.01 이내(0.990 이상)인 후보는 8k와 16k(0.996)이고, 신원 유사도가 더 높은 16k(0.893 > 0.865)를 골랐다(8-4 순위 규칙).

전체 재평가 (16k, val 주 평가 집합 1,766장과 엄격 부분집합 1,606장, 약 3시간 8분):

| 인종 | n | ρ | 옛 G4 기울기 비율 | 새 G4 (참고) | MAE | 신원 | 미검출 프레임 | 엄격: n / ρ / 새 G4 / 신원 |
|---|---|---|---|---|---|---|---|---|
| White | 743 | 0.996 | 0.522 | 0.651 | 13.61 | 0.890 | 1 | 674 / 0.996 / 0.654 / 0.890 |
| Black | 378 | 0.989 | 0.445 | 0.597 | 15.98 | 0.888 | 0 | 334 / 0.989 / 0.609 / 0.884 |
| Asian | 227 | 0.996 | 0.645 | 0.733 | 12.59 | 0.843 | 0 | 210 / 0.996 / 0.738 / 0.841 |
| Indian | 314 | 0.996 | 0.556 | 0.740 | 12.82 | 0.886 | 1 | 293 / 0.996 / 0.743 / 0.886 |
| Others | 104 | 0.986 | 0.565 | 0.818 | 13.10 | 0.864 | 0 | 95 / 0.979 / 0.841 / 0.859 |
| 전체 | 1,766 | 0.996 | 0.531 | 0.675 | 13.81 | 0.884 | 2 | 1,606 / 0.996 / 0.684 / 0.883 |

- 새 G4 값은 하네스 출력의 이미지별 CSV에 선택 스크립트의 계산을 그대로 적용한 참고값이다. 전체 집합에서도 모든 인종이 0.5 이상이다(주 평가 집합과 엄격 부분집합 모두).
- 선택 편향: 이 전체 집합에는 프로토콜 변경의 근거가 된 10-13 표본 287장과, 선택에 쓴 10-15 표본 213장이 모두 들어 있다. 그래서 전체 재평가 값은 독립적인 확인이 아니다. 독립적인 확인은 test(최종 보고)에서만 가능하다.
- 목표 연령대별 편향(주 평가 집합, 예측 − 목표): 20대 +8.27, 30대 +2.26, 40대 −2.56, 50대 −6.40, 60대 −10.88(평가 모델 자체 편향 −4.15), 70대 −19.21, 80대 −28.83(70대·80대는 서비스 범위 밖, 낮은 신뢰도).
- 하네스의 15프레임은 20~89세를 그대로 쓴다. MAE와 옛 기울기 비율에는 서비스 범위 밖 구간이 섞여 있다.

8-7 관찰 항목 (Asian ρ) 재확인, 선택된 16k의 전체 재평가 기준:
- Asian ρ 0.996, 전체 0.996. Asian 20대 칸(n 125) ρ 0.996.
- 일반 cGAN 24k의 전체 재평가에서는 Asian 0.371, 전체 0.757, Asian 20대 칸 0.036이었다(8-7).
- 생성기가 나이를 실제로 바꾸는 모델에서는 Asian ρ의 차이가 나타나지 않는다. 8-7의 가설(나이를 거의 바꾸지 못하는 생성기에서는 ρ가 평가 모델의 읽기 안정성에 좌우된다)과 맞는 관찰이지만, 가설을 직접 검증한 실험은 아니다.

65세 사람 확인 준비 (10-8 결정 3, 라벨링은 시작하지 않음):
- 생성: `eval/human_check_65.py --model ml/outputs/onnx/hrfae_kaggle_s016000.onnx`, 시드 0, val 주 평가 집합.
  - 생성 항목 50개: 원본 20~39세, 인종마다 10장, 목표 65세로 16k 모델이 만든 출력.
  - 대조 항목 20개: 실제 60대 얼굴, 인종마다 4장, 부족분은 White로 채움. 결과는 White 7, Black 4, Asian 4, Indian 4, Others 1(val 주 평가 집합 60대 Others가 1장뿐).
  - 70개 모두 같은 로더를 거친 128px PNG이고, 시드로 섞어 `item_001`~`item_070`으로 이름을 붙였다.
- 파일(`eval/results/labeling/aging_check_65/`, 커밋하지 않음): `items.csv`(항목 id, 이미지, 라벨 칸)와 `items/`는 페이지가 읽는다. `key.csv`(생성/실제, 원본 파일, 나이, 인종, 목표)는 라벨링 서버가 읽지 않는다. MiVOLO 값은 라벨링이 끝난 뒤 계산한다.
- 라벨링 페이지: `eval/labeling/server.py --set aging-check`. 라벨 `50s or younger`, `60s`, `70s or older`, `not a usable face`, `unsure`(단축키 1~5). 페이지에는 항목 id와 이미지만 간다. 서버를 띄워 확인한 결과, 상태 응답에 파일 이름, 생성/실제 구분, 목표 나이가 없고, 이미지 경로로 `key.csv`에 접근할 수 없다(404). 확인 중 라벨은 저장하지 않았다.
- 기존 쌍 라벨링 세트(`review`, `band-rest`)는 라벨 목록과 설명을 세트별로 받도록 바뀌었고, `review` 세트가 238개 항목과 저장된 라벨 238개를 그대로 불러오는 것을 확인했다.
- 실행 방법(기획 담당자): `.venv/bin/python eval/labeling/server.py --set aging-check`, 브라우저에서 `http://127.0.0.1:8765/`. 끝나면 Export labels.

### 10-17. 65세 사람 확인 결과 (2026-12-05, 16k, val 주 평가 집합, 판정자 1명)

- 라벨링: 기획 담당자가 70개 항목에 모두 라벨을 달고 내보냈다. 그 뒤에 키를 열고 MiVOLO를 돌렸다. 스크립트 `eval/human_check_65_report.py`, 출력 `eval/results/labeling/aging_check_65/report.txt`(커밋하지 않음). 라벨 파일은 읽기만 했다.
- 계산 전에 고정한 정의: MiVOLO 입력은 판정자가 본 128px PNG 그대로다. "어리게 / 60대 / 늙게"는 `50s or younger` / `60s` / `70s or older`이고, 비율의 분모는 전체 항목 수다. 숨은 과노화 비율의 분모는 생성 항목 50개 전체다. 95% 구간은 Clopper–Pearson이다.

| 라벨 | 생성 항목 (목표 65세, n 50) | 실제 60대 대조 (n 20) |
|---|---|---|
| 50s or younger | 48 (96.0%, 86.3~99.5%) | 2 (10.0%, 1.2~31.7%) |
| 60s | 2 (4.0%, 0.5~13.7%) | 7 (35.0%, 15.4~59.2%) |
| 70s or older | 0 (0.0%, 0.0~7.1%) | 11 (55.0%, 31.5~76.9%) |
| not a usable face | 0 | 0 |
| unsure | 0 | 0 |
| MiVOLO 중앙값 | 54.1세 (69세 이하 49/50) | 62.3세 (69세 이하 18/20) |

- **숨은 과노화**(MiVOLO 69세 이하, 판정 `70s or older`): 0/50 (0.0%, 0.0~7.1%). 25% 기준에 걸리지 않는다. "과노화 의심" 표시는 붙이지 않는다. 인종별 모두 0/10.
- **관찰 (기준 없음): 생성 항목을 `50s or younger`로 본 비율** 48/50 (96.0%, 86.3~99.5%). 인종별 White 10/10, Black 10/10, Asian 9/10, Indian 9/10, Others 10/10. 이 48개 항목의 MiVOLO 중앙값은 53.2세이고, 40개를 59세 이하로 읽었다. 전체 재평가의 60대 목표 편향(−10.88년, 평가 모델 자체 편향 −4.15년, 10-16)과 같은 방향이다.
- 대조 항목에서 판정자는 실제 60대 얼굴 20장 중 7장(35.0%)을 60대로, 11장(55.0%)을 70대 이상으로 봤다. 이 판정자는 실제 60대 얼굴을 늙게 보는 쪽으로 치우쳤다. 그런데도 생성 항목은 96%를 50대 이하로 봤다.

인종별 (작은 n, 판정자 1명):

| 인종 | 생성 n | 50대 이하 / 60대 / 70대 이상 | MiVOLO 중앙값 | 대조 n | 50대 이하 / 60대 / 70대 이상 | MiVOLO 중앙값 |
|---|---|---|---|---|---|---|
| White | 10 | 10 / 0 / 0 | 56.6 | 7 | 0 / 2 / 5 | 66.9 |
| Black | 10 | 10 / 0 / 0 | 49.8 | 4 | 1 / 2 / 1 | 48.5 |
| Asian | 10 | 9 / 1 / 0 | 56.2 | 4 | 1 / 2 / 1 | 59.6 |
| Indian | 10 | 9 / 1 / 0 | 53.4 | 4 | 0 / 1 / 3 | 62.3 |
| Others | 10 | 10 / 0 / 0 | 51.2 | 1 | 0 / 0 / 1 | 59.9 |

- 인종별 생성 항목은 10장씩이라 최소 표본 10을 겨우 채운다. 대조 항목은 인종별 1~7장이라 인종별로 요약하지 않고 개수만 적는다.
- 한계: 판정자가 한 명이다. 판정자 사이 일치도를 잴 수 없고, 대조 항목은 그 한 사람의 치우침만 보여 준다. 판정자는 생성/실제 구분과 목표 나이를 몰랐지만, 생성 이미지 특유의 질감 차이로 구분했을 가능성은 배제할 수 없다(확인하지 않음).
- 규칙은 결과를 본 뒤 바꾸지 않았다. 50대 이하 비율에 대한 기준은 두지 않았다(기획 담당자 지시).

### 10-18. v1 기록과 보정(calibration) 개선 제안 (2026-12-05, 학습 전, 승인 전)

결정 (기획 담당자):
- **16k를 현재 최선 후보 v1로 기록한다.** 관문은 통과했지만, 사람 확인과 MiVOLO가 모두 덜 늙힌다고 본다. 목표 65세 생성 얼굴의 MiVOLO 중앙값은 54.1세, 실제 60대 대조 얼굴은 62.3세다(10-17).
- **관문 4의 0.5는 약한 모델을 거르는 최소 기준이지, 보정 기준이 아니다.** 기울기 비율 0.675(10-16 전체 재평가)는 실제 얼굴이 보여 줄 나이 변화의 약 3분의 2만 낸다는 뜻이다. 20~39세 입력을 65세로 늙히면(26~45년) 레이블 나이로 환산해 약 0.325 × 26 ≈ 8.5년에서 0.325 × 45 ≈ 14.6년이 모자란다(기획 담당자 추정 "약 10~15년"과 같은 크기).

#### 10-18-1. 보정 지표 (제안)

정의 (기획 담당자 안): 목표 연령대마다, 생성 얼굴의 MiVOLO 읽기 중앙값 − 그 연령대 실제 얼굴의 MiVOLO 읽기 중앙값. 평가 모델의 편향이 양쪽에 같이 들어가므로 상쇄된다. 서비스 범위 안(목표 20~69, 15프레임 중 앞 10개)만 본다.

16k의 현재 값 (10-16 전체 재평가 파일, val 주 평가 집합 1,766장. 실제 얼굴은 수용 측정 CSV 중 val 주 평가 집합):

| 목표 연령대 | 프레임 목표 | 전체 프레임: 생성 / 실제 / 차이 | 늙히는 방향만(목표 ≥ 원본 나이): 생성 / 차이 | Asian 전체 프레임 차이 | Asian 늙히는 방향 차이 |
|---|---|---|---|---|---|
| 20대 | 20.0, 24.9, 29.9 | 30.9 / 27.2 / +3.8 | 26.7 / −0.5 | +1.5 | +0.2 |
| 30대 | 34.8, 39.7 | 37.3 / 34.2 / +3.1 | 33.5 / −0.7 | −0.6 | −3.6 |
| 40대 | 44.6, 49.6 | 42.2 / 41.2 / +0.9 | 39.6 / −1.6 | +0.6 | −1.0 |
| 50대 | 54.5, 59.4 | 48.7 / 51.3 / −2.6 | 46.9 / −4.5 | −2.2 | −3.3 |
| 60대 | 64.4 | 54.3 / 60.2 / −5.9 | 52.9 / −7.3 | −6.7 | −7.5 |

- 실제 얼굴 n(연령대별): 680, 428, 215, 213, 121. Asian 실제 얼굴은 125, 52, 16, 11, 9장이라 Asian 차이는 참고만 한다.
- 문제 1 (연령대 안의 위치 차이): 프레임 목표는 연령대 안에서 고르게 놓이지 않는다. 예를 들어 50대 프레임은 54.5와 59.4세(중앙 57.0)인데, 실제 50대 얼굴의 레이블 중앙값은 54세다. 그래서 연령대 단위 차이에는 나이 위치의 차이가 섞인다.
- 문제 2 (젊게 만들기 섞임): 전체 프레임에는 원본보다 젊은 목표가 들어 있다. 젊게 만들기는 약하므로(10-15) 젊은 목표에서 생성 읽기가 올라가 차이가 양수가 된다. 서비스는 현재 나이 이상만 늙힌다(10-15).
- 그래서 판정용 지표는 다음 변형을 제안한다: **늙히는 방향 프레임만(목표 ≥ 원본 나이) 쓰고, 프레임 목표 t마다 실제 얼굴 중 레이블이 t ± 2년인 얼굴의 MiVOLO 중앙값과 비교한다(나이 맞춤 차이).**

16k의 나이 맞춤 차이 (전체 인종):

| 프레임 목표 | 실제 n (t ± 2) | 실제 중앙값 | 전체 프레임 차이 | 늙히는 방향 차이 |
|---|---|---|---|---|
| 20.0 | 87 | 23.8 | +5.1 | −2.6 |
| 24.9 | 399 | 27.1 | +3.6 | −3.2 |
| 29.9 | 260 | 29.9 | +3.5 | −2.1 |
| 34.8 | 176 | 35.3 | +0.7 | −3.8 |
| 39.7 | 125 | 38.2 | +0.1 | −3.0 |
| 44.6 | 69 | 42.0 | −1.0 | −3.7 |
| 49.6 | 72 | 48.0 | −4.5 | −7.1 |
| 54.5 | 105 | 50.1 | −3.4 | −5.3 |
| 59.4 | 71 | 56.5 | −5.9 | −7.6 |
| 64.4 | 44 | 61.6 | −7.3 | −8.7 |

- 관찰: 늙히는 방향의 목표 20.0세 프레임은 원본도 20세라 거의 복원에 가깝다. 그런데도 차이가 −2.6이다. 생성 얼굴은 나이와 관계없이 실제 얼굴보다 약 2~3년 어리게 읽히는 오프셋이 있을 수 있다(질감이 매끈해지는 등, 확인하지 않음).
- Asian의 나이 맞춤 기준은 표본이 너무 작다(예: 64.4 ± 2에 3장). Asian은 판정에 쓰지 않고 연령대 단위 값으로 따로 보고한다.

#### 10-18-2. 보정 수용 기준 (제안, 학습 전 고정)

- 지표: 늙히는 방향 프레임의 나이 맞춤 차이를 목표 연령대마다 프레임 평균한 값(20대: 20.0~29.9, 30대: 34.8·39.7, 40대: 44.6·49.6, 50대: 54.5·59.4, 60대: 64.4). val 주 평가 집합 전체로 잰다.
- 기준: **30대~60대 각각 차이의 절댓값 3.0년 이하.** 덜 늙힘과 지나친 늙힘을 같이 막는다. 관문 1~4와 선택 규칙에 더해, 선택된 체크포인트에 적용한다.
- 근거:
  - 3년은 연령대의 약 3분의 1이다. 사람 확인에서 생성 65세가 실제 60대보다 약 8년 어리게 읽혔을 때(54.1 대 62.3) 판정자는 96%를 50대 이하로 봤다. 3년은 그보다 훨씬 작은 차이다.
  - 실제 얼굴 기준값의 흔들림보다 커야 한다. 64.4 ± 2의 실제 얼굴은 44장이고, MiVOLO 개인 오차의 표준편차는 60대에서 8.88년(4-6-1)이다. 중앙값의 표준오차는 대략 1.25 × 8.88 / √44 ≈ 1.7년(정규분포 가정, 추정)이다. 3년은 그 약 2배다.
  - 20대는 판정에서 뺀다. 늙히는 방향의 20대 프레임은 원본이 20대인 복원에 가까운 프레임이라 보정보다 위의 오프셋을 잰다.
- 16k에 적용하면(참고, 판정 아님): 30대 −3.4, 40대 −5.4, 50대 −6.5, 60대 −8.7로 네 연령대 모두 기준을 넘는다.
- Asian과 인종별 값은 연령대 단위로 함께 보고하되(최소 표본 10 규칙), 실제 얼굴 기준 표본이 작아 기준은 두지 않는다.

#### 10-18-3. 개선 방법 비교 (선택하지 않음)

| 안 | 내용 | 장점 | 단점 |
|---|---|---|---|
| 1. 나이 손실 가중치 올리기 | 고정 회귀 모델 나이 손실의 가중치를 1에서 올린다(예: 2~3, 값은 따로 제안) | 구조와 파이프라인을 그대로 쓴다. 신원 유사도에 여유가 크다(전체 0.884, impostor p99 0.166~0.252) | 다시 학습해야 한다(Kaggle 약 7시간 + 선택 약 3.5~7시간). 회귀 모델도 60대를 약 4년 어리게 읽으므로(9-6) 가중치를 올리면 그 편향도 함께 커진다. 질감 손상이나 적대 학습 불균형이 생길 수 있다(추정) |
| 2. 학습 목표를 89세까지 넓히고 A안 재매핑 | 목표 20~89, 나이 손실 목표를 `m(t)`(실제 t세 얼굴을 회귀 모델이 읽는 값)로 둔다(10-3 A안) | 69세 이후 평탄화가 풀려, 서비스 범위 끝(60대)까지 반응이 이어질 수 있다. 70대 이상은 서비스 범위 밖이라도 내부 여유로 쓸 수 있다 | 다시 학습해야 한다. 회귀 모델과 MiVOLO가 70대·80대에서 7~12년 어리게 읽는 구간이다. `m(t)`를 train으로 추정하면 덜 보정되고, val로 추정하면 평가 집합 정보가 학습에 들어간다. train의 70대·80대 얼굴이 적다(559, 404장) |
| 3. 추론 시 목표 재매핑 | 다시 학습하지 않고, 요청 나이 t를 모델 입력 t′로 바꾼다. t′는 반응 곡선에서 생성 읽기가 실제 t세 읽기와 같아지는 입력이다 | 학습이 필요 없다. 1, 2안과 함께 쓸 수 있다. 입출력 계약은 그대로다(입력값만 바뀜) | 여유가 작다(아래). 곡선을 val로 추정하면 평가 집합 정보가 들어가므로 train 이미지로 추정해야 한다. 모델마다 재매핑 표를 버전으로 고정해야 하고, 프론트엔드가 적용한다. 69세를 넘는 입력은 학습하지 않은 외삽이다 |

3안의 여유 (16k 반응 곡선, 전체 프레임 기준):
- 입력 나이별 MiVOLO 중앙값: 64.4 → 54.3, 69.3 → 56.3, 74.2 → 57.0, 79.1 → 57.2, 84.1 → 57.3, 89.0 → 57.3. 곡선은 단조 증가하지만 69세 이후 거의 평평하다.
- 입력 64.4보다 위로 얻을 수 있는 여유는 최대 약 3.0년(89 입력에서 57.3)이다. 늙히는 방향 프레임만 보면 4.4년, Asian은 2.9년이다.
- 실제 얼굴과 같은 읽기를 내는 데 필요한 입력(전체 프레임 곡선): 목표 49.6 → 약 56.1, 54.5 → 약 58.8, 59.4 → 약 70.8(학습 범위 밖), 64.4 → 도달 불가(실제 61.6, 곡선 최대 57.3).
- 따라서 3안만으로는 50대 앞쪽까지는 학습 범위 안의 입력으로 맞출 수 있지만, 60대 목표는 맞출 수 없다. 이 추정은 전체 프레임 곡선 기준이다. 늙히는 방향 곡선은 더 낮아서 필요한 입력이 더 크다.

#### 10-18-4. 사람 확인

다음에 선택되는 후보에도 10-8과 같은 설계로 65세 사람 확인을 반복한다(원본 20~39세 인종별 10장, 실제 60대 대조 20장, 목표 가리기, 라벨을 다 단 뒤 MiVOLO 공개, 25% 표시 규칙). 같은 판정자, 같은 시드를 쓸지는 그때 정한다.

- test는 쓰지 않았다. 이 절의 수치는 모두 기존 전체 재평가 파일과 수용 측정 CSV에서 계산했다.

### 10-19. 보정 기준 확정, 나이 손실 가중치 두 실행 (2026-12-05, 학습 전)

결정 (기획 담당자):
1. **보정 지표와 기준 확정 (새 학습 전 고정).** 늙히는 방향 프레임만(목표 ≥ 원본 나이), 프레임 목표 t마다 레이블 t ± 2년인 실제 val 주 평가 집합 얼굴과 비교, 30대~60대 연령대마다 프레임 차이의 평균이 **절댓값 3.0년 이하**. Asian은 따로 보고하고, 최소 표본 규칙(양쪽 모두 n ≥ 10)을 적용한다.
2. **관찰 기록 (미확인):** 복원에 가까운 프레임(원본 20세, 목표 20.0세)이 약 2.6년 어리게 읽힌다(10-18). 이 오프셋은 사용자도 같은 출력을 보므로 기준 안에 그대로 둔다(따로 빼지 않는다).
3. **방법:** 1안(나이 손실 가중치 올리기)을 주 단계로 한다. 3안(추론 시 재매핑, 반응 곡선은 train 이미지로만 추정)은 다시 학습한 뒤 마지막 작은 보정으로 남겨 둔다. 2안은 미룬다.
5. **선택:** 기존 관문 1~4(관문 4는 10-15 프로토콜)에 보정 기준을 더해 학습 전에 고정한다. 프로토콜이 측정 전에 고정되므로 이미 쓴 val 표본을 다시 써도 된다. test는 최종 보고까지 쓰지 않는다. 선택된 후보에 사람 확인을 반복한다.
6. 보정 지표를 선택 스크립트에 넣고, 새 실행 전에 10-18의 16k 값을 재현하는지 확인한다(아래).

#### 10-19-1. 나이 손실 가중치 두 값 (제안)

- **3.0과 10.0**, Kaggle 실행 두 번(각각 따로). 다른 설정은 v1(10-12)과 같다(시드 0, 배치 32, 30,000스텝 상한, 목표 섞어 뽑기 0.5).
- 근거:
  - v1(가중치 1)은 학습 범위 기울기 비율이 0.6대(10-16)이고, 보정 차이가 30대 −3.4에서 60대 −8.7년이다. 가중치를 올려야 하는 방향은 분명하지만 얼마나 올려야 할지는 모른다.
  - 로그 간격(1 → 3 → 10)으로 두 값을 띄워, 결과가 방향을 알려 주게 한다. 3이 아직 덜 늙히고 10이 기준을 통과하거나 지나치게 늙히면 답은 그 사이다. 둘 다 덜 늙히면 10보다 위, 둘 다 지나치게 늙히면 3보다 아래다. 2와 3처럼 가까운 값은 표본 흔들림 안에서 구분되지 않을 수 있다(추정).
  - 10을 넘지 않는 이유: 10이면 나이 손실 가중치가 복원 손실 가중치(10)와 같아진다. 그보다 크면 나이 손실이 복원을 압도해 신원 보존이 무너질 위험이 커진다(추정). 신원은 관문 3이 지킨다.
  - 서비스 범위(20~69) 안에서 회귀 모델의 편향(60대 −4.10)과 MiVOLO의 편향(60대 −4.15)은 비슷하다(9-6, 4-6-1). 그래서 회귀 모델 기준으로 더 세게 늙히는 것이 MiVOLO 기준 보정과 크게 어긋나지 않을 것으로 본다(추정).
- GPU 할당량: v1의 실측(10-13) 기준으로 실행 한 번은 시간 측정 500스텝(약 7분)과 본 학습 30,000스텝(평균 0.8323초/스텝, 약 6.9시간)으로 약 7.1시간이다. 두 번이면 약 14.2시간이다. 주당 할당량 약 30시간(8-3, 미확인)에 들어간다. 이번 주에 쓴 양(일반 cGAN 약 2.4시간, v1 약 7시간)이 같은 주에 잡히는지는 모르지만, 합쳐도 약 24시간이다. 세션당 12시간 한도 안이므로 한 세션에 한 실행씩 차례로 돌린다.
- 실행 방법: `ml/kaggle/hrfae_train.ipynb`의 첫 셀에 `COMMIT`과 `AGE_WEIGHT`(3.0 또는 10.0)를 넣는다. `AGE_WEIGHT`를 넣지 않으면 노트북이 멈춘다. 실행 기록에 `age_weight`가 남고, 체크포인트 인자에도 저장된다(로컬 1스텝 확인: 3.0, 10.0). 내려받은 출력은 `ml/outputs/hrfae_age3_kaggle/hrfae/`와 `ml/outputs/hrfae_age10_kaggle/hrfae/`에 둔다.

#### 10-19-2. 선택 절차 (학습 전 고정 제안, 세부는 확인 필요)

- 두 실행의 후보(각 4,000스텝마다와 마지막, 각 8개)를 합쳐 한 번에 평가하고 순위를 매긴다. 순위 규칙은 8-4 그대로다(ρ 중앙값, 0.01 이내면 신원 유사도). 예외 없음.
- 표본: 하네스 기본값(시드 0, 셀당 최대 10장, 10-13의 287장과 같은 표본).
- 관문: G1~G4(10-15 프로토콜) + **G5 보정**(위 기준). G5는 셀당 10장 표본으로 후보를 거르고, 선택된 체크포인트는 전체 val 주 평가 집합으로 다시 잰다. **전체 집합에서 G5를 넘지 못하면 그 체크포인트를 확정하지 않고 보고한 뒤 멈춘다**(다음 후보로 넘어가지 않는다).
- 명령: `caffeinate -i nice .venv/bin/python eval/select_checkpoint.py --model hrfae_age3 hrfae_age10 --out-name hrfae_age_selection`
- 예상 시간(추정): 후보 16개 × 약 30분 ≈ 8시간, 통과하면 전체 재평가 약 3시간 추가.
- 사람 확인: 선택된 후보에 10-8과 같은 설계로 반복한다(같은 시드를 쓸지는 그때 정한다).

#### 10-19-3. 구현과 재현 확인

- `eval/select_checkpoint.py`에 G5를 넣었다(`calibration()`, `calibration_gate()`). 실제 얼굴 기준은 MiVOLO 수용 측정 CSV에서 val 주 평가 집합에 해당하는 얼굴이다. 프레임마다 생성 쪽과 실제 쪽이 모두 n ≥ 10이어야 계산하고, 아니면 "n < 10, not summarized"로 둔다. 연령대에 계산된 프레임이 없으면 G5 실패다.
- `--model`은 여러 실행을 받아 후보를 합친다. 새 실행 두 개(`hrfae_age3`, `hrfae_age10`)만 G5가 켜져 있다. `cgan`과 `hrfae`(v1)는 이전과 같다.
- `--calibration-only <per_frame.csv>`로 한 파일의 G5를 출력할 수 있다.
- 재현 확인: v1 16k의 전체 재평가 파일에 적용하면 10-18의 프레임별 값 10개가 소수 첫째 자리까지 모두 같고, 연령대 값은 30대 −3.42, 40대 −5.40, 50대 −6.47, 60대 −8.67로 10-18(−3.4, −5.4, −6.5, −8.7)과 같다. G5 판정은 FAIL이다(참고).
- 같은 파일에서 Asian은 30대만 계산되고(−6.55), 40대~60대는 실제 Asian 얼굴이 t ± 2년 창에서 10장 미만이라 요약되지 않는다. Asian 보정은 사실상 30대만 볼 수 있다.
- 관문 1~4 계산은 바뀌지 않았다(10-15 표본 30k의 G4 전체 0.681, Black 0.608로 10-16과 같음).

### 10-20. 순위 규칙과 Asian 보정 보고 변경 (2026-12-05, 기획 담당자, 새 학습 전 고정)

1. **G5가 켜진 실행(10-19의 두 실행)의 순위:** 관문 1~5를 모두 통과한 후보 중 30대~60대 보정 차이 절댓값의 최댓값이 가장 작은 후보를 고른다. 최솟값과 0.25년 이내인 후보가 여럿이면 신원 유사도 중앙값이 높은 후보를 고른다. ρ는 순위에 쓰지 않는다. v1 후보들은 ρ가 모두 1.0 근처라 ρ로 구분되지 않았다(10-16). 10-19-2의 순위 문장("8-4 그대로")을 이것으로 대체한다. `cgan`과 v1 `hrfae`는 이전 규칙 그대로다.
2. **Asian 보정 보고 추가 (보고만):** t ± 2년 창에서는 Asian 연령대 대부분이 최소 표본에 못 미친다. 그래서 t ± 5년 창의 Asian 차이도 함께 보고한다. 기준이 아니며 선택에 쓰지 않는다. 최소 표본 규칙(양쪽 n ≥ 10)은 그대로 적용한다.
3. 10-19의 나머지(가중치 3.0과 10.0, 후보 16개 합쳐 선택, 287장 표본, 선택된 후보의 전체 val 재측정, 전체 val에서 G5 실패 시 보고하고 멈춤)는 승인되었다.

구현 확인 (`eval/select_checkpoint.py`):
- 16k 전체 재평가 파일에 다시 적용해 10-18의 프레임별 값 10개와 연령대 값(−3.42, −5.40, −6.47, −8.67)이 그대로 나온다. 최대 |차이|는 8.67이다.
- 순위 함수는 가상의 후보로 확인했다: 최대 |차이| 1.00(신원 0.80), 1.20(0.85), 1.30(0.99)이면 1.20 후보를 고르고(0.25 이내 중 신원 최고), 1.30은 0.25 밖이라 제외된다.
- 16k의 Asian t ± 5년 값(참고): 30대 −5.79, 40대 −2.26(2프레임 중 1개), 50대 −5.25(2프레임 중 1개), 60대는 여전히 n < 10이다. t ± 2년에서는 30대(−6.55)만 계산되었다.

### 10-21. 나이 손실 가중치 3.0과 10.0 실행, 합친 선택 결과 (2026-12-07, val만, test 미사용)

실행 기록 (`ml/outputs/hrfae_w3/hrfae/`, `ml/outputs/hrfae_w10/hrfae/`, 커밋하지 않음):
- 판정에 쓴 두 실행은 모두 커밋 `eab6331c603cb33fa465f03e145dd4be7092de54`에서 돌았다. 이와 별도로 Kaggle 버전 하나가 커밋되지 않은 상태에서 시작되었다가 중지되었다. 그 버전의 출력은 판정에 쓰지 않았다.
- 두 실행 모두 Python 3.13.16, torch 2.15.0+cu132, torchvision 0.29.2+cu132, CUDA 13.2, cuDNN 92600, Tesla T4, numpy 2.5.5, Pillow 13.0.0. 고정 torch 사용: 예. 분할 CSV와 매니페스트 해시 일치, train 14,642장. 회귀 모델 해시 `41ae21e8…c388` 일치.
- 기록된 `age_weight`: 3.0과 10.0(체크포인트 인자에도 같은 값).
- 시간 측정(500스텝): 0.7674초/스텝(w3), 0.8305초/스텝(w10). 본 학습 30,000스텝 완료, 로그 마지막 줄의 누적 평균 0.7781초/스텝(약 6.5시간), 0.8599초/스텝(약 7.2시간). 이어 학습 없음.
- 체크포인트 15개씩 저장, 파일 해시가 실행 기록과 일치. 로그에 error, traceback, nan, exception 없음. 손실 값은 해석하지 않았다.
- 로컬 확인(각 30k): 고정 버전에서 `weights_only`로 불러짐, G와 D 키 일치. FP32 ONNX 내보내기와 연산자 검사 통과, PyTorch 대비 최대 차이 1.94e-05(w3), 1.68e-05(w10).
- 스크립트가 읽는 경로(10-19-1)에 맞추려고 `ml/outputs/hrfae_age3_kaggle -> hrfae_w3`, `ml/outputs/hrfae_age10_kaggle -> hrfae_w10` 심볼릭 링크를 두었다. 재현에 필요하므로 남겨 둔다.

선택 (`eval/select_checkpoint.py --model hrfae_age3 hrfae_age10 --out-name hrfae_age_selection`):
- 실행 전에 `eval/select_checkpoint.py`(`8c7de921…7e27`), `eval/harness.py`, `ml/export_onnx.py`, `ml/hrfae.py`가 커밋 `eab6331`의 파일과 같음을 SHA-256으로 확인했다. 기준 기울기 재계산이 고정값과 같았다. 결과를 본 뒤 규칙을 바꾸지 않았다.
- 표본: 10-13과 같은 287장(시드 0, 셀당 최대 10장). 16개 후보 모두 FP32 내보내기와 연산자 검사 통과. G1(0.000)과 G3(다섯 인종 모두)는 모든 후보가 통과했다.

| 후보 | 신원 | G2 전체/Asian | G4 전체 | White | Black | Asian | Indian | Others | G5 30대 | 40대 | 50대 | 60대 | 최대 \|차이\| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w3 4k | 0.787 | 0.000/0.000 | 0.431 F | 0.403 F | 0.435 F | 0.380 F | 0.495 F | 0.525 | −0.83 | −3.65 F | −5.59 F | −8.94 F | 8.94 |
| w3 8k | 0.809 | 0.000/0.000 | 0.474 F | 0.462 F | 0.425 F | 0.452 F | 0.487 F | 0.501 | −2.52 | −5.13 F | −6.99 F | −9.79 F | 9.79 |
| w3 12k | 0.831 | 0.000/0.000 | 0.468 F | 0.442 F | 0.444 F | 0.490 F | 0.498 F | 0.496 F | −3.08 F | −5.16 F | −5.70 F | −8.00 F | 8.00 |
| w3 16k | 0.844 | 0.000/0.000 | 0.538 | 0.552 | 0.472 F | 0.529 | 0.548 | 0.595 | −4.81 F | −6.25 F | −6.96 F | −8.35 F | 8.35 |
| w3 20k | 0.858 | 0.000/0.000 | 0.534 | 0.589 | 0.442 F | 0.544 | 0.556 | 0.573 | −4.29 F | −6.26 F | −5.99 F | −7.49 F | 7.49 |
| w3 24k | 0.856 | 0.000/0.000 | 0.592 | 0.613 | 0.484 F | 0.595 | 0.612 | 0.649 | −5.57 F | −7.25 F | −5.86 F | −6.80 F | 7.25 |
| w3 28k | 0.834 | 0.000/0.000 | 0.654 | 0.601 | 0.609 | 0.646 | 0.675 | 0.723 | −3.19 F | −3.35 F | −3.59 F | −4.84 F | 4.84 |
| w3 30k | 0.842 | 0.000/0.000 | 0.613 | 0.600 | 0.501 | 0.611 | 0.644 | 0.686 | −4.43 F | −5.54 F | −5.29 F | −5.79 F | 5.79 |
| w10 4k | 0.689 | 0.007/0.014 | 0.519 | 0.562 | 0.503 | 0.410 F | 0.507 | 0.665 | −0.06 | −2.24 | −3.52 F | −5.58 F | 5.58 |
| w10 8k | 0.715 | 0.020/0.032 | 0.435 F | 0.450 F | 0.371 F | 0.399 F | 0.455 F | 0.549 | −1.05 | −2.92 | −5.53 F | −10.20 F | 10.20 |
| w10 12k | 0.706 | 0.050/0.042 | 0.396 F | 0.432 F | 0.389 F | 0.383 F | 0.367 F | 0.404 F | −1.91 | −4.76 F | −6.91 F | −10.68 F | 10.68 |
| w10 16k | 0.755 | 0.013/0.006 | 0.398 F | 0.377 F | 0.347 F | 0.359 F | 0.425 F | 0.422 F | −4.19 F | −6.96 F | −9.11 F | −12.39 F | 12.39 |
| w10 20k | 0.735 | 0.009/0.000 | 0.548 | 0.590 | 0.574 | 0.469 F | 0.560 | 0.590 | −4.39 F | −4.73 F | −6.05 F | −7.88 F | 7.88 |
| w10 24k | 0.718 | 0.021/0.005 | 0.517 | 0.557 | 0.464 F | 0.473 F | 0.512 | 0.642 | −4.80 F | −6.84 F | −7.60 F | −6.10 F | 7.60 |
| w10 28k | 0.764 | 0.003/0.000 | 0.419 F | 0.486 F | 0.312 F | 0.449 F | 0.419 F | 0.470 F | −5.92 F | −9.79 F | −11.46 F | −13.32 F | 13.32 |
| w10 30k | 0.717 | 0.004/0.004 | 0.439 F | 0.457 F | 0.376 F | 0.434 F | 0.474 F | 0.532 | −4.21 F | −5.97 F | −8.61 F | −11.76 F | 11.76 |

(F: 기준 미달. G4 인종별 n: White 70, Black 61, Asian 63, Indian 57, Others 36. G5 프레임 수: 30~50대 2/2, 60대 1/1. w10 12k의 G2 0.050은 기준 0.05의 경계이고 스크립트 판정은 통과다.)

- **선택 없음.** 관문 1~4를 통과한 후보는 w3 28k와 w3 30k뿐이고, 둘 다 G5에서 네 연령대 모두 실패했다. 예외가 없으므로(10-6) 고르지 않고 멈췄다. 전체 val 재측정과 65세 사람 확인은 선택된 후보에만 하므로 하지 않았다.
- Asian 보정(보고만): t ± 2년 창에서는 30대만 계산된다(−8.84 ~ −2.72). t ± 5년 창의 40대와 50대 값은 두 프레임 가운데 한 프레임으로 계산했고, 60대는 두 창 모두 n < 10이다. 후보별 값은 `eval/results/hrfae_age_selection/selection.txt`에 있다.

같은 표본, 같은 단계의 가중치 비교 (보고만, 판정 불변):
- v1(가중치 1)의 G5는 10-13 실행의 CSV 사본(`eval/results/hrfae_selection/csv_10-13/`, 시드 0, 같은 287장, 파일 목록 일치 확인)에 `--calibration-only`를 적용해 계산했다. v1의 판정은 10-16 그대로다.

| 단계 | 최대 \|차이\| w1 / w3 / w10 | 30대 w1 / w3 / w10 | 40대 | 50대 | 60대 |
|---|---|---|---|---|---|
| 4k | 5.73 / 8.94 / 5.58 | −2.22 / −0.83 / −0.06 | −3.72 / −3.65 / −2.24 | −3.92 / −5.59 / −3.52 | −5.73 / −8.94 / −5.58 |
| 8k | 7.94 / 9.79 / 10.20 | −4.38 / −2.52 / −1.05 | −5.42 / −5.13 / −2.92 | −6.55 / −6.99 / −5.53 | −7.94 / −9.79 / −10.20 |
| 12k | 5.53 / 8.00 / 10.68 | −2.77 / −3.08 / −1.91 | −4.25 / −5.16 / −4.76 | −3.97 / −5.70 / −6.91 | −5.53 / −8.00 / −10.68 |
| 16k | 6.44 / 8.35 / 12.39 | −2.81 / −4.81 / −4.19 | −4.27 / −6.25 / −6.96 | −5.00 / −6.96 / −9.11 | −6.44 / −8.35 / −12.39 |
| 20k | 6.74 / 7.49 / 7.88 | −3.07 / −4.29 / −4.39 | −4.87 / −6.26 / −4.73 | −5.07 / −5.99 / −6.05 | −6.74 / −7.49 / −7.88 |
| 24k | 5.81 / 7.25 / 7.60 | −2.62 / −5.57 / −4.80 | −4.54 / −7.25 / −6.84 | −4.69 / −5.86 / −7.60 | −5.81 / −6.80 / −6.10 |
| 28k | 5.79 / 4.84 / 13.32 | −1.42 / −3.19 / −5.92 | −2.61 / −3.35 / −9.79 | −3.89 / −3.59 / −11.46 | −5.79 / −4.84 / −13.32 |
| 30k | 7.94 / 5.79 / 11.76 | −3.16 / −4.43 / −4.21 | −5.32 / −5.54 / −5.97 | −6.27 / −5.29 / −8.61 | −7.94 / −5.79 / −11.76 |

- 관찰(해석 보류): 모든 가중치, 모든 단계, 모든 연령대에서 차이가 음수(덜 늙힘)다. 가중치를 올려도 최대 |차이|가 한 방향으로 줄지 않는다. 같은 표본에서 v1의 최대 |차이|는 5.53~7.94이고, v1이 G5를 통과한 연령대는 30대(4k, 12k, 16k, 24k, 28k)와 40대(28k)다. 10-19-1이 전제한 "두 값이 다음 가중치의 방향을 알려 준다"는 판단 방식에 이 결과는 들어맞지 않는다.
- 결과 파일: `eval/results/hrfae_age_selection/`, `eval/results/hrfae_age{3,10}_kaggle_s0*_val_per_*.csv`, `ml/outputs/onnx/hrfae_age{3,10}_kaggle_s0*.onnx` (커밋하지 않음).

### 10-22. 진단: 회귀 모델 악용 가설 (2026-12-07, val만, test 미사용, 판정 불변)

가설: 나이 손실 가중치 10이 3보다 더 덜 늙혔는데, 학습 중 나이 손실은 낮게 유지되었다. 그래서 생성기가 얼굴을 늙히는 대신 고정된 학습 손실용 회귀 모델(9-6)을 속이고 있을 수 있다.

방법 (`eval/regressor_check.py`, SHA-256 `f5ca8cab…d8ce`):
- 대상: v1 16k(가중치 1), w3 28k, w10 16k, w10 28k. 10-13과 같은 287장 표본(시드 0)이다.
- 모델마다 ONNX로 15프레임을 다시 만들고, 같은 프레임을 회귀 모델과 MiVOLO가 모두 읽었다. MiVOLO 값은 선택 실행의 CSV와 네 모델 모두 최대 차이 0.0000년으로 같았다. 즉 관문이 본 프레임과 같은 프레임이다.
- 집계 프레임: 늙히는 방향이면서 학습 범위 안인 프레임(목표 ≥ 원본 나이, 목표 ≤ 69), 즉 G5와 같은 프레임 집합이다. 목표마다 중앙값을 내고, 연령대마다 목표 평균을 냈다.
- 판정 규칙(실행 전에 스크립트에 고정): 연령대가 |회귀 − 목표| ≤ 3.0이면서 MiVOLO − 목표 ≤ −3.0이면 "패턴"으로 본다. 네 연령대 중 3개 이상이면 그 모델이 패턴을 보인다. 가중치 10 체크포인트 두 개가 모두 패턴을 보이면 가설을 지지하는 증거로 기록한다.
- 축소판(40장)으로 저장까지 먼저 확인했다. 규칙은 그 전에 고정했고 바꾸지 않았다.

결과 (생성 프레임, 단위 년):

| 모델 | 연령대 | 목표 | 회귀 | MiVOLO | 회귀 − 목표 | MiVOLO − 목표 | 회귀 − MiVOLO |
|---|---|---|---|---|---|---|---|
| w1 16k | 30대 | 37.2 | 35.9 | 34.0 | −1.4 | −3.3 | +1.9 |
| w1 16k | 40대 | 47.1 | 48.8 | 40.7 | +1.7 | −6.4 | +8.1 |
| w1 16k | 50대 | 57.0 | 58.9 | 48.3 | +1.9 | −8.6 | +10.5 |
| w1 16k | 60대 | 64.4 | 66.8 | 55.1 | +2.4 | −9.2 | +11.6 |
| w3 28k | 30대 | 37.2 | 35.3 | 33.6 | −2.0 | −3.7 | +1.7 |
| w3 28k | 40대 | 47.1 | 47.9 | 41.6 | +0.8 | −5.5 | +6.3 |
| w3 28k | 50대 | 57.0 | 57.3 | 49.7 | +0.4 | −7.2 | +7.6 |
| w3 28k | 60대 | 64.4 | 64.1 | 56.7 | −0.2 | −7.6 | +7.4 |
| w10 16k | 30대 | 37.2 | 37.1 | 32.6 | −0.1 | −4.7 | +4.6 |
| w10 16k | 40대 | 47.1 | 47.3 | 38.0 | +0.2 | −9.1 | +9.2 |
| w10 16k | 50대 | 57.0 | 57.5 | 44.2 | +0.6 | −12.7 | +13.3 |
| w10 16k | 60대 | 64.4 | 65.4 | 49.2 | +1.0 | −15.2 | +16.2 |
| w10 28k | 30대 | 37.2 | 36.9 | 30.9 | −0.4 | −6.4 | +6.0 |
| w10 28k | 40대 | 47.1 | 46.9 | 35.2 | −0.3 | −11.9 | +11.7 |
| w10 28k | 50대 | 57.0 | 56.8 | 41.9 | −0.1 | −15.1 | +15.0 |
| w10 28k | 60대 | 64.4 | 64.2 | 48.3 | −0.1 | −16.1 | +16.0 |

(목표당 프레임 수 최소: 30대 79, 40대 131, 50대 180, 60대 216.)

대조 (같은 표본의 실제 입력 얼굴, 레이블 연령대별 중앙값):

| 연령대 | n | 레이블 | 회귀 | MiVOLO | 회귀 − MiVOLO |
|---|---|---|---|---|---|
| 20대 | 50 | 26.0 | 27.0 | 27.2 | −0.2 |
| 30대 | 50 | 32.5 | 31.5 | 34.4 | −2.8 |
| 40대 | 50 | 42.0 | 40.4 | 40.5 | −0.1 |
| 50대 | 45 | 53.0 | 49.6 | 48.1 | +1.5 |
| 60대 | 40 | 64.0 | 60.0 | 60.3 | −0.3 |

판정: **가설을 지지하는 증거로 기록한다**(규칙상 w10 두 체크포인트 모두 4개 연령대에서 패턴).
- 실제 얼굴에서는 두 모델의 차이가 −2.8 ~ +1.5년이다. 생성 프레임에서는 회귀 모델이 목표 ±2.4년 안을 읽는 반면, MiVOLO는 3.3~16.1년 어리게 읽는다. 이 차이는 연령대가 높을수록, 가중치가 클수록 크다(60대: w1 +11.6, w3 +7.4, w10 +16.2와 +16.0).
- 패턴은 w10에만 있는 것이 아니다. 규칙상 w1(v1 16k)과 w3 28k도 네 연령대 모두에서 패턴을 보인다.
- 한계: 이 결과만으로는 "회귀 모델이 속았다"와 "MiVOLO가 생성 이미지를 낮게 읽는다"를 구분할 수 없다. 다만 v1 16k에 대해서는 사람 확인(10-17)에서 목표 65세 출력 50개 중 48개가 "50s or younger"로 판정되었고, 이는 MiVOLO 쪽 읽기와 같은 방향이다. 판정자는 1명이다. w3와 w10에는 사람 확인을 하지 않았다.
- 눈 확인용 이미지: `eval/results/regressor_check/side_by_side_01.png`~`10.png`. 열 순서는 입력, w1 16k, w3 28k, w10 16k, w10 28k이고, 모두 목표 65세다. 입력은 표본 중 20~39세에서 인종마다 2장을 시드 0으로 골랐다. 이미지에는 글자를 넣지 않았고, 원본 파일은 `side_by_side_key.csv`에 있다. 라벨링 대상이 아니다.
- 결과 파일: `eval/results/regressor_check/`(report.txt, frames.csv, PNG, 커밋하지 않음). 이 진단은 10-21의 판정(선택 없음)을 바꾸지 않는다. 새 학습 제안은 하지 않았다.

기획 담당자 눈 확인 (2026-12-07, `side_by_side_01.png`~`10.png`, 판정자 1명):
- 출력은 늙지 않았다. 얼굴, 머리카락, 배경 전체에 반복되는 대각선 빗금(hatching)이 덮여 있고, 가중치 10에서는 빨강-초록 색 번짐(color fringing)이 보인다.
- 가중치 1에는 실제 노화 단서가 빗금과 섞여 있다. 가중치 10은 대부분 빗금이다.
- v1 16k(2열)에도 이미 빗금이 있다. **v1은 이대로는 배포할 수 없다.**
- 이 관찰은 회귀 모델 악용을 눈으로 확인한 것이다. 동시에 관문의 빈틈을 보여 준다. G1~G5 가운데 이미지 아티팩트를 재는 관문이 없다.

### 10-23. 진단: 회귀 모델 입력 변환, 스펙트럼 아티팩트 지표, 사람 확인 아티팩트 라벨, 판별기 (2026-12-07, val만, test 미사용, 판정 불변, 학습 제안 아님)

스크립트: `eval/artifact_check.py`(SHA-256 `ab1190f6…aae7`). 대상은 v1 16k, w3 28k, w10 28k와 실제 얼굴이다. 표본은 10-13과 같은 287장(시드 0)이다. 설정과 해석 규칙은 측정 전에 스크립트 docstring에 고정했다. 축소판(30장)으로 저장까지 먼저 확인했다. 축소판에서 고친 것은 두 가지다. 한 인종만 있는 경우 빈 그룹을 건너뛰게 했고, 흑백 사진은 R − G가 0이라 chroma 값이 정의되지 않으므로 그 집계에서 뺐다. 지표 정의와 규칙은 바꾸지 않았다. 변환하지 않은 회귀 값은 10-22의 `frames.csv`와 세 모델 모두 같았다(최대 차이 0.0000).

#### 10-23-1. 고정 회귀 모델 앞의 가벼운 변환

설정(측정 전 고정):
- blur: Gaussian, 커널 5, σ 1.0
- downup: 128 → 64 → 128, 쌍선형, antialias
- shift: (+3, +3)픽셀 평행 이동, 반사 패딩
- jpeg: 품질 75 왕복

규칙(측정 전 고정):
- 생성 프레임(G5 프레임 집합)에서 차이 = 회귀 − MiVOLO로 둔다. 변환 뒤 차이가 변환 전의 0.75배 이하가 되면 그 연령대에서 "당김"으로 본다. 4개 연령대 중 3개 이상에서 당기면 그 모델에서 당긴다고 본다.
- 실제 얼굴은 레이블 20~60대의 모든 연령대에서 |변환 후 중앙값 − 변환 전 중앙값| ≤ 1.0년이어야 한다.
- 세 모델 모두에서 당기고 실제 얼굴 조건도 지키면 "학습 중 변환이 도움이 될 가능성이 높다"로 본다.

생성 프레임, 회귀 − MiVOLO (년):

| 모델 | 연령대 | 변환 없음 | blur | downup | shift | jpeg |
|---|---|---|---|---|---|---|
| w1 16k | 30대 | +1.9 | −2.3 | −3.4 | −0.0 | +0.1 |
| w1 16k | 40대 | +8.1 | +1.5 | −0.9 | +6.4 | +5.6 |
| w1 16k | 50대 | +10.5 | +2.5 | +0.1 | +8.9 | +6.0 |
| w1 16k | 60대 | +11.6 | +1.5 | −1.6 | +9.6 | +4.9 |
| w3 28k | 30대 | +1.7 | −2.4 | −3.0 | −0.4 | −1.5 |
| w3 28k | 40대 | +6.3 | −1.1 | −2.7 | +4.7 | +1.6 |
| w3 28k | 50대 | +7.6 | −1.1 | −2.8 | +6.4 | +2.8 |
| w3 28k | 60대 | +7.4 | −2.5 | −5.1 | +6.6 | +2.9 |
| w10 28k | 30대 | +6.0 | −1.9 | −2.7 | +4.9 | +3.8 |
| w10 28k | 40대 | +11.7 | +1.9 | −0.6 | +12.9 | +10.5 |
| w10 28k | 50대 | +15.0 | +4.0 | +0.9 | +16.4 | +13.6 |
| w10 28k | 60대 | +16.0 | +4.1 | +0.4 | +16.6 | +13.2 |
| 당기는 모델 수 | | | 3/3 | 3/3 | 0/3 | 2/3 (w10 아님) |

실제 입력 얼굴, 회귀 모델 중앙값의 변화(변환 후 − 변환 전, 년):

| 연령대 | n | 변환 없음 | blur | downup | shift | jpeg |
|---|---|---|---|---|---|---|
| 20대 | 50 | 27.0 | −0.22 | −0.36 | −0.45 | +0.25 |
| 30대 | 50 | 31.5 | −1.24 | −1.74 | −0.60 | +0.82 |
| 40대 | 50 | 40.4 | −2.24 | −3.31 | −1.63 | −0.45 |
| 50대 | 45 | 49.6 | −1.15 | −1.22 | −1.36 | +1.26 |
| 60대 | 40 | 60.0 | −2.34 | −3.30 | −0.96 | −0.51 |

판정(고정 규칙): **네 변환 모두 "지지되지 않음".**
- blur와 downup은 세 모델 모두에서 차이를 줄인다(60대 기준 +11.6 → +1.5, −1.6 등). 그러나 실제 얼굴 읽기도 최대 2.3년, 3.3년 낮춘다. 따라서 실제 얼굴 조건(1.0년)을 넘는다.
- shift는 어느 모델에서도 당기지 않는다.
- jpeg는 w10에서 당기지 않고, 실제 얼굴 50대에서 +1.26년이다.
- 관찰(해석 보류): blur와 downup이 실제 얼굴을 어리게 읽히게 한다는 것은, 회귀 모델이 고주파 성분을 나이 단서로 쓴다는 뜻과 맞는다. 그렇다면 학습 중 같은 변환을 쓸 경우 생성기는 더 늙혀야 같은 손실에 이르게 된다. 이 효과가 도움인지는 이 측정으로 알 수 없다.

#### 10-23-2. 아티팩트 지표 제안 (스펙트럼)

정의(측정 전 고정):
- 공통 처리: 휘도 Y = 0.299R + 0.587G + 0.114B를 쓴다. 평균을 빼고, 2D Hann 창을 씌우고, 파워 스펙트럼을 구한다. r은 픽셀당 주기 단위의 반지름 주파수다.
- hf: r > 0.25인 파워 / r > 0.02인 파워.
- peak: 0.1 ≤ r ≤ 0.5에서, 각 주파수의 파워를 같은 정수 반지름 고리의 중앙값으로 나눈 값의 최댓값. 주기적이고 방향이 있는 무늬(빗금)가 날카로운 봉우리로 나타난다.
- chroma: Y 대신 R − G로 계산한 hf. 색 번짐을 본다. 흑백 사진은 정의되지 않아 뺐다.
- 생성 프레임은 목표 69세 이하의 모든 프레임(양방향, 이미지당 10프레임)이다. 실제 기준은 val 주 평가 집합의 실제 얼굴 1,766장이다.

| 집단 | n | hf 중앙값 / p95 | peak 중앙값 / p95 | chroma 중앙값 / p95 | 실제 p99 초과 비율: hf / peak / chroma |
|---|---|---|---|---|---|
| 실제 val 주 평가 집합 | 1,766 | 0.0026 / 0.0144 | 55.3 / 142.3 | 0.0052 / 0.0130 | 0.010 / 0.010 / 0.011 |
| 실제 표본 입력 | 287 | 0.0028 / 0.0147 | 54.9 / 136.0 | 0.0054 / 0.0126 | 0.017 / 0.010 / 0.007 |
| v1 16k | 2,870 | 0.0103 / 0.0373 | 477.9 / 1,661 | 0.0483 / 0.1161 | 0.101 / **0.919** / 0.821 |
| w3 28k | 2,870 | 0.0195 / 0.0681 | 1,238 / 2,811 | 0.0485 / 0.1243 | 0.336 / **1.000** / 0.825 |
| w10 28k | 2,870 | 0.0343 / 0.0751 | 2,725 / 6,524 | 0.0764 / 0.1398 | 0.806 / **1.000** / 0.983 |

(실제 p99: hf 0.0242, peak 224.6, chroma 0.0290)

- 인종별 peak 초과 비율: v1 16k 0.892~0.931, w3 28k 0.998~1.000, w10 28k 1.000. 다섯 인종 모두 n ≥ 360이다. 값은 `eval/results/artifact_check/report.txt`에 있다.
- peak 중앙값은 가중치를 올릴수록 커진다(478 → 1,238 → 2,725). 기획 담당자의 눈 확인(빗금이 가중치 10에서 가장 심함)과 같은 순서다.

관문 제안 **G6 아티팩트 (Claude 제안, 미승인)**:
- 지표: peak.
- 기준값: 실제 val 주 평가 집합 얼굴의 p99(224.6)로 고정한다. 모델과 무관한 값이고, 관문 3이 impostor p99(7-6-2)를 쓰는 방식과 같다.
- 판정: 학습 범위 프레임(목표 ≤ 69) 가운데 기준값을 넘는 비율이 전체와 각 인종에서 **5% 이하**. 인종별 판정은 최소 표본 규칙(n ≥ 10)을 따른다.
- 근거:
  1. 세 지표 가운데 peak가 실제와 생성을 가장 크게 가른다. v1 16k에서도 92%가 넘는다. 이 관문이 있었다면 v1 16k는 걸러졌다.
  2. 실제 얼굴은 정의상 1%가 넘는다. 5%는 관문 1, 2의 허용치와 같다.
  3. hf는 v1에서 10%만 넘어 덜 민감하다. chroma는 흑백 사진에서 정의되지 않는다. 그래서 둘은 보고만 하자고 제안한다.
- 한계:
  - peak는 주기적인 무늬만 잡는다. 얼룩이나 흐림 같은 비주기 아티팩트는 잡지 못한다. 그래서 10-23-3의 사람 라벨이 함께 필요하다.
  - 기준값은 이 전처리(128px, 휘도, Hann 창, 대역 0.1~0.5)에 묶여 있다. 전처리를 바꾸면 다시 계산해야 한다.
  - 실제 기준 집합에 이번 표본 287장이 포함되어 있다.

#### 10-23-3. 사람 확인에 아티팩트 라벨 추가 (제안, 미승인)

- 나이 라벨과 따로, 항목마다 두 번째 질문 "보이는 아티팩트"를 묻는다.
- 라벨: `none`, `minor`(가까이 봐야 보임), `obvious`(빗금, 색 번짐, 반복 무늬, 깨짐), `unsure`.
- 두 질문은 한 화면에서 각각 답하게 한다. 단축키는 나이 1~5, 아티팩트 6~9로 나눈다(구현은 승인 뒤에 한다).
- 실제 대조 항목에도 같은 질문을 한다. 이렇게 하면 판정자가 실제 사진(JPEG 압축 등)을 `obvious`로 보는 기준 비율을 함께 잴 수 있다.
- 기준 제안: 생성 항목 50개 중 `obvious`가 2개 이하(4%)여야 한다. 넘으면 나이 판정과 관계없이 그 체크포인트를 배포 후보에서 뺀다. 표본이 50개라 이 기준은 거칠다. G6이 자동 기준을, 사람 라벨이 G6이 못 잡는 비주기 아티팩트를 맡는다.
- 가리는 정보는 10-8과 같다.

#### 10-23-4. 다음 실행 제안을 위한 메모: PatchGAN 판별기가 빗금을 막지 못한 가능한 이유 (결정하지 않음, 모두 추정)

1. **손실 균형.** 적대 가중치는 1이고, 나이 가중치는 1/3/10, 복원은 10이다. 나이 가중치가 커질수록 회귀 모델 쪽 기울기가 판별기 쪽 기울기를 압도할 수 있다. peak가 가중치에 따라 커진 것과 맞는다.
2. **판별기 정규화가 겹침.** spectral norm과 R1(γ 10)을 함께 쓴다. 둘 다 판별기의 립시츠 상수를 제한한다. 그래서 진폭이 작은 고주파 차이에 덜 민감할 수 있다. 논문 원래 설정과 비교한 확인은 미확보다.
3. **판별기의 BatchNorm.** 진짜와 가짜를 따로 넣어(`D(real)`, `D(fake)`) 배치 통계가 따로 계산된다. 한 배치의 가짜가 모두 같은 빗금을 가지면, 그 공통 성분이 정규화로 상당 부분 지워질 수 있다.
4. **판별기 구조.** 첫 층이 4×4 stride 2 합성곱이다. 나이퀴스트 근처의 주기 무늬가 다운샘플링에서 접혀(aliasing) 구별하기 어려워질 수 있다.
5. **복원 손실이 늙힌 출력에 걸리지 않음.** 픽셀 L1은 원본 나이 복원(`G(x, a_src)`)에만 걸린다. 늙힌 출력의 빗금은 복원 손실이 벌주지 않는다. 늙힌 출력에 걸리는 지각 손실이나 신원 손실도 없다.
6. **적대적 예제 성격.** CNN 회귀 모델은 진폭이 작은 고주파 무늬에 민감하다. 10-23-1에서 blur와 downup이 생성 프레임의 회귀 값을 크게 바꾼 것과 맞는다. 그래서 생성기가 회귀 모델을 속이는 가장 싼 방법이 이런 무늬일 수 있다.
7. **생성기 업샘플링.** 생성기는 nearest 업샘플 뒤에 합성곱을 둔다. 전치 합성곱보다 체커보드 무늬가 덜 생기는 방식으로 알려져 있다. 무늬가 가중치에 따라 커지므로 구조보다 나이 손실 쪽이 원인일 가능성이 있다. 다만 v1(가중치 1)에도 무늬가 있으므로 구조의 영향도 배제할 수 없다.

### 10-24. 결정: 회귀 모델 재학습, G6 승인, 아티팩트 라벨 승인 (2026-12-07, 기획 담당자, 재학습 전 고정)

1. **10-23-1의 판정은 "현재 회귀 모델에서는 지지되지 않음"으로 둔다.** blur와 downup은 빗금의 이점을 없앤다. 그러나 현재 회귀 모델은 blur 뒤 실제 얼굴도 2~3년 어리게 읽으므로, 잔 질감에 기대고 있다. 그래서 학습 손실용 회귀 모델을 blur와 downup 증강으로 다시 학습하고, GAN 학습 전에 새 회귀 모델로 10-23-1 확인을 반복한다.
2. **G6 승인.**
   - 판정: 학습 범위 프레임(목표 ≤ 69) 가운데 peak가 실제 얼굴 p99(224.6)를 넘는 비율이 전체와 각 인종에서 5% 이하여야 한다. 인종별 판정은 n ≥ 10일 때만 한다.
   - hf와 chroma는 보고만 한다.
   - 한계(기록):
     - peak는 주기적인 무늬만 잡는다. 얼룩이나 흐림 같은 비주기 아티팩트는 사람 라벨이 맡는다.
     - 기준값 224.6은 10-23-2의 전처리(128px, 휘도, Hann 창, 대역 0.1~0.5, 고리 중앙값 정규화)에 묶여 있다. 전처리를 바꾸면 실제 얼굴로 다시 계산하고 새로 기록한다.
     - 기준 집합(val 주 평가 집합 1,766장)에 선택 표본이 포함되어 있다.
     - 실제 얼굴도 정의상 약 1%가 기준을 넘는다.
     - chroma는 흑백 사진에서 정의되지 않는다.
3. **사람 확인 아티팩트 라벨 승인 (10-23-3 그대로).** `none`, `minor`, `obvious`, `unsure`를 나이 라벨과 따로 묻고, 실제 대조 항목에도 묻는다. 생성 항목 50개 중 `obvious`가 2개 이하가 아니면 나이 판정과 관계없이 배포 후보에서 뺀다. 구현은 다음 사람 확인 전에 한다.
4. 다음 GAN 실행 제안은 아래 10-24-2의 확인이 끝난 뒤에 한다.

#### 10-24-1. 회귀 모델 재학습 설정 (학습 전 고정)

- 9-2, 9-3과 같다: ResNet-18, ImageNet 초기화, L1, Adam 1e-4, 배치 64, 시드 0, 최대 30에폭, 인내 5에폭, 좌우 반전 0.5, train(중복 제외 14,642장)으로 학습, val 주 평가 집합(증강 없음)으로 조기 종료, 로컬 MPS. test는 쓰지 않는다.
- 추가 증강(train에만): 좌우 반전 뒤에 이미지마다 그대로, blur, downup 가운데 하나를 각각 1/3 확률로 고른다(별도 생성기, 시드 + 2). blur와 downup 설정은 10-23-1과 같고, 학습과 확인이 `ml/age_regressor.py`의 같은 함수(`blur`, `downup`)를 쓴다.
- 명령: `caffeinate -i nice .venv/bin/python ml/age_regressor.py --aug blur-downup --out-dir ml/outputs/age_regressor_aug`. 기존 `ml/outputs/age_regressor/best.pt`(`41ae21e8…c388`)는 바꾸지 않는다. `ml/hrfae_train.py`의 고정 해시도 지금은 바꾸지 않는다(GAN 실행 제안에서 다룬다).
- 수용 기준과 불합격 처리는 9-5 그대로다. 전체 MAE 6.0년을 넘으면 채택하지 않고 보고한 뒤 멈춘다. 연령대 편향 5.0년을 넘는 연령대는 기록하고 채택한다. 결과를 본 뒤 하이퍼파라미터를 바꿔 다시 학습하지 않는다.
- 2에폭 축소판으로 저장과 다시 불러오기를 먼저 확인한다(출력은 해석하지 않는다).

#### 10-24-2. 새 회귀 모델로 10-23-1 반복 (규칙 학습 전 고정)

- 명령: `caffeinate -i nice .venv/bin/python eval/artifact_check.py --regressor ml/outputs/age_regressor_aug/best.pt --out eval/results/artifact_check_aug`. 표본, 세 모델의 프레임, 변환 설정, MiVOLO 값(10-22 `frames.csv`)은 10-23-1과 같다.
- **판정 규칙:** 학습에 쓴 변환(blur, downup) 각각에서, 실제 입력 얼굴(같은 287장)의 회귀 모델 중앙값 변화(변환 후 − 변환 전)가 레이블 20~60대의 **모든 연령대에서 절댓값 1.0년 이하**면 PASS다.
- 함께 보고만 하는 것(판정에 쓰지 않음):
  - 10-23-1의 결합 규칙(세 모델에서 당김 + 실제 얼굴 1.0년) 결과
  - shift와 jpeg
  - 새 회귀 모델로 본 생성 프레임의 회귀 − MiVOLO 차이(변환 전과 후)
- 축소판 수용에서 전체 MAE 기준을 넘어 채택되지 않으면 이 확인은 하지 않는다. FAIL이면 보고하고 멈춘다.

#### 10-24-3. 재학습 결과와 10-23-1 반복 결과 (2026-12-07, val만, test 미사용)

실행과 출처:
- 학습: `caffeinate -i nice .venv/bin/python ml/age_regressor.py --aug blur-downup --out-dir ml/outputs/age_regressor_aug`, 로컬 MPS.
- 학습은 코드를 커밋하기 전에 시작했다. 그래서 체크포인트의 `commit` 값은 `None`이다. 실행에 쓴 `ml/age_regressor.py`(`6e5dc40a…6806`)와 `eval/artifact_check.py`(`960cb789…d7ae`)는 이후 커밋 `bb5ac40`, `bddc9e3`의 파일과 SHA-256이 같다.
- 버전: Python 3.12.10, torch 2.15.0, torchvision 0.29.2.
- 2에폭 축소판으로 저장, 다시 불러오기, 채점을 먼저 확인했다. 축소판의 출력은 해석하지 않았다. `--regressor` 경로는 축소판 체크포인트와 30장으로 미리 확인했다.

수용 판정 (9-5, val 주 평가 집합):
- 14에폭에서 조기 종료했다. 가장 좋은 체크포인트는 9에폭이고, 저장 시 MAE는 5.186이다. 에폭당 129~158초, 전체 약 33분이었다.
- 체크포인트: `ml/outputs/age_regressor_aug/best.pt` (SHA-256 `f0402a0d…9671`, 커밋하지 않음). 로그는 `train.log`, 예측은 `val_main_predictions.csv`.
- **전체 MAE 5.19 (≤ 6.0, PASS) → 채택.** 연령대 편향은 아래와 같다.

| 연령대 | 20대 | 30대 | 40대 | 50대 | 60대 | 70대 | 80대 |
|---|---|---|---|---|---|---|---|
| 편향 | +1.86 | −2.01 | −4.23 | −3.00 | −3.13 | −6.98 F | −9.55 F |

- 기존 9-6 모델과 비교하면, 전체 MAE는 5.24에서 5.19로, 전체 편향은 −0.28에서 −1.36으로 바뀌었다.
- 70대와 80대는 편향 기준을 넘어 기록한다(9-5 처리 그대로).
- 인종별 MAE / 편향:
  - White 5.82 / −1.22
  - Black 5.27 / −2.06
  - Asian 4.00 / −1.51
  - Indian 4.64 / −1.32
  - Others 4.58 / +0.32
- Asian 칸: 30대 −2.71(n 52), 40대 −6.56(n 16), 50대 −7.34(n 11), 60대 이상은 n < 10이다. 이 칸 편향은 판정 대상이 아니고 보고만 한다.

10-23-1 반복 (`eval/artifact_check.py --regressor ml/outputs/age_regressor_aug/best.pt --out eval/results/artifact_check_aug`):

실제 입력 얼굴(287장), 회귀 모델 중앙값 변화(변환 후 − 변환 전, 년), 괄호는 9-6 회귀 모델(10-23-1):

| 연령대 | n | blur | downup | shift (보고만) | jpeg (보고만) |
|---|---|---|---|---|---|
| 20대 | 50 | +0.15 (−0.22) | +0.09 (−0.36) | −0.32 | +0.08 |
| 30대 | 50 | +0.08 (−1.24) | −0.43 (−1.74) | −1.00 | −1.07 |
| 40대 | 50 | **+1.46** (−2.24) | **+1.47** (−3.31) | −1.97 | +0.03 |
| 50대 | 45 | **+1.93** (−1.15) | **+2.78** (−1.22) | −0.16 | +0.63 |
| 60대 | 40 | +0.00 (−2.34) | −0.55 (−3.30) | −1.39 | −0.63 |

**판정 (10-24-2 규칙): FAIL.** blur는 40대(+1.46)와 50대(+1.93)에서, downup은 40대(+1.47)와 50대(+2.78)에서 1.0년을 넘는다. 규칙에 따라 보고하고 멈춘다. 결과를 본 뒤 규칙과 하이퍼파라미터를 바꾸지 않았다.

보고만 하는 값:
- 10-23-1 결합 규칙: 네 변환 모두 "지지되지 않음"이다. 당기는 모델 수는 blur 1/3, downup 2/3, shift 1/3, jpeg 2/3이다.
- 새 회귀 모델로 본 생성 프레임의 회귀 − MiVOLO 차이(변환 없음, 60대): w1 16k +10.1(9-6 모델 +11.6), w3 28k +6.8(+7.4), w10 28k +13.5(+16.0). 30대와 40대에서는 음수인 칸이 생겼다(w10 28k 30대 −6.8). 이 프레임들은 9-6 회귀 모델을 상대로 학습된 생성기의 출력이다.
- 2부(스펙트럼 지표)는 회귀 모델과 무관하며, 10-23-2와 같은 값이 나왔다.

관찰 (해석 보류):
- 실제 얼굴에서 변환에 따른 변화의 방향이 바뀌었다. 9-6 모델은 모든 연령대에서 어리게 읽었는데(−0.2 ~ −3.3), 새 모델은 40~50대에서 늙게 읽는다(+1.5 ~ +2.8). 최대 절댓값도 blur 2.34 → 1.93, downup 3.31 → 2.78로 줄었지만, 기준 1.0년 안에는 들지 않는다.
- 연령대당 n이 40~50장이라 중앙값 변화의 표본 흔들림을 따로 재지 않았다. 규칙은 고정된 대로 적용했다.
- 빗금이 있는 기존 생성 프레임에서는 새 회귀 모델도 50~60대를 MiVOLO보다 약 6~14년(+5.9 ~ +13.5) 늙게 읽는다.
- 결과 파일: `eval/results/artifact_check_aug/`(커밋하지 않음).

### 10-25. 10-24-2 통계의 표본 흔들림 (보고만, 판정 불변), 증강 회귀 모델 채택 결정 (2026-12-07, val만, test 미사용)

#### 10-25-1. 진단: 이미지별 짝 차이와 부트스트랩 구간

- 스크립트: `eval/transform_noise.py`(SHA-256 `9e461a84…f446`), 증강 회귀 모델 `f0402a0d…9671`, 같은 287장의 실제 얼굴.
- 방법: 연령대 안에서 이미지를 복원 추출로 다시 뽑는다(짝은 유지, 10,000회, 시드 0, 백분위 구간).
- 출력: `eval/results/artifact_check_aug/transform_noise.txt` (커밋하지 않음).
- 규칙 통계(중앙값 차이)는 10-24-3의 값을 그대로 재현한다.

| 변환 | 연령대 | n | 짝 차이 중앙값 [95% 구간] | 규칙 통계: 중앙값(후) − 중앙값(전) [95% 구간] |
|---|---|---|---|---|
| blur | 20대 | 50 | +0.22 [+0.10, +0.28] | +0.15 [−0.21, +0.78] |
| blur | 30대 | 50 | +0.44 [+0.18, +0.64] | +0.08 [−1.00, +0.77] |
| blur | 40대 | 50 | +0.42 [+0.04, +0.69] | +1.46 [−0.85, +2.10] |
| blur | 50대 | 45 | +0.46 [−0.29, +0.93] | +1.93 [−0.97, +2.23] |
| blur | 60대 | 40 | +0.02 [−0.94, +0.57] | +0.00 [−2.10, +1.33] |
| downup | 20대 | 50 | +0.27 [+0.10, +0.52] | +0.09 [−0.36, +0.91] |
| downup | 30대 | 50 | +0.68 [+0.19, +1.15] | −0.43 [−1.19, +1.17] |
| downup | 40대 | 50 | +0.77 [+0.15, +1.55] | +1.47 [−0.73, +2.52] |
| downup | 50대 | 45 | +0.99 [−0.00, +1.36] | +2.78 [−0.87, +4.06] |
| downup | 60대 | 40 | +0.06 [−1.08, +1.09] | −0.55 [−2.51, +1.49] |

- 짝 차이 중앙값은 모든 칸에서 1.0년 이하다(최대 +0.99). 95% 구간의 상한은 downup 30대 +1.15, 40대 +1.55, 50대 +1.36, 60대 +1.09로 1.0을 넘는다.
- 규칙 통계는 구간 폭이 약 1.0~4.9년이다. 40대와 50대의 구간은 0과 1.0을 모두 포함한다.
- **기록:** 10-24-2의 1.0년 규칙은 약 45장의 중앙값이 표본에 따라 얼마나 흔들리는지 확인하지 않고 정했다. 또 같은 이미지의 짝 차이가 아니라 두 집단 중앙값의 차이를 통계로 썼다. 그래서 규칙 통계 자체의 흔들림이 기준(1.0년)보다 크다. 이 진단은 10-24-2의 판정(FAIL)을 바꾸지 않는다.
- 앞으로 이런 규칙을 정할 때는 측정 전에 통계의 흔들림(부트스트랩 구간 등)을 먼저 확인한다. 이 문장은 Claude의 제안이고, 기획 담당자의 승인이 필요하다.

#### 10-25-2. 결정 (기획 담당자, 판정과 따로 기록)

- 10-24-2의 판정은 FAIL로 남는다.
- **FAIL에도 불구하고 증강 회귀 모델(`f0402a0d…9671`)로 진행한다.** 이유는 세 가지다.
  1. 남은 편향은 40대와 50대에서 최대 약 2~3년이다. 현재의 5~9년 덜 늙힘과 눈에 보이는 빗금보다 훨씬 작다.
  2. 회귀 모델은 학습 손실로만 쓴다.
  3. 최종 모델은 여전히 MiVOLO 기반 G5와 새 G6으로 판정한다.
- `ml/hrfae_train.py`의 고정 회귀 모델 해시는 다음 실행 제안(10-26)의 일부로만 바꾼다.

### 10-26. 다음 GAN 실행 제안 (v2) (2026-12-07, 학습 전, 승인 전)

10-24 결정 4와 10-25-2에 따른 제안이다. 학습하지 않았고, 코드도 아직 바꾸지 않았다.

#### 10-26-1. 바꾸는 것과 그대로 두는 것

| 항목 | v1, w3, w10 (10-12, 10-19) | v2 제안 | 이유 |
|---|---|---|---|
| 나이 손실 회귀 모델 | 9-6 (`41ae21e8…c388`) | 증강 회귀 모델 (`f0402a0d…9671`). 고정 해시와 경로를 바꾼다 | 10-25-2 결정 |
| 나이 손실 앞 변환 | 없음 | **생성 이미지마다 항상 blur 또는 downup 하나를 적용**(각 1/2, 단계별 시드 생성기). `ml/age_regressor.py`의 같은 `blur`, `downup` 함수를 쓴다. 두 변환 모두 미분 가능하다 | 10-23-1에서 두 변환이 빗금의 이점을 없앴다. 회귀 모델 학습처럼 "그대로"를 1/3 남기면 그 표본에서는 빗금으로 손실을 낮추는 길이 남는다. 증강 회귀 모델은 변환된 실제 얼굴을 짝 차이 기준 1.0년 안에서 읽는다(10-25-1). 이 선택("항상" 대 "1/3 그대로")은 확인이 필요하다 |
| 나이 손실 가중치 | 1, 3, 10 | **3.0** | 1은 빗금의 이점이 있어도 덜 늙혔다(G5 실패). 10은 G3 신원 중앙값을 0.69~0.76으로 낮췄다(10-21). 빗금으로 가는 길을 막으면 회귀 모델 신호가 실제 노화 쪽으로만 갈 것으로 보고(추정), 중간값으로 한 번 돌린다. 이 값은 측정 근거가 약하다 |
| 판별기 정규화 | 층 2~5에 BatchNorm | **BatchNorm 제거**(정규화 없음, spectral norm 유지) | 10-23-4 이유 3. 진짜와 가짜를 따로 넣으면 배치 통계가 따로 잡혀, 가짜 배치 전체에 공통인 빗금 성분이 정규화로 지워질 수 있다. InstanceNorm은 이미지마다 채널 분산을 지워 빗금 에너지도 지울 수 있어서 고르지 않았다. 진짜와 가짜를 한 배치로 합치는 방법은 R1(진짜만 기울기)과 섞여 구현이 복잡해진다 |
| spectral norm, R1 γ 10 | 사용 | 그대로 | 판별기 변경을 하나로 묶어, 판별기 쪽 결과를 BatchNorm 제거 하나에 돌릴 수 있게 한다(10-23-4 이유 2는 미룬다) |
| 판별기 첫 층 stride 2 | 그대로 | 그대로 | 10-23-4 이유 4는 미룬다. 아래 판별기 탐침이 판별기가 빗금을 보는지 알려 준다 |
| 나머지 | 시드 0, 배치 32, lr 1e-4, Adam (0.5, 0.999), 복원 10, 적대 1, 목표 20~69, 섞어 뽑기 0.5, 간격 25, 좌우 반전, 30,000스텝 상한, 2,000스텝마다 저장 | 그대로 | 바꾼 것만 비교되게 한다 |

- 묶어서 바꾸는 것은 세 가지다: 회귀 모델과 변환, 가중치 3.0, BatchNorm 제거. 한 번에 약 7시간이 들어서 묶는 것은 허용되었다. 대신 아래 지표로 각 변경이 작동했는지를 따로 본다.

#### 10-26-2. 각 변경이 작동하는지 보여 줄 지표

| 변경 | 지표 | 작동했다고 볼 모습 | 관문 / 보고 |
|---|---|---|---|
| 회귀 모델 + 변환 (악용 차단) | **악용 감시**: 생성 프레임(G5 프레임 집합)에서 학습에 쓴 회귀 모델 읽기 − MiVOLO 읽기, 연령대별. 변환 전과 후, 학습 회귀 모델과 9-6 회귀 모델을 모두 보고한다 | v1~w10의 +6 ~ +16년(10-22, 10-23-1)에서 실제 얼굴 수준(10-22 대조 −2.8 ~ +1.5년)으로 줄어든다 | 보고만 |
| BatchNorm 제거 (판별기가 빗금을 봄) | **판별기 탐침**: 후보마다 그 체크포인트의 판별기(평가 모드)로 같은 287장의 실제 얼굴과 v1 16k의 목표 65세 출력(빗금이 확인된 이미지, 10-22)을 점수 매겨 AUC를 낸다 | AUC가 1에 가깝다. 판별기가 빗금 이미지를 가짜로 구별한다. 같은 탐침을 v1, w3, w10 판별기에도 학습 전에 재서 기준값으로 둔다 | 보고만 |
| BatchNorm 제거 + 악용 차단 (빗금 없음) | **G6** peak 초과 비율과 peak 중앙값(실제 55, v1 478) | 초과 비율 ≤ 5% | **관문** |
| 가중치 3.0 (충분히 늙힘) | **G5** 연령대별 보정 차이, **G4** 기울기 비율 | \|차이\| ≤ 3.0, 기울기 비율 ≥ 0.5 | **관문** |
| 가중치 3.0 (신원 유지) | **G3** 인종별 신원 중앙값 | impostor p99를 넘는다. v1 수준(0.83~0.91)에 가깝다 | **관문** (수준은 보고만) |

해석 표 (결과를 본 뒤 원인을 고르기 위한 것. 미리 적어 둔다):
- G6 실패 + 탐침 AUC 낮음 → 판별기가 여전히 빗금을 보지 못한다. 다음 후보는 10-23-4 이유 2와 4다.
- G6 실패 + 탐침 AUC 높음 + 악용 감시 차이 큼 → 판별기는 보지만, 회귀 모델 쪽 기울기가 이긴다(이유 1).
- G6 실패 + 악용 감시 차이 작음 → 빗금이 나이 손실 말고 다른 곳(생성기 구조, 이유 7)에서 생긴다.
- G6 통과 + G5 실패(덜 늙힘) → 빗금은 막았지만 나이 신호가 약하다. 다음은 가중치나 10-19의 3안(재매핑)이다.

#### 10-26-3. 관문과 선택 규칙 (학습 전 고정 제안)

- 후보: 4,000스텝마다와 마지막(8개). 하나라도 FP32 ONNX 내보내기와 연산자 검사에 실패하면 그 후보는 평가하지 않는다. 예외 없음(10-6).
- 표본: 10-13과 같은 287장(시드 0, 셀당 최대 10장). 프로토콜을 측정 전에 고정하므로 다시 써도 된다(10-19). test는 최종 보고까지 쓰지 않는다.
- 관문:
  - G1 순위 실패 ≤ 5%
  - G2 미검출 ≤ 5%(전체, Asian)
  - G3 인종별 신원 중앙값 > impostor p99(7-6-2)
  - G4 자기 인종 20~69 기울기 비율 ≥ 0.5(10-15)
  - G5 30~60대 보정 \|차이\| ≤ 3.0(10-19)
  - **G6** peak 초과 비율 ≤ 5%(전체, 인종별, 10-24)
- 순위: G1~G6을 모두 통과한 후보 중 30~60대 \|보정 차이\|의 최댓값이 가장 작은 후보를 고른다. 0.25년 이내면 신원 중앙값이 높은 후보를 고른다(10-20). ρ는 쓰지 않는다.
- 선택된 후보는 전체 val 주 평가 집합으로 다시 잰다. **G5와 G6을 전체 집합에서도 통과해야 확정한다.** 못 넘으면 보고하고 멈춘다(다음 후보로 넘어가지 않는다).
- 사람 확인: 10-8 설계(목표 65세, 생성 50 + 실제 60대 대조 20)에 아티팩트 라벨(10-24 결정 3)을 더한다. 생성 항목의 `obvious`가 2개 이하가 아니면 배포 후보에서 뺀다. 나이 라벨은 10-17과 같은 방식으로 보고한다.
- 보고만: 악용 감시, 판별기 탐침, hf, chroma, Asian 보정(t ± 2, t ± 5).

#### 10-26-4. 승인 뒤에 할 구현 (지금은 하지 않음)

1. `ml/hrfae_train.py`:
   - `REGRESSOR`를 `ml/outputs/age_regressor_aug/best.pt`로, `REGRESSOR_SHA256`을 `f0402a0d6849a75e813f7f0c3f5d7f710890ddab950f57040a6d0a14fdba9671`로 바꾼다.
   - `--age-transform blur-downup`(나이 손실 앞, 항상 적용)과 `--d-no-bn`을 더한다. 기본값은 이전 동작을 유지해 v1~w10을 재현할 수 있게 둔다.
   - 실행 기록에 두 설정을 남긴다.
2. `ml/hrfae.py`: `Discriminator(bn=True)` 인자를 둔다. 기존 체크포인트를 계속 불러올 수 있게 기본값은 그대로 둔다.
3. `eval/select_checkpoint.py`: `hrfae_v2` 실행에 G5와 G6을 켠다. G6은 `eval/artifact_check.py`의 `metrics`를 쓰고, 후보 ONNX로 287장 × 목표 ≤ 69 프레임을 다시 만들어 계산한다. 악용 감시와 판별기 탐침은 보고 열로 넣는다.
4. 판별기 탐침의 기준값을 v1 16k, w3 28k, w10 28k의 판별기로 학습 전에 잰다(보고만).
5. Kaggle:
   - 증강 회귀 모델을 비공개 데이터셋의 새 파일로 올린다.
   - 노트북의 `COMMIT`과 회귀 모델 경로를 바꾼다. 해시 확인은 그대로 둔다.
   - 시간을 측정해 상한을 정한다. 변환 비용은 아직 측정하지 않았다.
6. 로컬 MPS 몇 스텝 축소판으로 저장, 이어 학습, 변환의 기울기 흐름, 해시 확인을 먼저 확인한다.

- GPU 할당량: v1 기준으로 약 7.1시간이다. 이번 주 남은 할당량은 확인하지 않았다(미확인).

### 10-27. 결정: 새 원칙, v2 승인 (2026-12-07, 기획 담당자)

1. **새 원칙 (승인):** 어떤 통계에 기준값을 정하기 전에, 그 통계의 표본 흔들림을 먼저 잰다. 같은 항목을 두 번 재는 경우에는 짝 통계를 우선한다.
2. **v2 승인 (10-26 그대로, 아래 선택 확정):**
   - 나이 손실 앞 변환: 생성 이미지마다 **항상** blur 또는 downup(각 1/2)을 적용한다. "그대로"인 몫은 두지 않는다. 회귀 모델은 이미 흐린 얼굴을 읽도록 학습되었다(짝 차이 1년 이내, 10-25-1). "그대로"인 몫이 있으면 빗금이 이득을 볼 여지가 남는다.
   - 나이 손실 가중치 **3.0**.
     - 근거: 이전 가중치 가운데 w3 28k의 보정 차이가 가장 작았다(같은 표본 최대 |차이| 4.84, 10-21). w10은 신원(G3 0.69~0.76)과 화질(눈 확인)을 해쳤다(10-21, 10-22).
     - **해석 규칙(미리 기록):** 악용 감시 값이 떨어졌는데도 덜 늙힘(G5 실패)이 남으면, 나이 신호 자체가 약한 것이다. 다음 단계는 더 높은 가중치다.
   - 판별기에서 **BatchNorm을 제거**한다. spectral norm과 R1은 유지한다.
3. 10-26-4의 구현 목록을 진행한다. 선택 스크립트가 이전 관문 값을 재현하는지 확인한다. Kaggle 실행 전에 멈춘다.

#### 10-27-1. 구현과 확인 (2026-12-07, Kaggle 실행 전)

구현 (커밋 전, SHA-256은 확인 당시 파일 기준):
- `ml/hrfae_train.py`(`c911098a…85c5`):
  - 고정 회귀 모델을 증강 모델로 바꿨다(경로 `ml/outputs/age_regressor_aug/best.pt`, `f0402a0d…9671`).
  - `--age-transform blur-downup`을 더했다. 나이 손실 앞에서 이미지마다 blur 또는 downup을 1/2 확률로 적용하고, 단계별 시드 생성기를 쓴다. 기본값 `none`일 때는 난수를 더 뽑지 않는다.
  - `--d-no-bn`을 더했다.
  - 9-6 회귀 모델은 `REGRESSOR_9_6` 상수로 남겼다. `eval/regressor_check.py`와 `eval/artifact_check.py`는 이 상수를 써서 예전 진단을 그대로 재현한다.
- `ml/hrfae.py`(`0e5fe5fb…1960`): `Discriminator(bn=True)` 인자를 더했다. 기본값은 이전과 같다.
- `eval/artifact_check.py`(`5bea5325…e58f`): 선택 스크립트가 쓰는 함수 세 개를 더했다.
  - `candidate_metrics`: G6(기준 224.6, 5%, 인종별 n ≥ 10), hf와 chroma 보고, 악용 감시(학습 회귀 모델의 변환 전·blur·downup, 9-6 회귀 모델 − MiVOLO, 연령대별)
  - `d_probe`: 판별기 탐침 AUC. 판별기는 평가 모드이고, 실제 287장과 v1 16k의 목표 65세 출력을 비교한다.
- `eval/select_checkpoint.py`(`675f4ab3…02ab`):
  - `--model hrfae_v2`를 더했다(체크포인트 `ml/outputs/hrfae_v2_kaggle/hrfae/`). G5와 G6이 켜지고, 순위는 10-20 규칙이다.
  - 선택된 후보는 전체 val에서 G5와 G6을 다시 재고, 하나라도 실패하면 보고하고 멈춘다. 다른 모델 설정은 그대로다.
- `ml/kaggle/hrfae_train.ipynb`:
  - 회귀 모델 해시를 새 값으로 바꿨다.
  - `AGE_TRANSFORM = "blur-downup"`, `D_NO_BN = True`를 두고 명령에 넘긴다. 실행 기록에도 남긴다.
  - `AGE_WEIGHT`(3.0)와 `COMMIT`은 여전히 직접 넣어야 한다.

확인:
- 이전 관문 값 재현:
  - w3 28k(287장): G1~G4 통과, 신원 0.834, G4 전체 0.654, Black 0.609. G5는 −3.19, −3.35, −3.59, −4.84로 10-21과 같다.
  - v1 30k(10-15 표본): G4 전체 0.681, Black 0.608로 10-16과 같다.
  - `--calibration-only` 16k 전체 val: −3.42, −5.40, −6.47, −8.67로 10-18과 같다.
- G6 재현 (10-23-2와 같음):
  - w3 28k: 전체 1.000, 인종별 0.998~1.000, peak 중앙값 1,237.9, hf 0.336, chroma 0.825
  - v1 16k(10-13 CSV): 전체 0.919, 인종별 0.892~0.931, peak 중앙값 477.9
  - 두 모델 모두 G6 FAIL이다.
- 악용 감시 재현: 9-6 회귀 모델 열은 10-23-1의 변환 전 차이와 같다(w3 28k: +1.7, +6.3, +7.6, +7.4). 학습 회귀 모델 열은 10-24-3과 같다(w3 28k: −5.1, +0.2, +5.9, +6.8).
- **판별기 탐침 기준값 (보고만):** v1 16k 0.517, w3 28k 0.830, w10 28k 0.523(모두 BatchNorm 판별기, 평가 모드). v1과 w10의 판별기는 빗금 이미지를 실제 얼굴과 거의 구별하지 못한다(0.5는 우연 수준).
- 로컬 MPS 축소판(`--age 3 --age-transform blur-downup --d-no-bn`, scratchpad):
  - 4스텝 뒤 이어 학습으로 6스텝까지 갔고, 저장과 이어 학습이 동작했다.
  - 체크포인트 인자에 세 설정이 남는다. 판별기에 BatchNorm 키가 없고 `Discriminator(bn=False)`로 그대로 불러진다.
  - 9-6 회귀 모델을 넘기면 해시 불일치로 멈춘다.
  - blur와 downup 모두 입력까지 기울기가 흐른다.
  - 축소판의 손실과 속도는 해석하지 않았다.
- 선택 스크립트의 `hrfae_v2` 전체 경로(내보내기 → 하네스 → G6)는 체크포인트가 없어 끝까지 돌려 보지 않았다. 각 함수는 위에서 따로 확인했다.

### 10-28. v2 실행과 선택 결과 (2026-12-08, val만, test 미사용)

실행 기록 (`ml/outputs/hrfae_v2_kaggle/hrfae/`, 커밋하지 않음):
- 커밋 `94d32ff505df3d9f1e72a1932ef4f4770377f414`. Save & Run All로 한 번 시작했다(기획 담당자 확인). 로그의 설정 줄은 한 번이고, 이어 학습은 없었다.
- 환경: Python 3.13.16, torch 2.15.0+cu132, torchvision 0.29.2+cu132, CUDA 13.2, cuDNN 92600, Tesla T4, numpy 2.5.5, Pillow 13.0.0. 고정 torch를 사용했다.
- 분할 CSV와 매니페스트 해시가 일치했다. train은 14,642장이다.
- 회귀 모델은 `f0402a0d…9671`이고, 로그에 "regressor sha256 ok"가 있다.
- `age_weight` 3.0, `age_transform` blur-downup, `d_no_bn` True. 실행 기록과 체크포인트 인자에 같은 값이 남아 있다.
- 시간 측정은 0.752초/스텝이었다. 본 학습 30,000스텝을 마쳤고, 로그 마지막 줄의 누적 평균은 0.7606초/스텝(약 6.3시간)이다.
- 체크포인트 15개의 해시가 모두 실행 기록과 일치한다. 로그에 error, traceback, nan, exception, killed, warning은 없다. 손실 값은 해석하지 않았다.
- 로컬 확인(30k): 고정 버전에서 `weights_only`로 불러졌고, G와 D(BatchNorm 없음)의 키가 일치한다. FP32 ONNX 내보내기와 연산자 검사를 통과했고, PyTorch 대비 최대 차이는 2.29e-05다.

선택 (`eval/select_checkpoint.py --model hrfae_v2 --out-name hrfae_v2_selection`):
- 실행 전에 `eval/select_checkpoint.py`, `eval/artifact_check.py`, `eval/harness.py`, `ml/export_onnx.py`, `ml/hrfae.py`, `ml/hrfae_train.py`가 커밋 `94d32ff`의 파일과 같음을 SHA-256으로 확인했다. 결과를 본 뒤 규칙을 바꾸지 않았다.
- 표본은 287장(시드 0)이다. 8개 후보 모두 내보내기와 연산자 검사를 통과했다.
- G1(0.000), G2(전체 ≤ 0.014, Asian ≤ 0.022), G3(인종별 신원 중앙값 최소 0.603)은 모든 후보가 통과했다.

| 후보 | 신원 | G4 전체 (최소 인종) | G5 30대 | 40대 | 50대 | 60대 | 최대 \|차이\| | G6 전체 | G6 인종별 (White / Black / Asian / Indian / Others) | peak 중앙값 | 탐침 AUC | 판정 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4k | 0.630 | 0.930 (Asian 0.795) | −0.54 | −0.50 | +3.11 F | +0.63 | 3.11 | 0.363 F | 0.280 / 0.410 / 0.306 / 0.388 / 0.503 | 187.1 | 0.539 | FAIL |
| 8k | 0.641 | 1.029 (0.916) | −0.70 | +2.28 | +6.11 F | +2.21 | 6.11 | 0.219 F | 0.176 / 0.220 / 0.184 / 0.261 / 0.294 | 145.8 | 0.582 | FAIL |
| 12k | 0.688 | 1.022 (0.942) | +0.43 | +3.53 F | +6.30 F | +2.47 | 6.30 | 0.164 F | 0.141 / 0.192 / 0.124 / 0.174 / 0.219 | 128.1 | 0.628 | FAIL |
| 16k | 0.698 | 1.016 (0.910) | +0.31 | +3.09 F | +5.10 F | +0.53 | 5.10 | 0.080 F | 0.063 / 0.095 / 0.067 / 0.086 / 0.103 | 92.4 | 0.633 | FAIL |
| 20k | 0.712 | 1.070 (0.973) | +0.20 | +4.14 F | +5.74 F | +1.59 | 5.74 | 0.061 F | 0.049 / 0.064 / 0.043 / 0.068 / 0.100 | 80.4 | 0.682 | FAIL |
| 24k | 0.718 | 1.036 (0.939) | −0.98 | +1.93 | +2.80 | −0.08 | 2.80 | 0.065 F | 0.043 / 0.066 / 0.037 / 0.091 / 0.117 | 87.1 | 0.701 | FAIL (G6) |
| 28k | 0.738 | 1.062 (0.953) | −2.24 | −0.20 | +2.52 | +0.29 | 2.52 | **0.045** | 0.046 / 0.048 / 0.024 / 0.039 / **0.086 F** | 79.8 | 0.726 | FAIL (G6 Others) |
| 30k | 0.748 | 0.996 (0.889) | +0.23 | +1.22 | +2.47 | −0.70 | 2.47 | 0.049 | 0.036 / **0.061 F** / 0.029 / 0.047 / **0.097 F** | 73.3 | 0.715 | FAIL (G6 Black, Others) |

(F: 기준 미달. G6 인종별 프레임 수: White 700, Black 610, Asian 630, Indian 570, Others 360으로 모두 n ≥ 10이라 판정 대상이다. 실제 얼굴의 peak 중앙값은 55.3이고, v1 16k는 477.9였다.)

- **선택 없음.** G5를 통과한 후보는 24k, 28k, 30k이고, 모두 G6에서 실패했다. 28k는 전체 0.045로 기준 안이지만 Others가 0.086이고, 30k는 Black 0.061과 Others 0.097이 기준을 넘는다. 예외가 없으므로(10-6) 멈췄다. 전체 val 재측정과 사람 확인 준비는 하지 않았다.
- hf 초과 비율은 모든 후보에서 0.000이다. chroma 초과 비율은 4k의 0.714에서 28k의 0.011까지 낮아진다(보고만).
- 악용 감시(학습 회귀 모델 변환 전 − MiVOLO, 30~60대): 4k는 −3.1 ~ +4.2이고, 8k~30k는 −2.6 ~ +3.4다. 9-6 회귀 모델 열은 −5.0 ~ +2.4다. v1~w10의 +6 ~ +16년(10-22, 10-23-1)보다 작다.
- 판별기 탐침 AUC는 0.539(4k)에서 0.726(28k)까지 단계에 따라 오른다. 기준값은 v1 16k 0.517, w3 28k 0.830, w10 28k 0.523이다.
- Asian 보정(보고만): t ± 2년 창의 30대는 −3.80 ~ +0.66이고, 40~60대는 n < 10이다. t ± 5년 창은 30대 −3.04 ~ +1.41, 40대 +3.13 ~ +5.78(1/2 프레임), 50대 +2.72 ~ +8.00(1/2 프레임)이고, 60대는 n < 10이다.
- 결과 파일: `eval/results/hrfae_v2_selection/`, `eval/results/hrfae_v2_kaggle_s0*_val_per_*.csv`, `ml/outputs/onnx/hrfae_v2_kaggle_s0*.onnx` (커밋하지 않음).

10-26-2 해석 표 적용 (미리 적은 표 그대로):
- 해당 행: **"G6 실패 + 악용 감시 차이 작음 → 빗금이 나이 손실 말고 다른 곳(생성기 구조, 이유 7)에서 생긴다."** 악용 감시 값은 실제 얼굴 대조(−2.8 ~ +1.5년)보다 약간 넓지만, 이전 실행보다 크게 작다.
- 탐침 AUC를 쓰는 두 행은 "낮음/높음"의 수치 경계가 표에 없다. 그래서 이 값으로 행을 고르지 않았고, 값만 보고한다(위).
- "G6 통과 + G5 실패" 행은 해당하지 않는다. 10-27의 해석 규칙("악용 감시 값이 떨어졌는데도 덜 늙힘이 남으면 더 높은 가중치")도 해당하지 않는다. G5를 통과한 후보가 있고, 50대에서는 차이가 양수(더 늙게 읽힘)인 후보가 많다.
- 관찰(해석 보류): G6 실패 폭이 이전 실행과 다르다. v1~w10의 초과 비율은 0.92~1.00이었고, v2의 후반 후보는 0.045~0.065다. 실패는 주로 Others(n 360)와 Black 칸에서 나온다. 신원 중앙값(0.63~0.75)은 G3를 넘지만 v1(0.83~0.91)보다 낮다.

눈 확인용 이미지 (기획 담당자, 라벨링 아님):
- `eval/results/v2_side_by_side/side_by_side_01.png`~`10.png`. 열 순서는 입력, v1 16k, v2 30k이고, 모두 목표 65세다. v2 30k는 보정 차이가 가장 작은 후보다(최대 |차이| 2.47).
- 입력은 10-22와 같은 10장(표본 중 20~39세, 인종마다 2장, 시드 0)이다. 원본 파일은 `side_by_side_key.csv`에 있다.

기획 담당자 눈 확인 (2026-12-08, `eval/results/v2_side_by_side/side_by_side_01.png`~`10.png`, v2 30k, 판정자 1명):
- 빗금이 사라지지 않았다. 더 굵어졌고, 색이 있는 대각선 줄무늬가 X자로 교차한다.
- 거의 모든 얼굴에 어두운 콧수염이 그려졌다. 여성 얼굴도 마찬가지다.

기획 담당자 해석 (**가설, 미검증**):
- 나이 손실 앞의 변환(blur, downup)이 잔 무늬를 지웠다. 그러자 생성기가 흐림을 거쳐도 남는 굵은 단서로 옮겨 갔다.
- G6은 0.1~0.5 대역만 재므로 더 굵은 줄무늬를 놓쳤다.
- 콧수염은 "나이 든 남성"을 나타내는 굵은 단서이고, MiVOLO도 속일 수 있다. 그래서 v2의 G5 통과와 작은 악용 감시 값은 믿지 않는다.
- 이 해석은 판정(선택 없음)을 바꾸지 않는다. 확인은 10-29의 진단으로 한다.

### 10-29. 진단: 낮은 대역 스펙트럼, 입술 위 가리기, 성별 일관성 (2026-12-08, val만, test 미사용, 판정 불변)

스크립트: `eval/v2_diagnostics.py`(SHA-256 `63e8a2e7…27f6`).
- 설정은 측정 전에 스크립트 docstring에 고정했고, 축소판(20장)으로 저장까지 먼저 확인했다.
- 표본은 10-13과 같은 287장이고, 목표 ≤ 69인 프레임을 쓴다.
- 결과: `eval/results/v2_diagnostics/report.txt` (커밋하지 않음).

#### 10-29-1. 대역을 낮은 주파수로 넓힌 스펙트럼 지표

정의(고정):
- peak: 0.10~0.50 대역. G6과 같은 지표다.
- peak_low: 0.03~0.10 대역.
- peak_ext: 0.03~0.50 대역.
- diag: 0.03~0.25 대역에서 두 대각 방향 ±10° 안의 파워 비율. 방향이 고른 무늬면 0.222다.

기준은 실제 val 주 평가 집합 1,766장이다. AUC는 "생성 프레임 값 > 실제 얼굴 값"일 확률이고, 0.5면 구별하지 못한다는 뜻이다.

| 집단 | peak AUC (p99 초과) | peak_low AUC (초과) | peak_ext AUC (초과) | diag AUC (초과) |
|---|---|---|---|---|
| 실제 | 0.500 (0.010) | 0.500 (0.010) | 0.500 (0.010) | 0.500 (0.010) |
| v1 16k | 0.996 (0.919) | 0.513 (0.013) | 0.996 (0.919) | 0.506 (0.016) |
| w3 28k | 0.999 (1.000) | 0.474 (0.005) | 0.999 (1.000) | 0.513 (0.015) |
| w10 28k | 1.000 (1.000) | 0.510 (0.005) | 1.000 (1.000) | 0.566 (0.050) |
| v2 4k | 0.939 (0.363) | 0.641 (0.071) | 0.940 (0.363) | 0.550 (0.121) |
| v2 8k | 0.896 (0.219) | 0.614 (0.067) | 0.897 (0.219) | 0.533 (0.090) |
| v2 12k | 0.852 (0.164) | 0.563 (0.035) | 0.852 (0.164) | 0.571 (0.083) |
| v2 16k | 0.765 (0.080) | 0.526 (0.023) | 0.764 (0.080) | 0.564 (0.064) |
| v2 20k | 0.707 (0.061) | 0.526 (0.021) | 0.706 (0.061) | 0.594 (0.090) |
| v2 24k | 0.731 (0.065) | 0.514 (0.024) | 0.730 (0.065) | 0.562 (0.066) |
| v2 28k | 0.696 (0.045) | 0.549 (0.040) | 0.697 (0.045) | 0.505 (0.036) |
| v2 30k | 0.657 (0.049) | 0.498 (0.016) | 0.656 (0.049) | 0.578 (0.068) |

- **넓힌 대역은 v2를 실제 얼굴과 가르지 못한다.** v2 30k 기준 peak_low AUC는 0.498, peak_ext는 0.656(peak 0.657과 거의 같음), diag는 0.578이다.
- 실제 얼굴의 p99를 넘는 비율도 낮다: peak_low 0.016, diag 0.068.
- peak_ext의 값은 대부분 0.1 이상 대역의 최댓값이 정한다. 그래서 peak와 거의 같다.
- 실제 얼굴은 낮은 대역에 원래 강한 구조(윤곽, 머리카락)가 있다. 그래서 이미지 전체의 고리 정규화 최댓값이나 방향 비율로는, 눈으로 보이는 굵은 X자 줄무늬를 이 표본에서 잡지 못한다.
- 기획 담당자의 가설 가운데 "G6이 굵은 줄무늬를 놓쳤다"는 부분과 맞는 결과다. 다만 이 지표들로는 그 줄무늬를 따로 측정하지 못했다.

#### 10-29-2. 성별 일관성: 하지 못함

- 지금 쓰는 MiVOLO 체크포인트(`model_only_age_imdb_4.29.pth.tar`)는 나이 전용이다(`eval/age_eval.py`가 `no_gender`를 확인한다). 그래서 성별 출력이 없다.
- 로컬 `ml/models/buffalo_l/`에도 성별 모델(`genderage.onnx`)이 없다. 검출 모델과 인식 모델만 있다.
- 성별 출력이 있는 모델을 새로 받아야 하므로 승인이 필요하다. 선택지는 이 절 끝에 적었다.

#### 10-29-3. 입술 위 가리기 (MiVOLO, 가린 값 − 안 가린 값, 년)

설정(고정):
- 영역: 정렬 템플릿의 평균 MediaPipe 랜드마크로 정한 128px 좌표다. 입술 위는 x 38~88, y 74~89다. 대조 영역은 같은 크기로 이마(y 3~18)와 턱(y 102~117)이다.
- 방법: 늙히는 방향 프레임(목표 ≤ 69)에서 해당 영역을 입력 이미지의 픽셀로 바꾼다.
- 통계: 연령대와 입력 성별(UTKFace 레이블)마다 짝 차이 중앙값과 부트스트랩 95% 구간(10,000회, 시드 0)을 낸다.

| 모델 | 성별 | 연령대 | 안 가린 값 | 입술 위 | 이마 | 턱 | n |
|---|---|---|---|---|---|---|---|
| v2 30k | 여성 | 30대 | 36.8 | +0.12 [−0.25, +0.62] | −0.54 | +0.21 | 86 |
| v2 30k | 여성 | 40대 | 45.5 | −0.92 [−1.54, −0.13] | −1.29 | −0.45 | 113 |
| v2 30k | 여성 | 50대 | 55.3 | −2.42 [−2.93, −1.93] | −1.45 | −0.76 | 128 |
| v2 30k | 여성 | 60대 | 60.4 | −2.49 [−2.95, −1.82] | −1.18 | −0.68 | 73 |
| v2 30k | 남성 | 30대 | 36.7 | −0.03 [−0.45, +0.42] | −0.05 | +0.04 | 93 |
| v2 30k | 남성 | 40대 | 46.7 | −1.00 [−1.38, −0.73] | −0.74 | −0.11 | 168 |
| v2 30k | 남성 | 50대 | 56.4 | −2.09 [−2.49, −1.43] | −0.62 | −0.40 | 247 |
| v2 30k | 남성 | 60대 | 61.0 | −1.89 [−2.46, −0.94] | −0.09 | −0.56 | 143 |
| v1 16k | 여성 | 50대 | 48.3 | −2.95 [−3.45, −2.58] | −1.66 | −0.82 | 128 |
| v1 16k | 여성 | 60대 | 55.3 | −3.65 [−4.84, −3.10] | −2.28 | −1.35 | 73 |
| v1 16k | 남성 | 50대 | 48.6 | −1.67 [−1.93, −1.35] | −0.86 | −0.32 | 247 |
| v1 16k | 남성 | 60대 | 55.1 | −2.17 [−2.94, −1.75] | −1.15 | −0.59 | 143 |

(v1 16k의 30대와 40대 값, 그리고 이마와 턱의 구간은 `report.txt`에 있다.)

- v2 30k에서 입술 위를 가리면, 50~60대 MiVOLO 값이 약 1.9~2.5년 낮아진다. 같은 크기의 이마(−0.1 ~ −1.5)나 턱(−0.4 ~ −0.8)을 가렸을 때보다 크다.
- 그러나 콧수염이 보고되지 않은 v1 16k에서도 입술 위를 가리면 비슷하거나 더 크게 낮아진다(여성 50대 −2.95, 60대 −3.65).
- v2에서 여성과 남성의 차이도 크지 않다(50대 −2.42 대 −2.09).
- 이 측정은 "MiVOLO의 v2 읽기가 v1보다 입술 위 영역에 더 기댄다"는 것을 보여 주지 않는다. "콧수염이 MiVOLO를 속인다"는 가설을 이 측정은 지지하지 않는다. 다만 반박한 것도 아니다.
- 한계:
  1. 영역은 이미지별 랜드마크가 아니라 평균 템플릿 좌표다.
  2. 붙여 넣은 경계가 남는다.
  3. 콧수염이 영역 밖(입꼬리 아래, 턱)으로 이어지면 덜 잡힌다.
  4. MiVOLO가 콧수염을 나이보다 성별 단서로 읽는다면, 나이 값의 변화로는 드러나지 않는다(10-29-2와 연결).
- 따라서 기획 담당자의 판단, 곧 v2의 G5 통과와 작은 악용 감시 값을 믿지 않는다는 판단은 이 진단으로 바뀌지 않는다. 눈으로 본 결함이 자동 지표에 잡히지 않는다는 사실이 다시 확인되었다.

#### 10-29-4. 제안: 눈 확인 없이는 통과로 치지 않는 규칙 (Claude 제안, 고르지 않음)

공통 원칙: G1~G6을 통과해도, 기획 담당자가 나란히 비교 이미지를 보고 통과로 기록하기 전에는 그 후보를 "통과"로 치지 않는다. 자동 지표가 v1의 빗금(G6 신설 전)과 v2의 줄무늬·콧수염을 모두 놓쳤다는 사실이 근거다.

| 안 | 내용 | 장점 | 단점 |
|---|---|---|---|
| A. 선택된 후보만 | G1~G6과 10-20 순위로 고른 후보 하나를, 전체 val 재측정 전에 눈으로 확인한다. 실패하면 보고하고 멈춘다 | 일이 적다. 전체 val(약 3시간)을 아낄 수 있다 | 순위에서 밀린 후보의 결함은 보지 않는다. 눈 확인에서 떨어지면 다음 후보로 넘어갈지를 따로 정해야 한다(지금 규칙으로는 멈춤) |
| B. 관문을 통과한 모든 후보 | G1~G6을 통과한 후보 전부를 눈으로 확인하고, 통과한 후보만 순위에 넣는다 | 순위가 눈 확인을 통과한 후보 사이에서만 정해진다 | 통과 후보가 많으면 일이 늘어난다(후보당 이미지 10장) |
| C. 모든 후보, 관문과 무관 | 8개 후보 모두를 보고, 관문 결과와 함께 기록한다 | 단계에 따라 결함이 어떻게 바뀌는지 기록이 남는다. 다음 실행을 설계할 정보가 된다 | 일이 가장 많다. 관문을 통과하지 못한 후보를 보는 것은 판정과 무관하다 |
| D. 학습 중 확인 | 위 셋 가운데 하나에 더해, 중간 체크포인트(예: 8k, 16k)의 이미지를 학습 도중에 본다 | 결함이 일찍 보이면 할당량을 아낄 수 있다 | Kaggle 실행 중에 출력을 꺼내는 절차가 필요하다. 이 결과로 실행을 멈추는 규칙도 따로 정해야 한다 |

어느 안을 고르든 정해야 할 세부:
- 이미지 세트: 10-22의 10장(인종마다 2장)을 고정할지, 목표를 65세 하나로 둘지 여러 개(45, 65)로 둘지.
- 판정 기준을 적은 확인표: 빗금·줄무늬, 색 번짐, 성별에 맞지 않는 특징(여성의 콧수염 등), 신원 유지, 노화 단서.
- 후보 이름을 가리고 순서를 섞을지.
- 판정자는 1명이라는 한계를 기록한다.
- 10-24 결정 3의 사람 확인(아티팩트 라벨, `obvious` ≤ 2/50)과의 관계: 눈 확인은 빠른 선별이고, 사람 확인은 정식 측정이다.

#### 10-29-5. 사실감을 높일 선택지 (다음 실행 제안 아님, 고르지 않음)

| 선택지 | 내용 | 기대하는 효과 (추정) | 위험과 조건 |
|---|---|---|---|
| 판별기 용량과 다중 해상도 | 채널을 늘리거나, 128·64·32px에서 각각 판단하는 다중 해상도 PatchGAN을 쓴다 | 굵은 줄무늬처럼 큰 수용 영역이 필요한 결함과 전체 얼굴의 일관성(성별에 맞지 않는 콧수염)을 판별기가 볼 수 있다 | 학습 시간이 늘어난다(미측정). 판별기 탐침 AUC로 작동 여부를 본다 |
| 늙힌 출력에 신원 손실 | 늙힌 출력과 입력의 얼굴 임베딩이 가깝도록 한다 | 성별이나 신원을 바꾸는 단서(콧수염)를 억제한다 | 평가 모델(ArcFace)은 학습에 쓸 수 없다(4절 분리 규칙). 학습 손실용 얼굴 인식 모델이 따로 필요하고, 그 후보(FaceNet, VGGFace2)는 이용 조건이 미확보다. 노화 자체도 억제할 수 있다 |
| 늙힌 출력에 지각(perceptual) 손실 | 늙힌 출력과 입력의 VGG 같은 특징을 가깝게 한다 | 그려 넣은 무늬와 특징을 억제한다 | 노화에 필요한 변화도 억제한다. ImageNet 가중치 이용 조건은 미확인이고, 학습에만 쓴다(9-2와 같음) |
| 훨씬 작은 나이 손실 가중치 | 논문의 λ_class 0.1처럼 나이 손실의 비중을 크게 낮춘다 | 생성기가 회귀 모델을 속이려는 압력이 줄고, 적대 손실과 복원 손실이 화질을 지킨다 | 논문 식은 교차 엔트로피이고 우리는 L1/34.5라 값을 그대로 옮길 수 없다. v1(가중치 1)도 덜 늙혔으므로 노화가 더 약해질 수 있다 |
| 성별 일관성 확인 또는 손실 | 성별 모델로 늙히기 전후 성별을 비교한다(평가), 또는 손실로 쓴다(학습) | 여성 얼굴의 콧수염을 직접 잡는다 | 성별 모델이 필요하다(10-29-2). 평가용과 학습용은 분리해야 한다 |

- 여러 선택지를 묶으면 원인을 가르기 어렵다. 각 선택지에 맞는 지표(판별기 탐침, 신원 중앙값, G5, 눈 확인)를 미리 적는 방식은 10-26-2와 같다.

#### 10-29-2의 선택지 (승인 필요)

- (a) MiVOLO의 성별 포함 체크포인트를 받는다. 얼굴만 쓰는 체크포인트가 있는지, 그 이용 조건은 무엇인지 미확인이다.
- (b) insightface `buffalo_l` 묶음의 `genderage.onnx`를 받는다. ArcFace와 같은 묶음이고 같은 조건(비상업)이며, 평가에만 쓴다.
- (c) 모델 없이, 사람 확인(10-24 결정 3)에 성별 질문을 더한다.

### 10-30. 결정: 눈 확인 관문, 성별 모델, 시간 제한 (2026-12-08, 기획 담당자)

1. **기록:** 이미지 전체에 대한 스펙트럼 지표는 굵은 줄무늬를 잡지 못한다(10-29-1). 그래서 **눈 확인을 보조 단계가 아닌 정식 관문으로 둔다.**
2. **성별 일관성:**
   - (b) buffalo_l의 `genderage.onnx`를 평가에만 쓴다. ArcFace 때처럼 공식 구현과의 일치 확인을 거친다(10-30-1).
   - (c) 사람 확인에 성별 질문을 더한다.
3. **눈 확인 규칙: 10-29-4의 C안.**
   - 모든 후보를 기획 담당자가 고정된 나란히 비교 세트로 확인한다. 후보 이름은 가린다.
   - 이 확인을 거치기 전에는 어떤 후보도 통과로 치지 않는다.
   - 학습 중에도 체크포인트마다 나란히 비교 격자를 저장해, 출력이 어디서 나빠지는지 볼 수 있게 한다.
4. **시간 제한 (지금 기록):** v3가 이 처음부터 학습하는 GAN 방식의 마지막 시도다. v3가 눈 확인에서 떨어지면, 다음 단계는 더 단순하고 통제 가능한 방법을 평가하는 것이다. 예: 랜드마크로 정렬한 나이 원형(age prototype), 질감 전이(texture transfer).
5. v3 제안(학습 없음): 더 강한 판별기(다중 해상도 또는 더 큰 용량)와 훨씬 작은 나이 손실 가중치. 나이 손실 앞 변환과 증강 회귀 모델은 유지하고, 신원 손실은 넣지 않는다. 값과 근거, 변경별 지표, G1~G6과 눈 관문을 학습 전에 고정한다. 순서는 2를 먼저 하고 일치 결과를 보고한 뒤 v3를 제안한다.

#### 10-30-1. genderage 일치 확인 기준 (2026-12-08, Claude 제안, 첫 실행 전 고정)

- 모델 파일: `buffalo_l.zip`을 다시 받았다(SHA-256 `80ffe37d…ca2f`, 4-7-1과 같음). 그 안의 `genderage.onnx`(SHA-256 `4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb`)를 `ml/models/buffalo_l/`에 둔다(커밋 제외). 비상업 연구용 조건이며, 평가에만 쓰고 배포하지 않는다.
- 공식 경로(insightface 2.1 `Attribute.get`, 소스는 `insightface-2.1-py3-none-any.whl`(`dcd58ee7…e399`)에서 읽었다):
  1. 검출 상자의 중심과 크기로 96px을 자른다. 배율은 96 / (상자 긴 변 × 1.5)이고 회전은 없으며, 테두리는 0으로 채운다.
  2. BGR을 RGB로 바꾼다. 평균 0, 표준편차 1을 쓴다. 정규화는 그래프 첫 노드인 `_minusscalar0`, `_mulscalar0`가 한다.
  3. 출력 3개 중 앞의 두 값의 argmax가 성별이다(0 = 여성, 1 = 남성). 세 번째 값 × 100을 반올림한 것이 나이다.
- 구현: `eval/arcface.py`에 onnxruntime만 쓰는 `gender_age()`를 더한다. 검출은 기존 경로(첫 얼굴)를 그대로 쓴다.
- 일치 확인: `eval/genderage_parity.py`. ArcFace(4-7-2)와 같은 세 단계다. 프로젝트 밖 임시 가상환경에 insightface 2.1을 설치하고, `FaceAnalysis(allowed_modules=['detection', 'genderage'])`를 쓴다. 공식 `Attribute.get`이 내는 원 출력은 세션 출력을 기록해 얻는다.
- 표본:
  - 4-7-2와 같은 실제 val 얼굴 30장(시드 20)
  - 같은 30장을 v2 30k로 목표 65세로 만든 출력 30장(생성 이미지가 실제 사용처이므로)
  - 합계 60장
- 합격 기준(모두 만족):
  - 모든 이미지에서 얼굴 검출 여부가 같다.
  - 검출 상자 좌표의 최대 차이 ≤ 0.01px.
  - genderage 원 출력 3개의 최대 차이 ≤ 1e-4.
  - 검출된 모든 이미지에서 성별 판정이 같다.
- 보고만: 정수 나이가 일치하는 비율. 반올림 경계에서 아주 작은 차이로 갈릴 수 있어 기준에서 뺐다.
- 근거: 같은 ONNX 파일과 같은 onnxruntime을 쓴다. 남는 차이는 변환 행렬 계산(skimage 대 numpy)과 OpenCV 빌드 차이뿐이어야 한다.

#### 10-30-2. genderage 일치 확인 결과 (2026-12-08, 기준 그대로 판정)

판정: **FAIL** (10-30-1 기준 그대로).

| 항목 | 기준 | 1차 실행 | 2차 실행 (우리 구현 수정 뒤) |
|---|---|---|---|
| 검출 여부 일치 (60장) | 모두 같음 | 같음 (60/60) | 같음 (60/60) |
| 상자 좌표 최대 차이 | ≤ 0.01px | 0.000015px | 0.000015px |
| genderage 원 출력 최대 차이 | ≤ 1e-4 | 3.07e-03 **F** | 1.54e-03 **F** |
| 성별 판정 일치 | 모두 같음 | 같음 | 같음 |
| 정수 나이 일치 (보고만) | | 1.000 | 1.000 |

- 공식 경로 환경(프로젝트 밖 임시 가상환경): insightface 2.1(휠 `dcd58ee7…e399`), onnxruntime 1.22.0, OpenCV 5.1.0(opencv-python 5.1.0.95), numpy 2.5.5, scikit-image 0.26.0. 프로젝트 환경은 opencv-contrib-python 5.1.0.95다. 두 환경에서 같은 입력의 자른 이미지, blob, 원 출력이 모두 같음을 확인했으므로(차이 0), 이 빌드 차이는 원인이 아니다.
- **원인 1 (고침):** 공식 `Attribute.get`은 검출 상자를 float32 그대로 계산한다(폭, 중심, 배율, 이동). 우리 구현은 float64로 바꿔 계산해 변환 행렬이 아주 조금 달랐고, warpAffine의 하위 픽셀 반올림이 갈렸다. `eval/arcface.py`를 float32 계산으로 고쳤다. 그 결과 상자가 같은 6장은 원 출력 차이가 0이 되었다.
- **원인 2 (남음):** 공식 insightface 2.1의 SCRFD는 검출 해상도마다 ONNX 그래프의 입출력 모양을 고정해 새 세션을 만든다(`_static_scrfd_model`). 같은 blob을 넣으면 이 세션의 출력은 우리(모양이 동적인 세션)와 최대 9.5e-07 다르다. 그 차이로 상자 좌표가 float32 기준 1~2 ULP(최대 0.000015px) 달라진다. 이 작은 차이가 96px 크롭의 픽셀 반올림을 바꿔, 54장 중 12장에서 원 출력이 1e-4를 넘는다(최대 1.54e-03). 우리 검출은 4-7에서 일치 기준(5점 ≤ 0.01px)을 통과한 그대로다.
- 성별 판정은 60장(실제 30, v2 생성 30) 모두에서 같고, 정수 나이도 모두 같다.
- **기록:** 1e-4 기준은 이미 받아들인 검출 허용치(0.01px) 안의 상자 차이가 genderage 출력을 얼마나 흔드는지 재지 않고 정했다. 10-27의 원칙(기준값 전에 흔들림 측정)을 이 기준에는 적용하지 않았다. 기준은 바꾸지 않았다.
- 선택지 (기획 담당자 결정 필요):
  - (가) 공식처럼 모양을 고정한 검출 세션을 우리 구현에도 만든다. ONNX 그래프의 입출력 차원을 고정하고, `onnx`는 이미 설치되어 있다. 모든 검출에 적용하면 ArcFace 결과도 약 1e-6 수준에서 달라져, 이전 신원 수치를 비트 단위로는 재현하지 못한다. `gender_age()`에만 적용하면 ArcFace는 그대로다. 그 뒤 일치 확인을 다시 한다.
  - (나) 결과를 그대로 기록하고, 성별 판정 일치(60/60)를 근거로 평가에 쓴다. 기준 미달은 기록으로 남긴다.
  - (다) 성별 일관성은 사람 확인의 성별 질문(10-30 결정 2-c)만으로 본다.
- 파일:
  - `eval/arcface.py`: `gender_age()`, float32 계산
  - `eval/genderage_parity.py`
  - `eval/genderage_parity_result.txt`: 2차 실행 결과. 1차 결과는 위 표에만 남겼다.
  - 입력과 출력(`eval/results/genderage_parity/`)은 커밋하지 않는다.

### 10-31. v3 제안 (2026-12-08, 학습 전, 승인 전)

10-30 결정 4에 따라 **v3는 처음부터 학습하는 GAN 방식의 마지막 시도다.** v3가 눈 관문에서 떨어지면, 다음은 더 단순하고 통제 가능한 방법(랜드마크로 정렬한 나이 원형, 질감 전이)의 평가다.

#### 10-31-1. 바꾸는 것과 유지하는 것

| 항목 | v2 (10-27) | v3 제안 | 근거 |
|---|---|---|---|
| 판별기 | PatchGAN 1개(128px), BatchNorm 없음, spectral norm, R1 γ 10 | **두 해상도 PatchGAN**: v2와 같은 구조의 판별기 2개. 하나는 128px, 하나는 평균 풀링으로 줄인 64px를 본다. 적대 손실은 두 판별기의 평균이고, R1(γ 10)은 판별기마다 진짜 입력에 건다. 판별기 매개변수는 2,796,001 × 2 | v2 판별기의 이론상 수용 영역은 142px로, 이미 128px 이미지 전체를 덮는다. 그래서 다중 해상도의 근거는 "보이는 범위"가 아니다. 64px 판별기는 잔 질감이 줄어든 입력에서 굵은 구조(줄무늬, 콧수염 같은 그려 넣은 특징, 얼굴 전체의 일관성)를 판단하게 된다는 점이 근거다(pix2pixHD의 다중 해상도 판별기 근거와 같은 방향, 추정). 32px 판별기는 지금 구조로는 출력이 0×0이 되어 넣지 않는다. 채널을 늘리는 방법은 매개변수가 크게 늘고 무엇을 고치는지 덜 분명해서 고르지 않았다 |
| 나이 손실 가중치 | 3.0 | **0.3** | 10배 낮춘다. 논문의 λ_class 0.1(교차 엔트로피)을 그대로 옮길 수는 없으므로 "훨씬 작게"를 한 자릿수 차이로 해석했다. v2(3.0)는 G4 기울기 비율이 약 1.0으로 실제 얼굴 수준까지 늙혔지만, 그려 넣은 특징이 함께 생겼다. 악용이 막힌 상태에서는 가중치 1당 노화 효과가 v1보다 크다(v1 1.0의 G4 0.68, v2 3.0의 G4 약 1.0). 그래서 0.3에서도 노화가 남을 가능성이 있다(추정). 덜 늙히면 G5에서 떨어진다 |
| 나이 손실 앞 변환 | blur/downup, 항상 | 유지 | 10-30 결정 5 |
| 회귀 모델 | 증강 (`f0402a0d…`) | 유지 | 10-30 결정 5 |
| 신원 손실 | 없음 | 없음 | 10-30 결정 5 |
| 나머지 | 10-26-1 표 | 유지 | 바꾼 것만 비교되게 한다 |

- 시간: 64px 판별기는 128px 판별기 연산의 약 1/4이다. 스텝 시간은 v2(0.76초)보다 약 10~25% 늘 것으로 본다(추정, 미측정). 노트북의 500스텝 시간 측정으로 상한이 정해지고, 8시간 예산 안에서 30,000스텝이 들어갈 것으로 본다.
- 학습 중 격자: 2,000스텝 체크포인트마다 고정 입력 10장을 저장한다. 열은 입력, 목표 45, 목표 65다. 입력은 **train**에서 고정 시드로 인종마다 2장(20~39세)을 고른다. val을 학습 중에 보지 않게 하려는 것이다. 이 격자는 보는 용도이고, 학습을 멈추거나 고르는 데 쓰지 않는다.

#### 10-31-2. 변경별로 작동 여부를 보여 줄 지표

| 변경 | 지표 | 작동했다고 볼 모습 | 관문 / 보고 |
|---|---|---|---|
| 두 해상도 판별기 | 판별기 탐침 AUC(128px 판별기와 64px 판별기 각각) | v2(0.54~0.73)보다 높다 | 보고만 |
| 두 해상도 판별기 + 작은 가중치 | **눈 관문**: 줄무늬·빗금, 색 번짐, 그려 넣은 특징(여성의 콧수염 등)이 없다 | 기획 담당자 판정 통과 | **관문** |
| 같은 둘 | G6 | ≤ 5% | **관문** |
| 작은 가중치 | 성별 뒤집힘 비율: 늙히기 전후 genderage 성별, 여성·남성 입력 따로. 10-30-2의 선택에 따라 사용 여부가 정해진다 | v2보다 낮다 | 보고만 |
| 작은 가중치 | G5 보정, G4 기울기 비율 | 덜 늙히지 않는다 | **관문** |
| 작은 가중치 | 악용 감시 | 실제 얼굴 수준 | 보고만 |
| 둘 다 | G3 신원 | v2(0.60~0.75)보다 높거나 같다 | 관문(수준은 보고만) |

해석 표 (미리 기록):
- 눈 관문 실패 + 탐침 AUC가 v2보다 높지 않음 → 판별기 변경이 작동하지 않았다.
- 눈 관문 실패 + 탐침 AUC가 v2보다 높음 → 판별기는 결함을 보지만 생성기를 막지 못했다.
- 눈 관문 통과 + G5 실패(덜 늙힘) → 사실감은 얻었지만 나이 신호가 약하다.
- 어느 경우든 v3가 눈 관문을 통과하지 못하면 10-30 결정 4의 시간 제한에 따라 이 방식은 끝낸다. 가중치를 다시 조정하는 실행은 하지 않는다.
- "탐침 AUC가 v2보다 높음"의 경계는 v2의 같은 단계 값이다. 10-26-2처럼 경계 없이 남기지 않는다.

#### 10-31-3. 관문과 선택 규칙 (학습 전 고정 제안)

- 후보: 4,000스텝마다와 마지막(8개). 내보내기와 연산자 검사 실패 후보는 평가하지 않는다. 예외 없음.
- 표본: 287장(시드 0). test는 최종 보고까지 쓰지 않는다.
- 자동 관문: G1~G6(10-26-3과 같음).
- **눈 관문(10-30 결정 3, C안):**
  - 대상: 8개 후보 전부. 관문 통과 여부와 무관하다.
  - 고정 세트: 10-22의 입력 10장(val 표본 중 20~39세, 인종마다 2장, 시드 0). 각 이미지는 입력과 목표 45, 65의 출력이다.
  - 가리기: 후보 이름을 가리고 순서를 시드로 섞는다. 판정이 끝난 뒤에 대응표를 연다.
  - 판정: 기획 담당자가 후보마다 통과 또는 실패와 이유를 적는다. 확인표는 줄무늬·빗금, 색 번짐, 성별이나 나이에 맞지 않게 그려 넣은 특징, 신원 유지, 노화 단서다. 판정자는 1명이다.
- 통과 조건: G1~G6 **그리고** 눈 관문.
- 순위: 통과 후보 가운데 10-20 규칙(30~60대 보정 차이 최댓값이 가장 작은 후보, 0.25년 이내면 신원 중앙값이 높은 후보).
- 선택된 후보는 전체 val에서 G5와 G6을 다시 재고, 실패하면 보고하고 멈춘다.
- 사람 확인(65세): 나이 라벨, 아티팩트 라벨(`obvious` ≤ 2/50), 성별 질문(10-30 결정 2-c). 성별 질문의 판정 기준은 사람 확인 준비 때 따로 정한다(미정).

#### 10-31-4. 승인 뒤 구현 목록 (지금은 하지 않음)

1. `ml/hrfae.py`: 두 해상도 판별기(`MultiScaleDiscriminator`, 기존 판별기 2개와 64px 평균 풀링).
2. `ml/hrfae_train.py`:
   - `--d-scales 2`를 더한다(기본값 1이면 이전 동작).
   - R1을 판별기마다 건다.
   - 체크포인트마다 train 고정 10장의 격자 PNG를 저장한다.
   - 실행 기록에 이 설정들을 남긴다.
3. `ml/kaggle/hrfae_train.ipynb`: `AGE_WEIGHT = 0.3`, `D_SCALES = 2`. 격자 PNG도 출력에 포함한다.
4. `eval/select_checkpoint.py`: `hrfae_v3`. 선택을 두 단계로 나눈다.
   - 1단계: G1~G6을 계산하고, 가린 눈 확인 세트와 판정 양식을 만든다.
   - 2단계: 기획 담당자의 판정 파일을 읽어 순위를 매기고 전체 val을 잰다.
   - 판별기 탐침은 두 해상도를 따로 보고한다.
5. 로컬 MPS 축소판과 선택 흐름 전체 확인(v2 때와 같음).

### 10-32. 결정: genderage 사용, v3 승인, ArcFace 경로 확인, 눈 관문 통과 규칙 제안 (2026-12-08)

ArcFace 경로 확인 (커밋 전, 기획 담당자 요청):
- float32 상자 계산은 새로 넣은 `gender_age()` 안에만 있다. ArcFace 신원 경로(`detect`, `align`, `embed`)는 바뀌지 않았다. diff는 추가된 줄뿐이다.
- 커밋 `870144c`의 `eval/arcface.py`와 바꾼 파일로 같은 60장(4-7 일치 표본 30장 + v2 생성 30장)을 돌렸다. `embed()`의 임베딩, 5점, 검출 점수가 비트 단위로 같다.
- ArcFace 일치 확인(`eval/arcface_parity.py --ours`, `--compare`)을 다시 돌렸다. 결과는 PASS이고, `eval/arcface_parity_result.txt`는 바뀌지 않았다.
- 따라서 이전 G3 신원 값과 impostor 기준선은 같은 코드로 재현된다. impostor 기준선 자체는 다시 돌리지 않았다(같은 함수의 출력이 비트 단위로 같음을 확인한 것으로 대신했다).

결정 (기획 담당자):
1. **genderage: 10-30-2의 (나).** 기록 문구: "원 출력 일치 확인 FAIL, 그래도 사용".
   - 이유: 쓰는 것은 성별 이진 판정뿐이고, 60/60 같았다. 1e-4 원 출력 기준은 0.01px 상자 허용치에서 오는 흔들림을 재지 않고 정했다.
   - **성별 판정만 쓰고, 원 점수는 쓰지 않는다.** 사람 확인의 성별 질문도 유지한다.
2. **v3 승인 (10-31 그대로):** 두 해상도 판별기(128, 64), 나이 손실 가중치 0.3, 같은 변환과 증강 회귀 모델, 신원 손실 없음, 학습 중 train 이미지 격자.
   - **v3는 나이의 세기보다 사실감을 우선한다. 보이는 아티팩트보다 깨끗한 덜 늙힘을 낫게 본다.**
3. 눈 관문 통과 규칙을 학습 전에 글로 제안한다(아래 10-32-1).

#### 10-32-1. 눈 관문 통과 규칙 (Claude 제안, **승인 2026-12-08, v3 학습 전**, 결과를 보기 전에 고정)

**승인 (기획 담당자, 2026-12-08, v3 학습 전):** 제안 그대로 승인한다. Q1은 10장 중 1장 이하, Q2는 0장, Q3는 7장 이상, Q4는 9장 이상이며, 네 조건을 모두 만족해야 통과한다.
- **Q2는 일부러 엄격하게 둔다.** 여성 얼굴의 콧수염 같은 그려 넣은 특징은 드물더라도 제품에서 받아들일 수 없다. 후보가 8개이므로, 드문 결함이 있는 모델에서도 통과하는 후보가 나올 수 있다. 그래서 후보 하나하나에는 엄격한 기준을 적용한다.


세트와 방식:
- 후보마다 고정 입력 10장(10-22의 10장)을 쓴다. 각 행은 입력, 목표 45, 목표 65다.
- 후보 이름은 가리고, 후보 순서는 시드로 섞는다.
- 기획 담당자가 이미지마다 아래 네 질문에 답한다.

| 질문 | 답 | 통과에 필요한 수 (10장 중) |
|---|---|---|
| Q1. 줄무늬, 빗금, 반복 무늬, 색 번짐이 보이는가 (45 또는 65 출력) | 예 / 아니오 | **"예"가 1장 이하** |
| Q2. 그 사람에게 맞지 않게 그려 넣은 특징이 있는가 (예: 여성의 콧수염, 갑자기 생긴 수염이나 안경, 다른 색의 머리) | 예 / 아니오 | **"예"가 0장** |
| Q3. 65 출력이 입력보다 나이 들어 보이는가 | 예 / 아니오 / 모름 | **"예"가 7장 이상** ("모름"은 "예"로 세지 않음) |
| Q4. 45와 65 출력이 입력과 같은 사람으로 보이는가 | 예 / 아니오 / 모름 | **"예"가 9장 이상** ("모름"은 "예"로 세지 않음) |

- 후보는 네 조건을 **모두** 만족해야 눈 관문을 통과한다.
- Q1과 Q2는 "모름" 없이 예/아니오로만 답한다. 판단이 서지 않으면 "예"로 답한다(아티팩트 쪽에 보수적, 10-32 결정 2의 우선순위).
- 표본 흔들림 (10-27 원칙. 각 이미지가 서로 독립이고 판정자의 실제 비율이 일정하다고 가정한 이항 계산):
  - Q1 (≤ 1/10): 실제 아티팩트 비율이 5%면 통과 확률 0.91, 10%면 0.74, 20%면 0.38, 30%면 0.15다.
  - Q2 (0/10): 실제 비율이 2%면 0.82, 5%면 0.60, 10%면 0.35, 20%면 0.11이다. 가장 엄격한 조건이다. v2처럼 "거의 모든 얼굴"에 생기는 결함은 사실상 확실히 걸러진다. 드문 결함(5%)이 있는 후보도 40% 확률로 떨어진다.
  - Q3 (≥ 7/10): 실제 "늙어 보임" 비율이 90%면 통과 확률 0.99, 80%면 0.88, 70%면 0.65, 50%면 0.17이다.
  - Q4 (≥ 9/10): 실제 비율이 99%면 1.00, 95%면 0.91, 90%면 0.74, 80%면 0.38이다.
- 근거:
  - 10장은 거친 표본이다. 그래서 아티팩트 조건(Q1, Q2)은 엄격하게, 나이 조건(Q3)은 상대적으로 느슨하게 둔다. 10-32 결정 2에 따라 깨끗한 덜 늙힘을 낫게 보기 때문이다.
  - 나이의 정밀도는 G5(MiVOLO 보정)가 맡는다.
  - Q4는 G3(ArcFace)이 놓치는 눈으로 보이는 신원 변화(예: 성별이 바뀐 듯한 얼굴)를 잡는다.
- 판정 파일: 1단계 선택이 후보마다 가린 이미지와 판정 양식 `visual_verdicts.csv`를 만든다. 열은 `code`, `image`, `q1_artifact`, `q2_painted`, `q3_older`, `q4_same`, `note`이고, 값은 `y`, `n`, `u`다. 비어 있는 칸이 있으면 2단계가 멈춘다.
- 대응표(`code`와 단계)는 판정 파일과 따로 저장하고, 2단계가 판정을 읽은 뒤에 보고서에 연다.

#### 10-32-2. v3 구현과 확인 (2026-12-08, Kaggle 실행 전, 커밋 전 파일 기준)

구현:
- `ml/hrfae.py`(`dcfd7670…`): `MultiScaleDiscriminator`를 더했다. v2와 같은 BatchNorm 없는 PatchGAN 2개이고, 두 번째는 2×2 평균 풀링한 64px 입력을 본다. 매개변수는 5,592,002개다.
- `ml/hrfae_train.py`(`0682a277…`):
  - `--d-scales 2`를 더했다. LSGAN 항과 R1(판별기마다 진짜 입력)을 해상도에 걸쳐 평균한다. `--d-no-bn` 없이 쓰면 멈춘다.
  - 체크포인트마다 `grid_XXXXXX.png`를 저장한다. train 고정 10장(20~39세, 인종마다 2장, 시드 0)으로, 열은 입력·45·65다. 보는 용도이고 아무것도 이 파일을 읽지 않는다.
- `eval/artifact_check.py`(`8f3a2ccf…`):
  - `d_probe`가 두 해상도 판별기에서 해상도별 AUC를 낸다.
  - `visual_inputs`, `visual_sheet`(10-22의 10장, 입력·45·65, 글자 없음)를 더했다.
- `eval/select_checkpoint.py`(`a1d8832c…`): `hrfae_v3`(G5, G6, 눈 관문 켬)를 더하고, 선택을 두 단계로 나눴다.
  - 1단계: G1~G6을 계산한다. 그다음 가린 이미지(`visual/c<n>.png`, 순서는 시드 0으로 섞음), 빈 `visual/visual_verdicts.csv`, 따로 둔 대응표(`visual_key/visual_key.csv`), `stage1_state.json`을 만들고 멈춘다.
  - 2단계(`--visual-verdicts`): 10-32-1 규칙을 적용하고, 대응표를 보고서에 연 뒤, 10-20 순위와 전체 val G5·G6을 진행한다. 판정 파일이 비었거나 형식이 틀리면 멈춘다.
- `ml/kaggle/hrfae_train.ipynb`: `D_SCALES = 2`를 넣고 명령에 넘긴다. `AGE_WEIGHT`(0.3)와 `COMMIT`은 직접 넣는다. 실행 기록에 `d_scales`와 격자 파일 목록을 남긴다.
- `eval/arcface.py`: `gender_age()`만 추가했다. 신원 경로는 바뀌지 않았다(10-32 위 확인).

확인 (출력값은 해석하지 않음):
- 단일 해상도 재현: 커밋 `870144c`의 `ml/` 코드와 새 코드를 v2 설정(`--age 3 --age-transform blur-downup --d-no-bn`)으로 CPU에서 2스텝(배치 4) 돌렸다. G, D, 두 옵티마이저 상태가 비트 단위로 같다. 따라서 `--d-scales 1`은 v2를 그대로 재현한다.
- v3 MPS 축소판(`--age 0.3 --age-transform blur-downup --d-no-bn --d-scales 2`):
  - 4스텝 뒤 이어 학습으로 6스텝까지 갔다.
  - 체크포인트 인자에 `d_scales` 2가 남고, 판별기가 `MultiScaleDiscriminator`로 그대로 불러진다.
  - 격자 PNG(384×1280)가 체크포인트마다 저장된다.
  - `--d-no-bn` 없이 `--d-scales 2`를 쓰면 멈춘다.
- 두 단계 선택 흐름: 축소판 6스텝 체크포인트, 셀당 1장 표본으로 돌렸다. 확인용 실행에서는 자동 관문 통과를 강제했다.
  - 1단계: 내보내기, 하네스, G1~G6, 악용 감시, 두 해상도 탐침, 가린 이미지, 양식, 대응표, 상태 파일이 오류 없이 만들어졌다.
  - 2단계: 빈 양식은 "incomplete or malformed"로 멈췄다. 흐름 확인용 합성 판정 파일(경계값 패턴, 사람 판정이 아님)로는 눈 관문 판정, 대응표 공개, 순위, 선택, 전체 val G5·G6까지 지나갔다.
- 규칙 경계(`visual_pass`):
  - Q1 "예" 1장 통과, 2장 실패
  - Q2 "예" 1장 실패
  - Q3 "예" 7장 통과, 6장 실패
  - Q4 "예" 9장 통과, 8장 실패
- 기존 값 재현: v2 30k의 G4 전체 0.996, G5 최대 2.47, 판별기 탐침 0.715가 10-28과 같다.
- 확인 출력은 모두 scratchpad에 두었다. 하네스가 고정 경로에 쓰는 `eval/results/smoke_v3_e2e_s000006_val_per_*.csv`는 `.gitignore` 대상이고 무시한다.

#### 10-32-3. 눈 관문 Q1 해석 명확화 (기획 담당자, 2026-12-09, v3 1단계 실행 중, 가린 이미지 판정 전)

- 명확화: 얼굴 구조를 따르지 않는 사선이나 교차하는 선은 Q1 "예"(줄무늬)로 센다. 서로 다른 얼굴에서 같은 방향과 같은 위치에 반복되는 선이면, 주름처럼 보여도 마찬가지다.
  - 실제 주름은 얼굴 구조를 따른다. 예: 팔자 주름, 눈가 주름, 이마의 가로 주름.
- 작성 경위 (투명하게 기록):
  - 이 명확화는 기획 담당자가 학습 중 격자(`grid_*.png`, train 10장)를 본 뒤에 적었다.
  - 격자의 65세 출력에 교차하는 사선이 보였다. 30k에서는 옅었고, 10k~20k 무렵에 가장 뚜렷했다.
  - v2에서 보인 콧수염과 색 번짐은 격자에서 보이지 않았다.
- 성격:
  - 이것은 Q1이 원래 잡으려던 결함(10-32-1의 "줄무늬, 빗금, 반복 무늬")이 무엇인지를 명확히 한 것이다.
  - 통과에 필요한 수(Q1 "예" 1장 이하, Q2 0장, Q3 7장 이상, Q4 9장 이상)와 다른 질문은 바꾸지 않는다.
  - 자동 관문 G1~G6과 1단계 실행도 바꾸지 않는다.
