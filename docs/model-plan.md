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
- 정렬본은 Dlib 기준으로 정렬되어 있다. 브라우저의 검출·정렬은 이 정렬 기준(얼굴 위치, 크기, 여백)에 맞춰야 학습 입력과 서비스 입력의 분포가 맞는다. 프론트엔드 담당과 협의가 필요하다.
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

| 용도 | 학습 손실 (제안) | 평가 (제안) |
|---|---|---|
| 나이 | DEX (IMDB-WIKI 사전학습) | MiVOLO |
| 신원 | FaceNet (facenet-pytorch, VGGFace2 가중치) | ArcFace (InsightFace) |

### 라이선스 조사 결과

| 모델 | 코드 | 가중치 | 근거 |
|---|---|---|---|
| DEX | 해당 없음 (Caffe 모델 배포) | 별도 라이선스 파일 없음. IMDB-WIKI가 학술 연구 전용이므로 가중치도 같은 조건으로 간주 | [IMDB-WIKI 프로젝트 페이지](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/) |
| FaceNet (facenet-pytorch) | MIT | MIT로 표시됨. 단, 학습 데이터 VGGFace2의 이용 조건은 미확보 | [PyPI](https://pypi.org/project/facenet-pytorch/2.5.3), [Hugging Face 카드](https://huggingface.co/py-feat/facenet) |
| ArcFace (InsightFace) | MIT | 비상업적 연구 전용 | [InsightFace model zoo](https://github.com/deepinsight/insightface/blob/e68b8b076fb11e9f75c87244d234385f0f318181/model_zoo/README.md) |
| MiVOLO | Apache-2.0 (저장소 LICENSE 파일, 2026-12-02 확인) | 체크포인트별 라이선스 표기 없음, 미확보. 학습 데이터는 체크포인트마다 IMDB-cleaned, UTKFace, Lagenda | [GitHub](https://github.com/WildChlamydia/MiVOLO), [논문](https://arxiv.org/abs/2307.04616v1) |

- 이 프로젝트는 비상업적이고 이 모델들을 배포하지 않으므로, 연구 전용 조건은 현재 용도와 맞는 것으로 보인다. 각 원 출처의 조건을 직접 확인한 뒤 확정한다.
- MiVOLO 코드는 Apache-2.0이다. README의 라이선스 링크는 404이고, 체크포인트 가중치의 별도 조건은 찾지 못했다.
- MiVOLO 가중치는 평가에만 쓰며, 제품이나 브라우저로 배포하지 않는다. 원 저장소(Google Drive) 체크포인트의 이용 조건은 미확인이다. Hugging Face의 `iitolstykh/mivolo_v2` 카드는 `cc-by-nc-4.0`으로 표기되어 있다(2026-12-02 확인).
- MiVOLO 의존성 (2026-12-02 확인, 설치 전):
  - 원 저장소 `requirements.txt`에 `ultralytics==8.1.0`(YOLO 검출기)이 있다. ultralytics는 AGPL-3.0으로 알려져 있으나 직접 확인하지 않았다. 설치하지 않는다.
  - `mivolo/structures.py`, `mivolo/model/mi_volo.py`(Predictor 경로)는 ultralytics를 import한다. 모델 정의(`mivolo/model/mivolo_model.py`, `create_timm_model.py`, `cross_bottleneck_attn.py`)는 torch와 timm만 import한다. 패키지 `__init__.py`는 비어 있다. 따라서 검출기 없이 모델 정의만 import해 정렬된 얼굴 크롭을 넣는 경로는 코드상 가능해 보인다. 실행 확인은 아직 하지 않았다.
  - timm은 `0.8.13.dev0`으로 고정되어 있다(PyPI에 존재).
- MiVOLO 체크포인트 중 UTKFace로 학습한 것은 평가에 쓸 수 없다.
- MiVOLO 평가 체크포인트는 Lagenda 학습본을 우선한다 (제안). 근거:
  - DEX(학습 손실)는 IMDB-WIKI로 학습했다.
  - IMDB-cleaned는 IMDB-WIKI를 정제해 만든 데이터라 DEX의 학습 데이터와 겹친다. 학습 손실과 평가 모델이 같은 데이터의 편향을 공유하게 된다.
  - Lagenda 벤치마크는 Open Images에서 뽑은 이미지를 크라우드소싱으로 라벨링했다. 학습셋(약 50만 장)은 논문상 "mostly from our production"으로 수집되었고 공개되지 않았다. IMDB-WIKI와 겹치지 않는다는 명시는 없다. 겹침 여부는 미확보이나, IMDB-cleaned보다 겹칠 가능성이 낮다.
  - Lagenda 체크포인트는 얼굴+몸 입력 모델이다. 얼굴만 넣을 때의 성능은 별도 확인이 필요하다 (미확인).
  - 근거: [MiVOLO 논문](https://arxiv.org/abs/2307.04616), [LAGENDA 페이지](https://wildchlamydia.github.io/lagenda/)
- VGGFace2: 공식 페이지(robots.ox.ac.uk)와 ox-vgg/vgg_face2 저장소에 라이선스나 이용 조건이 적혀 있지 않고, 다운로드도 중단되었다(2026-12-02 확인). 이용 조건은 미확보다.
- UTKFace의 나이 레이블은 DEX로 추정한 뒤 사람이 검수한 값이다(UTKFace 공식 페이지). 그래서 DEX를 평가에 쓰면 점수가 부풀려질 수 있다. 현재 계획처럼 DEX는 학습 손실에만 둔다.
- 평가 모델은 UTKFace로 학습되지 않은 것이어야 한다. 각 모델의 학습 데이터를 확정 전에 확인한다.

## 5. 결정 대기 목록

- [ ] 서비스 나이 범위 (연령대 분포와 연령대별 평가 후 결정, 현재 자리표시 20~69)
- [x] 학습 나이 범위 20~89세와 정규화 공식 (3절)
- [x] UTKFace 연령대별 표본 수 확인 (2절 표)
- [ ] MiVOLO 평가 체크포인트 확정 (Lagenda 우선 제안, 얼굴만 입력 시 성능 확인 필요)
- [ ] VGGFace2 데이터셋 이용 조건 확인 (공식 페이지에 조건 없음. 그대로 쓸지, 학습 손실 신원 모델을 바꿀지 결정)
- [ ] **학습 시작 전 필수: 정렬 일치도 검증.** 아직 하지 않았다(2026-12-02에 건너뜀). 브라우저 정렬 파이프라인(MediaPipe로 두 눈 검출 → 측정한 눈 템플릿으로 유사 변환, `docs/face-alignment-survey.md`)이 학습용 정렬본과 같은 결과를 내는지 확인한다. UTKFace in-the-wild 원본에서 고정 시드로 표본을 뽑아 이 파이프라인으로 정렬하고, 같은 파일의 정렬본 미러와 눈·코·입 위치 오차를 비교한다. 오차가 크면 학습 입력과 서비스 입력의 분포가 달라 결과 품질이 떨어진다. in-the-wild 원본이 필요하다.
