# 모델 계획 (초안)

상태: 초안. 표시된 항목은 팀 확인 전까지 확정이 아니다.

## 1. 제품 범위

| 단계 | 사용자 흐름 | 모델에 넘기는 값 |
|---|---|---|
| MVP | 사진 입력 → 30/40/50/60/70대 버튼 → 변환 결과 1장 | 버튼별 대표 나이 (35, 45, 55, 65, 75 제안) |
| 디벨롭 | 사진 입력 → 정수 나이 입력 → 변환 결과 | 입력한 정수 나이 |
| 선택 | 스킨케어 루틴 입력 → LLM 파싱 → 기댓값 반영 | 미정. 근거 자료 미확보, 별도 검토 필요 |

- 모델은 MVP부터 연속 나이 입력으로 학습한다. 버튼은 대표값을 넘길 뿐이므로 디벨롭 단계에서 모델을 다시 학습하지 않는다.
- 연속 타임랩스(CLAUDE.md 핵심 원칙 4)는 MVP에 포함하지 않는다. 모델 구조는 이를 지원하도록 유지한다.
- 스킨케어 단계에서 서버 LLM을 쓰면 텍스트가 외부로 나간다. 사진은 나가지 않지만 UI에 안내가 필요하고, 유료 API는 사용 전 승인이 필요하다.

## 2. 서비스 나이 범위

- 서비스 목표 나이: 30~79세 (제안)
- 학습 데이터 나이: 20~80세 (제안). 입력 사진 속 인물의 현재 나이가 30세 미만일 수 있으므로 범위를 넓게 잡는다.
- 확인 필요: UTKFace의 70대 이상 표본 수. 표본이 부족하면 상한을 조정한다. (미측정)

## 2-1. 데이터 출처

| 버전 | 출처 | 상태 |
|---|---|---|
| In-the-wild (part1~3) | [UTKFace 공식 페이지](https://susanqq.github.io/UTKFace) | 확보. 로컬 `data/utkface/`에 있음 |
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

## 3. 나이 정규화 공식

```
age_norm = (age - 20) / 60 * 2 - 1
```

- 20세 → -1, 50세 → 0, 80세 → 1
- 학습 범위 밖의 값은 [20, 80]으로 잘라 넣는다 (제안)
- 확정되면 CLAUDE.md의 모델 입출력 계약에도 반영한다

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
| MiVOLO | 미확보 | 미확보 | [GitHub](https://github.com/WildChlamydia/MiVOLO), [논문](https://arxiv.org/abs/2307.04616v1) |

- 이 프로젝트는 비상업적이고 이 모델들을 배포하지 않으므로, 연구 전용 조건은 현재 용도와 맞는 것으로 보인다. 각 원 출처의 조건을 직접 확인한 뒤 확정한다.
- MiVOLO의 라이선스는 저장소 README가 외부 페이지로 연결되어 있어 아직 확인하지 못했다. 확인 전까지 평가 나이 모델은 미확정이다.
- 평가 모델은 UTKFace로 학습되지 않은 것이어야 한다. 각 모델의 학습 데이터를 확정 전에 확인한다.

## 5. 결정 대기 목록

- [ ] 서비스 나이 범위 30~79세
- [ ] 학습 나이 범위 20~80세와 정규화 공식
- [ ] UTKFace 연령대별 표본 수 확인
- [ ] MiVOLO 라이선스 확인, 또는 대체 평가 나이 모델 선정
- [ ] VGGFace2 데이터셋 이용 조건 확인
- [ ] 버튼별 대표 나이값
