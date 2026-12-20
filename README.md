# MediaPipe 3D 관절 좌표 기반 태권도 동작 인식

한 사람이 시범하는 **앞차기, 얼굴막기, 돌려차기**를 분류합니다. MediaPipe Pose에서 프레임마다 33개 관절의 3D 좌표를 추출하고 PyTorch MLP로 분류합니다. 모델은 연속 30프레임을 한 구간으로 처리하며, 구간별 예측 점수를 평균 내어 영상당 한 동작을 출력합니다.

## 데이터 구성

각 동작에 번호 06의 새 시범 클립 한 편을 학습에 추가했습니다. 세 검증 영상과 세 독립 테스트 영상은 이전 실험과 동일합니다. 영상 단위로 분할한 뒤에 30프레임 구간을 15프레임 간격으로 생성합니다.

| 라벨 | 동작 | 학습 | 검증 | 독립 테스트 | 새 학습 영상 |
| --- | --- | ---: | ---: | ---: | --- |
| `front_kick` | 앞차기 | 5 | 1 | 1 | `yt_front_kick_06` |
| `high_block` | 얼굴막기 | 5 | 1 | 1 | `yt_high_block_06` |
| `roundhouse_kick` | 돌려차기 | 5 | 1 | 1 | `yt_roundhouse_kick_06` |
| **합계** | | **15** | **3** | **3** | **3** |

시드 43으로 정한 기존 검증 목록을 [고정 분할 파일](data/splits/validation.json)에 기록했습니다. 번호 06의 영상 세 편은 검증과 테스트에 들어가지 않습니다. 학습과 검증에는 유튜브 시범 및 제공된 시범 클립을 사용했고, 독립 테스트에는 직접 촬영한 영상 세 편을 사용했습니다.

| 동작 | 검증 | 독립 테스트 |
| --- | --- | --- |
| 앞차기 | `yt_front_kick_05` | `b_front_01` |
| 얼굴막기 | `yt_high_block_03` | `b_high_block_01` |
| 돌려차기 | `yt_roundhouse_kick_01` | `b_roundhouse_01` |

원본 영상과 제출용 MP4는 별도로 관리합니다. 재현에는 이 저장소의 [학습·검증 좌표](data/raw_keypoints/)와 [테스트 좌표](data/test_keypoints/)를 사용합니다. 각 `.npz`에 프레임 번호, 관절 번호, 미터 단위로 추정한 좌표, 가시성이 들어 있습니다. 각 영상의 출처와 역할은 [영상 출처표](data/video_sources.md) 및 [실험 기록](results/experiment_summary.json)에 있습니다.

## 재현 방법

명령은 저장소 루트에서 실행합니다. 저장된 좌표부터 **p1_2 → p2 → p3 → p4** 순서로 재현합니다. 측정 환경은 macOS Apple M3, Python 3.9.25, PyTorch 2.8.0 CPU입니다.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/p1_2_post_processing.py
CUDA_VISIBLE_DEVICES="" python scripts/run_final_experiment.py
```

원본 영상으로 좌표부터 추출할 때는 학습·검증 영상을 `data/raw_videos/<라벨>/`, 테스트 영상을 `data/test_videos/<라벨>/`에 두고 `python scripts/p1_create_raw_keypoints.py`를 먼저 실행합니다. 세로 영상은 회전 메타데이터를 반영해 읽습니다.

`run_final_experiment.py`는 p2 데이터 구성, p3 학습, p4 평가를 순서대로 실행합니다. 네 조건에 같은 분할을 적용하여 각각 52개 학습 구간과 12개 검증 구간을 만듭니다. 초기화·배치 섞기 시드는 42이며 CPU 스레드 하나로 30에폭을 학습합니다. 각 조건에서 검증 구간 기준 최고 정확도에 처음 도달한 시점의 가중치를 저장합니다. 네 조건의 영상 단위 검증 정답 수를 비교해 최종 모델을 선택하고, 동률이면 입력이 단순한 조건을 우선합니다.

## 실험 결과

모델 구조와 학습 설정을 고정하고, 입력 특징을 네 가지로 비교했습니다. 발목 이동은 골반 기준의 상대 위치를 몸통 길이로 정규화한 뒤, 이전 프레임의 값과의 차이로 계산했습니다.

| 입력 조건 | 프레임당 특징 | 최종 영상 단위 검증 | 저장 에폭 |
| --- | --- | ---: | ---: |
| **`baseline`** | 관절 위치 99개 | 3/3 (100.0%) | 12 |
| `camera-ankle` | 관절 위치와 카메라축 기준 발목 이동 6개 | 2/3 (66.7%) | 18 |
| `body-ankle` | 관절 위치와 준비 자세에서 정한 몸축 기준 발목 이동 6개 | 3/3 (100.0%) | 8 |
| `body-ankle-interpolated` | 몸축 기준 발목 이동과 짧은 저가시성 구간 보간 | 2/3 (66.7%) | 7 |

영상 단위 검증에서 `baseline`과 `body-ankle`이 3편을 모두 맞혔습니다. 사전에 정한 동률 기준에 따라 `baseline`을 최종 모델로 선택했습니다. 최종 독립 테스트는 **2/3 (66.7%)**입니다.

| 영상 | 실제 동작 | 예측 동작 | 예측 점수 |
| --- | --- | --- | ---: |
| `b_front_01` | 앞차기 | 돌려차기 | 43.5% |
| `b_high_block_01` | 얼굴막기 | 얼굴막기 | 79.8% |
| `b_roundhouse_01` | 돌려차기 | 돌려차기 | 63.5% |

앞차기 영상에서 돌려차기 점수가 43.5%, 앞차기 점수가 35.6%로 집계되어 돌려차기로 분류됐습니다. 이 사례는 독립 테스트 오분류 분석과 제출용 데모에 사용했습니다.

[검증 혼동행렬](results/validation/confusion_matrix.png) · [독립 테스트 정확도](results/accuracy.png) · [독립 테스트 혼동행렬](results/confusion_matrix.png) · [확률 및 구간별 실험 기록](results/experiment_summary.json) · [최종 체크포인트](checkpoints/best_mlp.pth)

### 학습 영상 확보 전후 비교

| 입력 조건 | 클래스당 학습 4편 실험 | 클래스당 학습 5편 실험 |
| --- | ---: | ---: |
| `baseline` | 1/3 (33.3%) | 3/3 (100.0%) |
| `camera-ankle` | 2/3 (66.7%) | 2/3 (66.7%) |
| `body-ankle` | 1/3 (33.3%) | 3/3 (100.0%) |
| `body-ankle-interpolated` | 1/3 (33.3%) | 2/3 (66.7%) |

학습 4편 단계의 최종 조건은 `camera-ankle`였고, 당시 독립 테스트는 3/3 (100.0%)였습니다. 위 표는 학습 영상을 추가하기 전후의 관측 결과입니다. 기존 실행과 고정 목록을 적용한 실행은 학습 목록 순서도 달랐습니다. 검증과 독립 테스트의 표본이 작으므로 다른 촬영 조건까지 같은 성능이 나온다고 해석하기 어렵습니다.

## 3D 골격 시연

좌표 후처리와 저장된 최종 가중치로 아래 명령을 하나씩 실행하고, 터미널에 표시된 로컬 Viser 주소를 브라우저에서 엽니다. 골격과 최종 모델의 영상 단위 예측 결과가 나옵니다. 각 시연을 마칠 때 터미널에서 `Ctrl+C`를 누릅니다.

```bash
python scripts/p4_predict.py --features baseline --demo data/processed/test/front_kick/b_front_01.npy
python scripts/p4_predict.py --features baseline --demo data/processed/test/high_block/b_high_block_01.npy
python scripts/p4_predict.py --features baseline --demo data/processed/test/roundhouse_kick/b_roundhouse_01.npy
```
