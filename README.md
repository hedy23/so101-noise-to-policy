# From Noise to Policy: SO-101 정책 가중치를 처음부터 만들기

**사전학습 모델 없이 무작위 초기값에서 시작해, Claude가 과제 설계·시연 수집·BC·DAgger·평가까지 직접 진행해 만든 RGB 전용 정책입니다. 처음 보는 장면 100개에서 100/100 성공했습니다.**

SO-ARM101 + R4 평행 그리퍼가 RGB 카메라 3대만 보고, 움직이는 장애물(셔틀)이 비킬 때를 기다렸다가 물건을 트레이에 내려놓습니다(MuJoCo 시뮬레이션). 가중치 1,430,648개 중 손으로 정한 값이나 다른 모델에서 가져온 값은 하나도 없습니다.

| 셔틀을 기다렸다가 내려놓기 | 다른 장면에서 다시 기다리기 | 트레이가 비어 있으면 바로 내려놓기 |
|---|---|---|
| ![](videos/rollout_seed950003_success_wait5.9s.gif) | ![](videos/rollout_seed950009_success_wait5.7s.gif) | ![](videos/rollout_seed950007_success_wait0.8s.gif) |

각 영상의 위쪽은 관찰용 전체 시점입니다. 아래 줄은 정책이 실제로 받는 96×56 RGB 입력 3개(left, right, wrist)입니다.

## 노이즈에서 정책까지

| 단계 | 한 일 | 성공률 |
|---|---|---|
| 0. 무작위 초기값 | 신경망 가중치 1,430,648개를 난수로 채움 | — |
| 1. 시연 수집 | 상태를 다 아는 전문가 스크립트가 480번 시연(29,530 장면) | — |
| 2. BC (모방학습) | 시연을 그대로 따라 하도록 14 epoch 학습 | 0/48 |
| 3. DAgger 1라운드 | 정책이 직접 움직이다 틀린 장면에 정답을 붙여 재학습 | 41/48 |
| 4. DAgger 2라운드 | 같은 방식, 정책이 더 많이 직접 운전 | 47/48 |
| 5. DAgger 3라운드 | 정책이 100% 직접 운전 | 48/48 |
| **최종 평가** | 학습에 한 번도 안 쓴 장면 100개 | **100/100, 충돌 0** |

노트북 CPU(GPU 없음)에서 처음부터 끝까지 약 5시간 걸렸습니다. 학습된 가중치는 여전히 노이즈처럼 보이지만, 그 안에 “셔틀이 비켰으면 내려놓는다”는 판단이 들어 있습니다. [가중치 모자이크](#코드-없이-눈으로-보기)에서 값 하나하나를 직접 볼 수 있습니다.

자세한 목표·방법·실험 과정·결과·한계는 [REPORT.md](REPORT.md)에 정리했습니다.

## 바탕 논문

이 작업은 아래 연구의 SO-ARM101 / MuJoCo 환경과 R4 그리퍼, 카메라 배치를 그대로 씁니다.

> **When a Robot Needs to Sense: Input Cost, Timing, and Encoding**
> Jinhyeong Lee, Dowon Kim, Sia Park, Seunghyeon Park, Donggeun Choi (공동 제1저자)
> [논문 PDF](https://jhyeong687.github.io/so101-sensing-cost/sensing-feedback/When-a-Robot-Needs-to-Sense.pdf) · [프로젝트 페이지](https://jhyeong687.github.io/so101-sensing-cost/) · [코드](https://github.com/jhyeong687/so101-sensing-cost)

**두 작업의 관계**
- **논문**: LLM 에이전트(Astra)가 RGB·깊이·촉각·열화상·소리 중 무엇을 언제 요청해야 하는지, 각 관측의 토큰·지연·비용을 따졌습니다. 그 결과 RGB 입력 하나가 호출당 약 420 토큰을 쓰고, 선택 관측의 대부분을 차지했습니다.
- **이 저장소**: 같은 로봇과 장면에서 반대 극단을 시험합니다. 매 0.1 s마다 외부 API를 부르지 않고, 로컬 CNN 정책이 RGB 3대만으로 동적 장애물 타이밍까지 판단합니다. 그래서 호출당 API 비용이 없고, 노트북 CPU에서 판단 하나에 수 ms가 걸립니다.

## 과제

1. 작업대 +y 쪽에 놓인 노란 캔(30×26×44 mm)을 집습니다. 위치와 회전은 무작위입니다.
2. y=0에 있는 흰 벽(높이 35–60 mm, 무작위) 위로 들어 넘깁니다.
3. 반대편 파란 트레이(위치 무작위)에 똑바로 세워 놓습니다.
4. **동적 장애물**: 빨간 셔틀이 트레이 위에 1.5–2.6 s 머물렀다가, 옆으로 빠져 2.0–2.6 s 대기하고, 다시 돌아옵니다. 방향, 속도, 위상은 무작위입니다. 셔틀이 빠질 때까지 위에서 기다렸다가 내려놓고, 셔틀이 돌아오기 전에 빠져야 합니다.
5. **성공 조건**: 셔틀이나 벽과 로봇·캔이 한 번도 닿지 않아야 합니다. 그 상태에서 캔이 트레이 안에 기울기 12° 이내로 서 있고, 그리퍼가 놓은 상태여야 합니다. 제한 시간은 26 s입니다.

전문가가 기다리지 않고 바로 내려놓으면 40개 장면 중 18개(45%)에서 셔틀과 충돌합니다. 그래서 타이밍을 맞춰 피하지 않으면 풀 수 없는 과제입니다.

## 정책

| 항목 | 내용 |
|---|---|
| 입력 | `rgb_scene_left`, `rgb_scene_right`, `wrist_rgb` 각 96×56 RGB와, 각 카메라의 현재·0.2 s 전·0.6 s 전 프레임 |
| 쓰지 않는 것 | 관절 각도, 캔·셔틀 좌표, 깊이·촉각·열화상 등 RGB 외 모든 정보 |
| 출력 | 앞으로 4스텝 동안의 목표값(5관절 rad + 그리퍼 간격 mm). 10 Hz로 첫 스텝만 실행 |
| 구조 | 카메라별 CNN(5층, GroupNorm) → spatial softmax + 평균 풀링 → MLP 512-512 |
| 파라미터 | 1,430,648개. 전체 값은 [`docs/weights_final.html`](docs/weights_final.html)에서 볼 수 있습니다(내려받아 브라우저로 열기) |

## 학습 세부와 실패 원인

| 단계 | 데이터 | 성공률 |
|---|---|---|
| BC (모방학습만) | 전문가 시연 480개, 29,530 샘플 | 0/48 |
| DAgger 1 | +정책 롤아웃 120개 (정책이 70% 주행) | 41/48 |
| DAgger 2 | +120개 (85%) | 47/48 |
| DAgger 3 | +120개 (100% 정책 주행), 50,777 샘플 | 48/48 |
| **최종** | 시드 950000–950099 | **100/100, 충돌 0** |

- **BC가 0%였던 이유**: BC 정책도 셔틀을 기다리는 타이밍은 이미 맞혔습니다. 하지만 "쥔 채로 내려온 상태"와 "놓아야 할 상태"가 카메라 화면에서 거의 같아 보여서, 그리퍼를 열지 못했습니다. 먼 위치의 캔에서는 반대로 쥐지 못했습니다.
- **DAgger로 고친 방식**: 정책이 실제로 빠진 상태들에 전문가가 정답 행동(열기, 다시 쥐기)을 붙여 학습시키면서 해결됐습니다.
- 전체 수집·학습 로그는 [`logs/training_log.txt`](logs/training_log.txt)에 있습니다.

## 저장소 구성

```
results/   final_eval_100.csv: 최종 평가 시드 100개별 결과
weights/   rgb_policy_final.pt (최종), rgb_policy_bc / dagger1 / dagger2.pt (중간 단계)
videos/    최종 정책 롤아웃 12개 (학습에 쓰지 않은 시드, 모두 성공)
docs/      weights_mosaic.html: 가중치 모자이크 (픽셀 = 값, 마우스로 값 확인)
           weights_final.html: 레이어 통계, conv1 필터, 히트맵, 전체 가중치 값
logs/      training_log.txt
requirements.txt   실행에 쓴 패키지 버전
code/
  gate_env.py       장면, 동적 셔틀, 충돌·성공 판정
  expert.py         특권 정보를 쓰는 전문가와 Levenberg–Marquardt IK
  policy.py         RGB 전용 신경망
  collect.py        시연·DAgger 수집과 평가 (병렬)
  train.py          학습 (랜덤 시프트, 밝기 증강)
  pipeline.sh       시연 수집 → BC → DAgger 3라운드 → 최종 평가
  make_video.py     롤아웃 GIF 생성
  weights_report.py 가중치 통계 페이지(weights_final.html) 생성
  weights_mosaic.py 가중치 모자이크 페이지(weights_mosaic.html) 생성
  run_expert.py, ablate.py  전문가 검증, 기다리지 않을 때의 실패율 측정
```

## 가중치 파일(.pt) 열기

`.pt`는 PyTorch가 저장한 파일입니다. 더블클릭으로는 열리지 않고, Python에서 불러옵니다. 안에는 레이어 이름별 가중치 텐서(`state_dict`)가 들어 있습니다. 로봇 환경 없이 `torch`만 있으면 열 수 있습니다.

```python
import torch
sd = torch.load("weights/rgb_policy_final.pt", map_location="cpu")
for name, t in sd.items():
    print(name, tuple(t.shape))          # 레이어 이름과 크기
print(sum(t.numel() for t in sd.values()))  # 1,430,660 = 학습 파라미터 1,430,648 + 행동 정규화 값 12
```

정책으로 쓰려면 `code/policy.py`의 신경망에 넣습니다.

```python
import sys; sys.path.insert(0, "code")
import numpy as np, torch
from policy import RGBPolicy, HIST
pol = RGBPolicy()
pol.load_state_dict(torch.load("weights/rgb_policy_final.pt", map_location="cpu"))
pol.eval()
frames = np.zeros((3, len(HIST), 56, 96, 3), np.uint8)  # 카메라 3대 × 시점 3개 × 56×96 RGB
print(pol.act(frames))  # 4스텝 행동: (4, 6) = 5관절 목표(rad) + 그리퍼 간격(mm)
```

### 코드 없이 눈으로 보기

| 페이지 | 보이는 것 |
|---|---|
| [`docs/weights_mosaic.html`](docs/weights_mosaic.html) | **가중치 모자이크.** 값 1,430,660개를 픽셀 하나씩 그린 그림입니다(빨강 +, 파랑 −). 마우스를 올리면 값과 뜻(예: “뉴런 88 ← 왼쪽 카메라 평균 특징 #33”)이 나오고, 클릭하면 고정됩니다. 층마다 역할 설명이 붙어 있습니다. |
| [`docs/weights_final.html`](docs/weights_final.html) | 층별 통계표, 분포 그래프, conv1 필터를 RGB로 본 그림, 전체 값 텍스트 |

GitHub에서 HTML 파일을 누르면 페이지가 아니라 코드가 보입니다. 파일 화면 오른쪽 위의 **다운로드 버튼(↓ Download raw file)**으로 받은 뒤, 받은 파일을 더블클릭해 크롬이나 엣지로 여세요. 저장소를 clone했다면 `docs` 폴더의 파일을 바로 열면 됩니다. 두 페이지 모두 인터넷 연결 없이 열립니다.

![가중치 모자이크 미리보기](docs/weights_mosaic_preview.png)

위: 카메라별 첫 합성곱 필터 32개(한 줄 = 필터 하나, 칸 = 입력 9채널). 아래: 카메라 특징 768개를 합치는 `head.0`(512 × 768).
아래 그림에서 세로로 연한 띠 3개가 보입니다. 각 카메라의 ‘평균 특징’ 64개 자리입니다. 이 자리의 가중치 크기(평균 |w|)는 0.019–0.020으로, ‘물체 위치(keypoint)’ 자리의 0.026–0.029보다 약 30% 작습니다. 정책이 화면 전체 분위기보다 **물체가 어디 있는지**에 더 기대어 판단한다는 뜻입니다.

다른 가중치 파일로 다시 만들려면 `code` 폴더에서 다음을 실행합니다.
```sh
python weights_mosaic.py ../weights/rgb_policy_dagger1.pt ../docs/mosaic_dagger1.html
```

## 재현

**1. 설치.** 원 논문 저장소를 이 저장소의 `repo/` 아래에 받습니다. 로봇 XML과 메시가 거기 있고, 코드가 그 위치를 자동으로 찾습니다. 결과가 바뀌지 않도록 학습 당시 커밋으로 고정합니다.

Windows (PowerShell):
```powershell
git clone https://github.com/jhyeong687/so101-sensing-cost repo/so101-sensing-cost
git -C repo/so101-sensing-cost checkout f8675261c563990c39ecefe9665898ef12d0e5ed
py -3.12 -m venv venv
venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

macOS / Linux:
```sh
git clone https://github.com/jhyeong687/so101-sensing-cost repo/so101-sensing-cost
git -C repo/so101-sensing-cost checkout f8675261c563990c39ecefe9665898ef12d0e5ed
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

원 저장소를 다른 곳에 두었다면 환경 변수 `SO101_REPO_ENV`에 그 저장소의 `environment` 폴더 경로를 넣습니다.

**2. 최종 가중치 평가와 영상.** `code` 폴더에서 실행합니다. 8코어 노트북 CPU에서 평가에 약 2분 걸립니다.
```sh
cd code
python collect.py --mode eval --policy ../weights/rgb_policy_final.pt --start 950000 --n 100 --workers 8 --csv ../results/final_eval_100.csv
python make_video.py ../weights/rgb_policy_final.pt ../videos 950003
```
시드별 결과(성공 여부, 에피소드 길이, 트레이 위 대기 시간)는 [`results/final_eval_100.csv`](results/final_eval_100.csv)에 있습니다. 위 명령을 다시 실행해도 같은 값이 나옵니다.

**3. 처음부터 다시 학습.** 시연 수집 → BC → DAgger 3라운드 → 최종 평가를 한 번에 돌립니다. 이 저장소와 같은 시드·설정을 쓰고, 노트북 CPU(i7-1260P)에서 약 5시간, 디스크 약 3 GB가 필요합니다. Windows에서는 Git Bash로 실행합니다.
```sh
bash code/pipeline.sh
```

## 한계

- **그리퍼 외형**: R4의 랙·레일·피니언 CAD 메시는 원 저장소에 공개돼 있지 않습니다. 그래서 보이기만 하는 부품 6개를 단순한 박스로 대신했습니다. 접촉에 쓰이는 PaXini 패드 형상은 원본 그대로입니다. 다만 손목 카메라 화면이 연구실의 `r4-cad` 프로필과 다르므로, 그 프로필이나 실물로 옮기려면 재학습이나 미세조정이 필요합니다.
- **충돌 판정**: 로봇 링크가 원래 시각 전용이라, 장애물과의 거리를 `mj_geomDistance`로 따로 계산해 판정했습니다.
- **시뮬레이션 전용 결과**: 그림자와 MSAA를 끄고 렌더링했습니다. 실물로 옮기려면 조명·텍스처 무작위화와 실제 카메라 보정이 필요합니다.
- **전문가와 정책의 정보 차이**: 전문가는 셔틀의 미래 위치를 알고 판단하고, 정책은 최근 프레임 3장만 봅니다. 셔틀이 옆에 오래 멈춰 있는 경우에는 남은 시간을 알 수 없어서 보수적으로 기다릴 수 있습니다.
