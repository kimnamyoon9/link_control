# link_control

MEC799 Robot Control 기말 프로젝트 코드입니다.
IGRIS-C 휴머노이드의 병렬 링크 발목을 실물에서 식별하고, 실물 발목이 Isaac Lab 관절 모델처럼 움직이도록
LQR / LQG / DOB 제어기를 설계해 비교했습니다.

## 구성

- `link_controller/` 기구학(링크 Jacobian), 모델, 제어기 설계, 실행 루프
- `config/` 링크 형상, 식별 모델(`model_identified.yaml`), 설계 파라미터, 실험에 사용한 게인(`gains/active.yaml`)
- `scripts/` 식별, 게인 설계, 실물 실험
- `experiments/real_compare.yaml` 실물 비교 실험 조건 (6개 제어기 × 3신호 × 3회)

## 환경

Python 3.12, numpy 1.26, scipy 1.11, matplotlib 3.10, pyyaml에서 확인했습니다.
실물 실행에는 제조사 SDK(igris_c_sdk)가 필요합니다.

## 실행

```bash
# 식별: 매단 로봇의 사인 스윕·삼각파 로그 → J, 마찰, 중력 토크
python scripts/hang_ident.py --h1 H1.npz --h2 H2.npz --h3 H3.npz --tri-pitch P.npz --tri-roll R.npz

# 게인 설계 (pole placement, observer, LQR, Kalman/LQG, DOB, predictor PD)와 모델 분석
python scripts/make_gains.py
python scripts/analyze_model.py

# 실물 실험
python scripts/run_experiment.py --controller lqr --pitch "step:amp_deg=5,period=4,cycles=2" --duration 9 --backend real
python scripts/run_matrix.py experiments/real_compare.yaml --backend real
```

로봇 모델(메쉬, MJCF)은 포함하지 않았습니다. 필요하면
[igris_c_description_public](https://github.com/robrosinc/igris_c_description_public)을 참고하세요.
