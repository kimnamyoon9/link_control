# link_controller: IGRIS-C 4절 링크 발목 제어기 (MEC799 기말 프로젝트)

실물 IGRIS-C 발목이 Isaac Lab 학습 환경의 발목과 같은 입출력(q_des → q)을 갖도록 하는 관절 제어기다.
계획은 `docs/plan.md`, 사용자가 할 일은 `docs/TODO.md`, 배포 통합 설계는 `docs/deploy_integration.md`에 있다.

```
정책 q_des (50 Hz) ─▶ [상위] 축별 엔진: 추정기 + 상태 피드백 + 기준 모델 + 적분 + DOB  ─▶ τ_j
                      [하위] 링크 기구학: q = FK(θ_m), q̇ = J_a⁻¹ θ̇_m, τ_m = J_a(q)⁻ᵀ τ_j   ─▶ 모터 2개
```

## 구조

| 경로 | 내용 |
| --- | --- |
| `link_controller/kinematics.py` | 하위 층. 크랭크-로드 닫힌 해 IK, Newton FK, J_a. 배포 코드·gmt_ctrl과 오차 0 |
| `link_controller/reference.py` | 목표. Isaac Lab `DelayedDCMotorWithSlack` 복제(공칭), 학습 분포 띠(Monte Carlo), G_ref |
| `link_controller/plant.py` | 가상 플랜트. 모터 2개(회전자 관성, 쿨롱·Stribeck 마찰) + 링크 + 유격 + 발 + 지연·노이즈 |
| `link_controller/sysid.py` | 폐루프 식별(가진 신호를 도구 변수로 쓴 FRF, M1/M2 주파수 적합, M2/M3 시간 영역 적합), 마찰 |
| `link_controller/design.py` | 설계: PD(C0′), 극점 배치, 관측기, 기준 모델 추종 LQR(R 자동 선택), 칼만 필터, DOB |
| `link_controller/controllers.py` | 상위 층 런타임 `AxisEngine` (C++ `cpp/src/axis_engine.cpp`와 1:1, 오차 1e-13) |
| `link_controller/analysis.py` | 가제어·가관측, 폐루프 행렬(엔진 탐침), 리아푸노프, 강인성 지도, LaSalle 정지영역 |
| `link_controller/backends.py` | `SimBackend`(가상 플랜트), `DDSBackend`(실물 rt/lowstate → rt/lowcmd, MS 모드) |
| `link_controller/runner.py` | 500 Hz 루프, C0(`torque_match`) 재현, 안전장치, 로그(npz) |
| `link_controller/live.py`, `scripts/gui.py` | 실물/가상 플랜트를 보면서 제어·기록하는 GUI(엔진은 별도 500 Hz 프로세스). 사용법 `docs/gui.md` |
| `link_controller/experiment.py`, `metrics.py`, `plots.py` | 실험 행렬, 지표, 그림 |
| `experiments/*.yaml` | sysid, friction, core, robust, dob_sweep 행렬 |
| `scripts/` | 실행 스크립트(아래) |
| `cpp/` | 배포용 C++ 엔진 + Python 대조 시험 |
| `config/` | 링크 기하, Isaac 구동기, 가상 플랜트, 사전/식별 모델, 설계 사양, 로봇 접속·안전, `gains/*.yaml` |
| `data/policy_left_ankle.npz` | 실기 GMT 로그(11-02) 60–100 s의 왼발목 정책 지령 |
| `docs/` | 계획서, 원 계획서, 과제 안내서, TODO, 배포 통합 설계 |

## 환경

`gmt` conda env (numpy 1.26, scipy, mujoco, igris_c_sdk). 11-25에 matplotlib 3.10, pytest, 그리고 GUI용
PyQt5 5.15·pyqtgraph 0.14·colorama를 `pip install --no-deps`로 추가했다(numpy를 건드리지 않게).
numpy는 1.26.4로 고정해야 한다(2.x면 scipy·SDK가 깨짐).

```bash
G=~/anaconda3/envs/gmt/bin/python
cd ~/Study/link_controller
$G -m pytest -q tests                        # 10개 (C++ 대조 포함)
```

C++ (Eigen, yaml-cpp):

```bash
export PATH=/usr/bin:/bin:$PATH
cmake -S cpp -B cpp/build && cmake --build cpp/build -j8
$G scripts/export_test_vectors.py && cpp/build/axis_engine_equivalence config/gains/active.yaml cpp/build/vectors
```

## 작업 흐름

| 단계 | 명령 | 결과 |
| --- | --- | --- |
| 기준 응답 | `$G scripts/make_reference.py` | `results/reference/` |
| 이득(사전 모델) | `$G scripts/make_gains.py --prior` | `config/gains/prior.yaml`, `active.yaml` |
| 가상 플랜트 전체 | `scripts/sim_pipeline.sh` | `results/*/sim/` (과제의 sim 결과) |
| 토크 모드 검증(P0) | `$G scripts/torque_mode_check.py --backend real` | PASS / FAIL |
| 식별 | `$G scripts/run_matrix.py experiments/sysid.yaml --backend real` → `sysid_fit.py` | `config/model_identified.yaml` |
| 마찰 | `run_matrix.py experiments/friction.yaml --backend real` → `friction_fit.py` | `results/friction/real/` |
| 설계·해석 | `make_gains.py` → `analyze_model.py` | `config/gains/identified.yaml`, `results/analysis/analysis.md` |
| 비교 실험 | `run_matrix.py experiments/{core,robust,dob_sweep}.yaml --backend real` | `results/<행렬>/real/summary.md` |
| 손으로 제어·기록 | `$G scripts/gui.py [--backend real]` | `logs/<날짜>/*_gui_*.npz`, `plot_log.py`로 그림 |
| 단일 실행 | `run_experiment.py --controller lqr+dob10 --pitch "chirp:..."` | 지표 + 그림 |

실물 접속: IG12 = domain 2, namespace `igris_c_IG12`, `CYCLONEDDS_URI=file://$HOME/.cyclonedds.xml`.
리허설은 `hangman/real/hang_sim_bridge.py --domain 37 --namespace igris_c_IG12`와 루프백 설정
(`~/ROBROS_GMT/hangman/real/cyclonedds_lo.xml`)으로 하고, 스크립트에 `--domain 37`을 준다.

## 제어기 이름

| 이름 | 내용 |
| --- | --- |
| `fw_torque_match` | C0. 현재 배포 방식(관절 PD → 모터 PD 변환, 50 Hz 갱신, 펌웨어 PD) |
| `pd` | C0′. 같은 Isaac PD를 호스트에서 500 Hz 관절 토크로 |
| `pp`, `obs_pp` | 극점 배치(Isaac 극점), 관측기 기반 |
| `lqr` | 기준 모델 추종 + 적분 LQR. R은 지연 1–4스텝·관성 ×0.7–1.6에서 안정한 가장 작은 값 |
| `lqg`, `lqg_noBL` | 칼만 필터([q, q̇, d]) + LQR. noBL = 측정 노이즈에서 유격 항 제외 |
| `pd+dobN`, `lqr+dobN` | DOB(식별 공칭 모델), Q 필터 차단 N Hz |
| `pd+dob_isaac10`, `lqr+dob_isaac10` | DOB(Isaac 관절 모델을 공칭으로) |
| `sysid` | 식별용 약한 PD(kp 40, kd 2) + 가진 |
# link_control
