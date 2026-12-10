# JEV 기반 네트워크 장애 진단

JEV가 네트워크 검사 도구와 대상을 선택하고, 누적 관측을 바탕으로 **장애 유형과 위치**를 판단하는 진단 에이전트 연구입니다. NetHeal 시뮬레이터에서 실행하고, 실제 주입한 장애와 비교해 평가합니다.

![JEV가 검사 결과를 바탕으로 장애 위치와 유형을 선택하는 구조](docs/assets/jev-network-diagnosis.png)

*위 그림은 Star 네트워크의 링크 장애를 설명하는 개념 예시입니다. 실제 실행 trace가 아니며, 공식 100개 사례 평가를 Star 전용 실험으로 뜻하지 않습니다. 그림의 고장 표시는 설명용으로, 실제 정답은 JEV에 제공하지 않습니다.*

## 어떻게 진단하나요?

1. NetHeal의 공개 관측과 도구 결과를 구조화 상태로 모읍니다. 미관측 상태는 정상으로 간주하지 않습니다.
2. JEV가 다음 도구를 선택한 뒤, 대상 장비나 출발지·목적지 등 인자를 선택합니다.
3. Python 실행기가 NetHeal 도구를 호출하고 결과를 상태에 반영합니다. JEV는 추가 검사 또는 진단 제출을 선택합니다.
4. 진단을 제출할 때 장애 유형을 고르고, 해당 유형의 후보 중 위치를 선택합니다. 평가기는 두 항목을 실제 주입한 장애와 비교합니다.

공식 평가에서 사용할 수 있는 검사 도구는 `scan_network`, `discover_neighbors`, `ping`, `traceroute`, `check_status`, `check_interfaces`입니다. `list_actions`로 유효 후보를 조회하고 `submit_diagnosis`로 최종 진단을 제출합니다. JEV는 외부 API 모델 `jev-1.13.0`을 사용하며, 이 저장소에서 JEV 자체를 학습하지 않습니다.

핵심 구현: [구조화 상태](experiments/official_benchmark/jev/structured_state.py) · [JEV API 연결 및 평가](experiments/official_benchmark/jev/structured_baseline.py) · [도구·인자 선택 루프](netheal-topology-generalization/scripts/jev_official_eval_v4.py)

## 최종 JEV 평가 결과

**2026년 10월 13일 구조화 상태 실험**에서 공개 Claude 평가와 동일한 초기 스냅샷 100개를 사용했습니다. 장애 유형과 위치를 모두 맞힌 사례는 **JEV 48/100**, 기존 공개 Claude는 **66/100**입니다.

- JEV API 요청 1,946건에서 입력 초과 및 API 오류 0건.
- 실제 요청 1,946건 모두 해당 요청 이전의 원본 도구 로그로 재구성한 상태와 일치하는지 검증했습니다.
- 각 질문에 전체 구조화 상태를 전달하며, 입력 분할이나 여러 판단 점수의 가중평균은 사용하지 않았습니다.
- 동일한 측정은 관측 횟수·시각을 묶고 변화한 측정은 유지합니다. 반복 스냅샷·보상 등을 생략하므로 완전한 무손실 압축은 아닙니다.

Claude는 재실행하지 않았으며 입력 형식과 실행 환경이 다릅니다. 따라서 이 결과를 동일 입력 조건의 모델 우열 또는 모델 자체의 속도 비교로 해석하지 않습니다. 실장비·복합 장애·자동 복구 성능도 검증하지 않았습니다.

[최종 결과 보고서](docs/research/official_benchmark/reports/jev_structured_state_20261013.md) · [비교 논문 초안](docs/research/official_benchmark/reports/claude_jev_comparison_paper_20261014.md) · [공개 요약 결과](runs/official_benchmark/jev/2026-10-13_structured_state_r01/summary.json)

## 다른 실험과의 구분

- **초기 GPT–JEV pilot:** 64개 사례를 두 모델에 각각 평가했습니다. Star 6·10·12대, Linear 6대, Mesh 6·10대, Random 6·10대 조건이며, 그래프 특징 표와 완성된 행동 후보를 전달했습니다. 최신 공식 평가와 입력·선택 방식이 다릅니다. [pilot 보고서](docs/research/api_pilot/reports/gpt_jev_pilot_v1.md)
- **공식 100개 사례:** 장비 3~15대의 공개 스냅샷을 복원했습니다. 생성 설정에 Star·Mesh·Hierarchical이 포함되며, 초기 사례 fingerprint 100/100 일치를 확인했습니다. 초기 조건은 같아도 이후 관측은 선택한 도구에 따라 달라집니다.
- **강화·모방학습 연구:** PPO, BC, GNN+pointer의 실패 모드와 네트워크 크기·구조 일반화를 별도로 연구했습니다. LAYA의 학습·대조 실험도 보존합니다. [상세 연구 기록](README.research.md)

## 저장소 둘러보기

- [experiments/](experiments/): 연구 주제별 실행 진입점. JEV는 [official_benchmark/jev/](experiments/official_benchmark/jev/).
- [src/netheal_research/](src/netheal_research/): 공통 경로·실행기·환경·평가 모듈.
- [netheal-topology-generalization/](netheal-topology-generalization/): 기존 정책·학습·평가 코드와 동결 실행 코드.
- [netheal-ai-agent-benchmark/](netheal-ai-agent-benchmark/): NetHeal 환경 서브모듈.
- [runs/](runs/): 공개 가능한 실험 요약·검증 산출물.
- [docs/](docs/): 연구 보고서·실행 명세·구조 안내.

## 코드와 결과 확인하기

```powershell
git clone https://github.com/chips-mania/netheal-network-diagnosis-research.git
cd netheal-network-diagnosis-research
git submodule update --init netheal-ai-agent-benchmark
python experiments/official_benchmark/jev/run.py --list
```

위 명령은 실행 단계 목록만 표시합니다. 실제 API 평가에는 별도의 키, 의존성 설치 및 비용이 필요합니다. 기존 결과를 덮어쓰지 않도록 새 출력 경로와 실행 환경을 먼저 확인하세요.

[설치·실행 상세](README.research.md#시작하기) · [디렉터리 구조와 호환 경로](docs/architecture/README.md) · [공개 범위와 재현 조건](docs/portfolio_publication.md)

대용량 가중치·원본 API 로그·생성 학습 데이터·비밀 키는 공개 대상에서 제외합니다. GitHub의 요약·감사 결과와 코드는 확인할 수 있지만, 클론만으로 제외된 원본 로그 감사를 모두 재실행할 수는 없습니다. 외부 코드·데이터의 출처와 라이선스는 [외부 저장소 안내](docs/external-repositories.md)를 따릅니다.
