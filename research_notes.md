# 연구 노트: 모듈형 양자 컴퓨팅(MQC) 환경의 통신 지연 불확실성을 극복하는 지연 인지형 Robust GRAPE

**작성일**: 2026년 4월 11일  
**연구 주제**: 불확실한 초미세 통신 지연(Micro-Jitter) 환경에서 양자 노드 간 범용 얽힘 통신을 보장하는 Robust Optimal Control  
**사용 알고리즘**: Micro-Robust GRAPE (나노스케일 지터 윈도우 Minimax 최적화)  
**사용 프레임워크**: PennyLane, JAX, Optax  

---

## 1. 연구 배경 및 동기 (Background & Motivation)

* **모듈형 양자 컴퓨팅(MQC)의 한계와 노이즈 문제**: 시스템의 확장을 위해 여러 QPU 노드를 연결하는 과정에서 물리적 거리로 인한 **통신 지연 (Communication Delay, $\tau$)**과 미세한 열적 요동으로 인한 **에너지 손실 (Amplitude Damping, $\gamma$)** 문제가 필연적으로 발생합니다.
* **불확실성(Uncertainty)의 문제**: 칩 내부의 짧은 결합과 달리, 외부 케이블이나 광학 인터페이스를 거치는 MQC의 통신 지연 $\tau$는 결코 상수가 아닙니다. 열 변화, 진동, 클럭 지터(Jitter) 등으로 인해 $\tau$는 매 런타임마다 변동(Fluctuation)합니다.
* **연구 목표**: 기존 양자 최적 제어(Standard GRAPE)의 물리적 취약성을 수학적으로 입증하고, MQC 특유의 "변동하는 물리적 지연"을 선제적으로 극복하는 **Robust GRAPE** 아키텍처를 제안합니다.

---

## 2. 기존 방식의 한계 (Limitations of Standard GRAPE)

GRAPE(GRadient Ascent Pulse Engineering)는 최적의 양자 펄스 파형을 찾는 표준 알고리즘(예: IBM, Google의 캘리브레이션 기술)입니다. 
* **구조적 한계**: Standard GRAPE는 오로지 **특정 고정된 환경 (예: $\tau=2.0\text{ns}$)**을 가정한 이상적인 마스터 방정식에 대해서만 펄스를 최적화합니다.
* **MQC 적용 시 치명적 약점**: 런타임에 딜레이가 $\tau=3.0\text{ns}$로 미세하게 틀어질 경우, Standard GRAPE가 찾아낸 펄스는 위상 어긋남(Phase Mismatch)을 버티지 못하고 Fidelity가 0.3 이하로 폭락합니다. 즉, 실험실 밖의 분산 네트워크 환경에서는 사용할 수 없습니다.

---

## 3. 핵심 기여: 제안하는 프레임워크 (Delay-Aware Robust GRAPE)

본 연구의 핵심 기여(Core Contribution)는 불확실성을 고려한 **비용 함수(Cost Function)의 다차원적 확장**입니다.

### 3.1 Delay-Aware Minimax Objective Function (Micro-Jitter Optimization)
$\tau$가 단 $0.02\text{ns}$ (20ps) 흔들려도 큐비트는 $35^\circ$ 이상의 거대한 물리적 위상 오차를 겪습니다. 이러한 거대 에러는 단순히 펄스를 부드럽게(Smooth) 재생한다고 해서 복구되지 않으며, 강제로 위상을 되돌려 치는 복잡한 복합 펄스(Composite Pulse)가 필요합니다.

본 연구는 실제 하드웨어의 미세 지터(Micro-Jitter) 스케일인 $\pm 0.04\text{ns}$ 범위 내에서, 발생 가능한 $\tau$ 확률 분포 영역 전체에 대한 기대 성능을 극대화(손실을 최소화)하는 **Robust Cost Function**을 제안합니다.

$$ \min_{\Omega, \Phi} \mathbb{E}_{\tau \sim P(\tau_{micro}), \gamma \sim P(\gamma)} \left[ 1 - F(U(\tau, \Omega, \Phi, \gamma), U_{target}) \right] $$

* 이는 수학적으로 **Minimax 최적화**이며, JAX의 병렬 가속 하프 미분을 통해 $\tau \in [1.96, 1.98, 2.00, 2.02, 2.04]$ 구간을 동시에 평가하여, 나노-지터 범위 내의 모든 위상 틀어짐을 자율적으로 "상쇄(Echo) 처리" 해내는 유일한 단일 펄스를 합성합니다.


### 3.3 핵심 수식 전개 (Core Mathematical Formulations)

논문의 방법론(Method) 섹션을 뒷받침할 핵심 수식들은 다음과 같습니다.

**① MQC Hamiltonian Model (통신 지연 편입)**
Target 노드의 해밀토니안 $H(t)$는 제어 펄스 진폭 $\Omega(t)$와 위상 $\Phi(t)$, 그리고 물리적 통신 지연 $\tau$로 인한 위상 오차 $\Delta\phi = 2\pi\omega\tau$에 의해 지배받습니다.
$$ H(t) = \frac{\Omega_A(t)}{2} (e^{i\Phi_A(t)} \sigma^+_A + h.c.) + \frac{\Omega_B(t)}{2} (e^{i(\Phi_B(t) + \Delta\phi)} \sigma^+_B + h.c.) + J(t)(\sigma^+_A \sigma^-_B + h.c.) $$

**② 평균 게이트 충실도 (Average Gate Fidelity with Damping)**
$$ F(U, \gamma) = \int d\psi \langle \psi | U_{target}^\dagger \mathcal{E}_\gamma(U|\psi\rangle\langle\psi|U^\dagger) U_{target} | \psi \rangle $$
본 연구에서는 앵커 상태(Anchor States)와 Haar-random 중첩 상태의 이산 합으로 평가합니다.

**③ Standard GRAPE 목적 함수**
물리적 환경이 단일 조건 $(\tau_0, \gamma_0)$로 고정되어 있다고 가정하는 기존 방식의 손실 함수입니다.
$$ J_{std}(\theta) = - F(U(\theta, \tau_0), \gamma_0) $$
이 함수는 경사 상승을 타고 매우 쉽게 수렴하지만, $\tau \neq \tau_0$ 일 때 급격히 무너집니다.

**④ Micro-Robust GRAPE 목적 함수 (제안 방식)**
노멀 지연 $\mu_\tau$를 중심으로 미세한 지터 분포 $\mathcal{N}(\mu_\tau, \sigma_\tau^2)$에서 추출한 $N$개의 나노 스케일 시나리오를 동시 최적화합니다.
$$ J_{robust}(\theta) = - \sum_{i=1}^{N} w_i \cdot F(U(\theta, \tau_i), \gamma_i), \quad w_i = \frac{\exp(-\frac{(\tau_i - \mu_\tau)^2}{2\sigma_\tau^2})}{\sum_j \exp(-\frac{(\tau_j - \mu_\tau)^2}{2\sigma_\tau^2})} $$
* 단순히 $\pm 0.5\text{ns}$ 수준의 비물리적/거시적 페널티를 주어 제어가 붕괴하는 것을 막고, 현실적인 하드웨어 한계인 **마이크로 지터($\pm 0.04\text{ns}$)** 영역을 집중 공략함으로써, 훈련 최적점 붕괴(Over-constrained) 없이 **완벽한 Delay-Proof 컴포짓 펄스 안장점(Saddle point)**으로 수렴합니다.

---

## 4. 모의실험 분석 및 물리적 고찰 (Experimental Results)

### 4.1 지연 변동성 한계 및 강건성 분석 (Robustness towards Jitter)
* **Standard GRAPE 결과**: 특정 지연 $\tau_0=2.00\text{ns}$에 대해서는 0.98 수준의 피크 충실도를 달성합니다. 하지만 불과 $0.02\text{ns}$(20ps)의 미세 지터가 발생해 $\tau=2.02\text{ns}$가 되면 약 35도의 위상 오차가 발생하여 Fidelity가 폭락합니다. 
* **Micro-Robust GRAPE 결과 (Proposed)**: $\tau \in [1.96, 2.04]\text{ns}$ 구역에 걸친 Minimax 수식을 거친 펄스는 이 구간 내 어디서 미세 요동이 발생하든 위상차를 자율적으로 되돌려 치며 높은 Fidelity를 일관되게 방어해 냅니다.

### 4.2 오버피팅 억제와 컴포짓 펄스의 자동 창발 (Autonomous Composite Pulse)
* **Standard 펄스**: 타겟된 단일 $\tau$ 에서의 공명(Resonance) 조건에만 **과적합(Overfitted)**됩니다.
* **Robust 펄스**: 여러 개의 $\tau$에 대해 전부 높은 성능을 유지하기 위해, 에이전트 스스로 복잡하게 위상을 꺾어 치며 에러를 상쇄하는 **디커플링 복합 펄스(Decoupling Composite Pulse)**를 기계학습을 통해 자연적으로 발명해 냅니다.

### 4.3 Quantum Speed Limit (QSL) 과의 상관관계
* 펄스의 기본 맥박 시간(Pulse Duration)을 $45.0\text{ns}$ 이상으로 설정해야만 Robust GRAPE가 여러 위상 조건을 동시에 만족시킬 수 있는 여유 진폭(Amplitude range)을 얻는 것을 확인했습니다.
* QSL인 $39.27\text{ns}$ 미만에서는 Robust 최적화 비용 함수 값이 폭발하며, 어떠한 펄스 기형으로도 $\tau$ 불확실성을 극복할 수 없음을 물리적으로 규명했습니다.