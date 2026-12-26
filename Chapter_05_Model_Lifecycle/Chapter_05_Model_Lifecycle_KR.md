**Volume 14. MLOps and Deployment**

# 05. Model Lifecycle

## 05.00 Model Lifecycle Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

머신러닝 모델 수명주기 관리(Machine Learning Model Lifecycle Management)는 초기 개발과 학습부터 배포, 모니터링, 유지보수, 최종 폐기에 이르기까지 머신러닝 모델의 전체 운영 기간을 관리하는 포괄적인 접근 방식을 의미한다. 출시 이후 비교적 안정적인 상태를 유지할 수 있는 기존 소프트웨어 구성 요소와 달리, 머신러닝 모델은 데이터 분포(Data Distribution), 학습된 매개변수(Learned Parameters), 평가 조건(Evaluation Conditions), 그리고 변화하는 운영 환경(Operational Environment)에 의존한다. 따라서 모델의 동작은 시간이 지남에 따라 달라질 수 있으며, 수명주기 전반에 걸쳐 신뢰성(Reliability), 성능(Performance), 일관성(Consistency)을 유지하기 위해 체계적인 관리가 필요하다.

모델 수명주기(Model Lifecycle)는 머신러닝 시스템의 개발과 운영에 포함되는 다양한 활동을 조정하기 위한 구조화된 프레임워크(Structured Framework)를 제공한다. 이러한 활동에는 모델 생성(Model Creation), 실험 추적(Experiment Tracking), 산출물 저장(Artifact Storage), 버전 관리(Version Management), 검증(Validation), 승인(Approval), 배포(Deployment), 모니터링(Monitoring), 거버넌스(Governance), 폐기(Retirement)가 포함된다. 각 단계는 구체적인 목표와 운영 요구사항을 가지고 있지만, 모든 단계는 서로 긴밀하게 연결되어 있다. 학습 과정에서 이루어진 결정은 배포 호환성(Deployment Compatibility)에 영향을 줄 수 있으며, 운영 환경의 모니터링 결과는 모델을 업데이트하거나 교체해야 하는지를 결정하는 데 필요한 정보를 제공할 수 있다.

모델 수명주기 관리의 중요한 특징은 학습된 모델을 학습된 매개변수가 포함된 독립적인 파일로 취급해서는 안 된다는 점이다. 실제 운영 환경에서 사용되는 모델(Production Model)은 학습 데이터셋(Training Dataset), 전처리 절차(Preprocessing Procedure), 특성 정의(Feature Definition), 소프트웨어 의존성(Software Dependency), 평가 결과(Evaluation Result), 배포 구성(Deployment Configuration), 운영 문서(Operational Documentation)를 포함하는 더 광범위한 계산 시스템(Computational System)의 일부이다. 이러한 구성 요소들이 함께 모델의 동작 방식을 결정한다. 따라서 관련 리소스 전체를 통합적으로 관리하는 것은 재현성(Reproducibility), 추적 가능성(Traceability), 안정적인 운영(Reliable Operation)을 확보하는 데 필수적이다.

모델 개발(Model Development)은 문제를 정의하고, 적용 목적을 식별하며, 측정 가능한 성능 목표(Performance Objective)를 설정하는 것에서 시작된다. 엔지니어는 사용 가능한 데이터의 특성을 파악하고, 적절한 학습 알고리즘(Learning Algorithm)을 선택하며, 모델 아키텍처(Model Architecture)를 설계하고, 학습 절차(Training Procedure)를 구성한다. 실험 과정에서는 서로 다른 설정을 통해 정확도(Accuracy), 계산 요구사항(Computational Requirement), 강건성(Robustness), 일반화 능력(Generalization Capability)이 다양한 모델이 생성될 수 있다. 체계적인 실험 추적을 수행하면 이러한 대안들을 비교하고, 해당 애플리케이션의 기술적 및 운영적 요구사항을 충족하는 후보 모델을 식별할 수 있다.

모델 학습이 완료되면 이후의 평가와 배포를 위해 모델 산출물(Model Artifact)을 체계적으로 정리하고 보존해야 한다. 모델 산출물에는 학습된 매개변수(Learned Parameter), 아키텍처 정의(Architecture Definition), 전처리 구성 요소(Preprocessing Component), 구성 파일(Configuration File), 관련 메타데이터(Supporting Metadata)가 포함될 수 있다. 안정적인 산출물 관리는 실험에서 사용된 정확한 모델을 나중에 다시 검색하고 가져올 수 있도록 보장한다. 또한 실험 결과물(Experimental Output), 승인된 후보 모델(Approved Candidate), 현재 운영 환경에서 실행 중인 모델(Production Model)을 서로 혼동할 위험을 줄여준다.

모델 레지스트리(Model Registry)는 이러한 산출물을 체계적으로 구성하고 관리하기 위한 중앙 집중식 인프라(Centralized Infrastructure)를 제공한다. 모델 레지스트리는 모델 식별 정보(Model Identity), 버전(Version), 관련 실험(Associated Experiment), 평가 결과(Evaluation Result), 배포 상태(Deployment Status)에 대한 정보를 유지한다. 모델 레지스트리는 어떤 버전이 특정 목적에 사용할 수 있도록 준비되고 승인되었는지에 대한 일관된 기록을 제공함으로써 개발(Development), 스테이징(Staging), 운영(Production) 환경 간의 전환을 지원할 수 있다. 또한 조직이 새롭게 학습된 후보 모델과 실제 운영에 사용할 수 있도록 승인된 모델을 명확하게 구분하는 데 도움을 준다.

모델 버전 관리(Model Versioning)는 수명주기 관리의 또 다른 핵심 요소이다. 의미 있는 모든 모델 업데이트에는 학습 데이터(Training Data), 소스 코드(Source Code), 구성(Configuration), 평가 이력(Evaluation History)과 연결할 수 있는 식별 가능한 버전이 부여되어야 한다. 버전 관리를 통해 엔지니어는 연속적으로 생성된 모델을 비교하고, 이전 실험을 재현하며, 특정 예측이나 운영 이벤트에 사용된 정확한 모델 버전을 식별할 수 있다. 또한 새롭게 배포된 모델에서 예상하지 못한 문제가 발생하거나 이전 모델보다 성능이 저하되는 경우, 통제된 복구(Controlled Recovery)를 수행할 수 있도록 지원한다.

모델 검증(Model Validation)은 배포 전에 후보 모델이 사전에 정의된 기술적 및 운영적 요구사항을 충족하는지를 판단하는 과정이다. 모델은 평균적인 예측 결과가 우수하더라도 특정 데이터 구간이나 운영 조건에서 취약점을 보일 수 있으므로, 검증 과정에서는 예측 정확도만 평가해서는 안 된다. 평가 항목에는 정밀도(Precision), 재현율(Recall), F1 점수(F1-score), 회귀 오차(Regression Error), 강건성(Robustness), 보정(Calibration), 추론 지연 시간(Inference Latency), 리소스 소비량(Resource Consumption) 등이 포함될 수 있다. 선택된 측정 지표는 모델의 사용 목적과 잘못된 예측이 초래할 수 있는 결과를 반영해야 한다.

신뢰할 수 있는 검증 프로세스를 위해서는 학습 데이터(Training Data), 검증 데이터(Validation Data), 테스트 데이터(Testing Data)를 적절하게 분리해야 한다. 학습 데이터는 매개변수 최적화(Parameter Optimization)에 사용되고, 검증 데이터는 설정을 선택하고 개발 진행 상황을 평가하는 데 활용되며, 테스트 데이터는 일반화 성능(Generalization Performance)을 추가적으로 평가하는 역할을 한다. 데이터 누수(Data Leakage)는 평가 데이터셋의 정보가 모델 개발 과정에 의도치 않게 영향을 미쳐 실제보다 과장되거나 잘못된 성능 추정치를 생성할 수 있으므로 반드시 방지해야 한다. 또한 검증 절차에서는 평가 데이터셋이 실제 운영 환경에서 예상되는 조건을 충분히 대표하는지도 고려해야 한다.

모델 승인(Model Approval)은 검증된 모델이 특정 배포 목적에 적합하다는 조직 차원의 의사결정을 확립하는 과정이다. 기술적 평가 결과는 중요한 근거를 제공하지만, 배포 승인을 위해서는 보안 검토(Security Review), 운영 준비 상태 평가(Operational Readiness Assessment), 문서 점검(Documentation Check), 관련 비즈니스 요구사항 충족 여부에 대한 확인이 추가로 필요할 수 있다. 규제가 적용되거나 영향이 큰 애플리케이션에서는 모델이 실제 의사결정에 영향을 미치기 전에 추가적인 사람의 검토(Human Review)가 필요할 수 있다. 명확한 승인 책임을 설정하면 적절한 감독 없이 실험용 모델이 운영 환경에 투입되는 것을 방지할 수 있다.

승인이 완료되면 모델은 통제된 배포 단계(Controlled Deployment Stage)로 진행할 수 있다. 스테이징 환경(Staging Environment)은 운영 환경에 모델을 출시하기 전에 애플리케이션 구성 요소(Application Component), 데이터 파이프라인(Data Pipeline), 모델 서빙 인프라(Model Serving Infrastructure), 외부 서비스(External Service)와의 통합 상태를 검증할 기회를 제공한다. 배포 방식에는 배치 추론(Batch Inference), 실시간 추론(Real-time Inference), API 기반 서빙(API-based Serving), 컨테이너화 환경(Containerized Environment), 엣지 컴퓨팅(Edge Computing) 등이 포함될 수 있다. 적절한 배포 방식을 선택할 때는 애플리케이션의 지연 시간 요구사항(Latency Requirement), 데이터 규모(Data Volume), 인프라 제약 조건(Infrastructure Constraint), 운영 가용성 기대 수준(Operational Availability Expectation)을 고려해야 한다.

운영 환경 배포(Production Deployment)는 모델 수명주기의 완료를 의미하지 않는다. 모델이 실제 데이터를 처리하기 시작하면 성능과 운영 동작을 지속적으로 모니터링해야 한다. 운영 환경의 입력 데이터(Production Input)는 학습 데이터의 관측값과 다를 수 있으며, 사용자 행동이나 환경 조건의 변화로 인해 예측 효과가 점진적으로 감소할 수 있다. 따라서 모니터링 시스템은 모델 성능(Model Performance), 데이터 품질(Data Quality), 입력 분포(Input Distribution), 추론 지연 시간(Inference Latency), 오류율(Error Rate), 인프라 사용률(Infrastructure Utilization)을 관찰한다. 이러한 측정 결과는 조사나 시정 조치(Corrective Action)가 필요한 문제를 식별하는 데 필요한 근거를 제공한다.

데이터 드리프트(Data Drift)와 개념 드리프트(Concept Drift)는 모델 운영 과정에서 발생하는 중요한 문제이다. 데이터 드리프트는 입력 데이터의 통계적 특성이 학습 데이터와 비교하여 변화하는 현상을 의미한다. 개념 드리프트는 입력 변수(Input Variable)와 목표 결과(Target Outcome) 사이의 관계가 시간이 지나면서 변화하는 현상을 의미한다. 두 가지 현상은 서로 다른 근본적인 변화를 나타내지만, 모두 모델의 효과를 저하시킬 수 있다. 이러한 변화 양상을 모니터링하면 기존 모델이 여전히 적절한지, 또는 추가적인 데이터 수집(Data Collection), 재학습(Retraining), 모델 교체(Model Replacement)가 필요한지를 판단하는 데 도움이 된다.

모델 유지보수(Model Maintenance)는 애플리케이션 요구사항과 환경 조건이 변화하는 상황에서도 운영 품질을 유지하는 활동이다. 유지보수 작업에는 결함 수정(Defect Correction), 의존성 업데이트(Dependency Update), 전처리 절차 개선(Preprocessing Improvement), 구성 조정(Configuration Adjustment), 더 대표성 있는 데이터를 활용한 모델 재학습(Model Retraining) 등이 포함될 수 있다. 새로운 버전은 기존 운영 모델을 교체하기 전에 적절한 평가를 거쳐야 한다. 업데이트로 인해 예상하지 못한 성능 저하가 발생하면 롤백 전략(Rollback Strategy)을 통해 문제의 원인을 조사하는 동안 시스템을 이전에 승인된 버전으로 복원할 수 있다.

거버넌스(Governance)는 모델이 책임감 있게 개발, 배포, 유지보수되도록 보장하기 위한 조직적 프레임워크(Organizational Framework)를 제공한다. 모델 거버넌스(Model Governance)는 수명주기 전반에 걸친 정책(Policy), 책임(Responsibility), 승인 요구사항(Approval Requirement), 문서화 표준(Documentation Standard), 운영 통제(Operational Control)를 정의한다. 이를 통해 모델과 관련된 의사결정에 대한 책임성을 확립하고, 기술 개발이 조직의 목표와 일치하도록 보장할 수 있다. 거버넌스는 특히 모델이 금융 활동(Financial Activity), 의료 의사결정(Healthcare Decision), 고용 절차(Employment Process), 공공 서비스(Public Service) 또는 개인에게 중대한 영향을 미치는 기타 애플리케이션에 사용될 때 더욱 중요하다.

모델 문서화(Model Documentation)는 개발자, 운영자, 감사 담당자(Auditor), 기타 이해관계자 간의 투명성과 효과적인 의사소통을 지원한다. 유용한 문서에는 모델의 사용 목적(Intended Purpose), 학습 데이터(Training Data), 아키텍처 특성(Architectural Characteristic), 평가 방법론(Evaluation Methodology), 알려진 한계(Known Limitation), 적절한 운영 조건(Operating Condition)이 설명되어야 한다. 또한 배포 결정(Deployment Decision), 버전 변경(Version Change), 모니터링 결과(Monitoring Finding), 주요 사고(Significant Incident)에 대한 기록도 포함해야 한다. 일관된 문서화는 모델의 동작을 이해하고 특정 버전이 여전히 해당 애플리케이션의 목적에 적합한지를 평가하는 데 도움을 준다.

규정 준수(Compliance) 및 감사(Audit) 활동은 모델의 개발과 운영이 적용 가능한 조직 정책과 외부 요구사항을 충족하는지 확인하기 위한 메커니즘을 제공한다. 애플리케이션의 특성에 따라 이러한 요구사항은 개인정보 보호(Privacy), 데이터 보호(Data Protection), 보안(Security), 공정성(Fairness), 설명 가능성(Explainability), 지식재산권(Intellectual Property), 산업별 규제(Industry-specific Regulation)와 관련될 수 있다. 감사 기록(Audit Record)에는 모델 버전, 학습 데이터셋, 승인 결정, 접근 권한(Access Permission), 배포 이력(Deployment History), 주요 변경 사항에 대한 정보가 보존되어야 한다. 이러한 기록을 유지하면 문제 조사를 지원할 수 있으며, 수명주기 활동이 정해진 절차에 따라 수행되었다는 증거를 제공할 수 있다.

보안(Security)은 배포 단계에서만 다루는 것이 아니라 모델 수명주기 관리에 통합되어야 한다. 모델 산출물, 학습 데이터셋, 실험 기록, 레지스트리 시스템, 운영 엔드포인트(Production Endpoint)에는 가치가 높거나 민감한 정보가 포함될 수 있다. 접근 제어(Access Control), 인증(Authentication), 암호화(Encryption), 안전한 저장(Secure Storage), 의존성 관리(Dependency Management), 모니터링은 이러한 리소스를 무단 접근이나 변경으로부터 보호하는 데 도움이 된다. 개발 과정이나 산출물 배포 단계에서 발생한 취약점이 이후 운영 시스템에 영향을 미칠 수 있으므로, 보안 검토에서는 전체 수명주기를 고려해야 한다.

재현성(Reproducibility)은 수명주기 관리에 포함된 여러 활동을 연결하는 핵심 요소이다. 모델에는 개발 및 평가 조건을 재구성할 수 있을 만큼 충분한 정보가 연결되어 있어야 한다. 이러한 정보에는 소스 코드 수정 이력(Source Code Revision), 데이터셋 버전(Dataset Version), 난수 시드(Random Seed), 하이퍼파라미터(Hyperparameter), 전처리 구성(Preprocessing Configuration), 소프트웨어 의존성(Software Dependency), 하드웨어 환경(Hardware Environment) 등이 포함될 수 있다. 재현성을 확보하면 모델 버전 간의 의미 있는 비교가 가능하며, 예상하지 못한 결과가 발생했을 때 디버깅(Debugging)을 지원할 수 있다. 또한 개발 과정을 더욱 투명하고 검증 가능하게 만들어 실험 결과에 대한 신뢰도를 높인다.

자동화(Automation)는 모델 수명주기 운영의 일관성과 효율성을 향상시킬 수 있다. MLOps 파이프라인(MLOps Pipeline)은 데이터 준비(Data Preparation), 모델 학습(Training), 평가(Evaluation), 산출물 등록(Artifact Registration), 검증(Validation), 승인 워크플로(Approval Workflow), 배포(Deployment), 모니터링(Monitoring)을 조정하고 연결할 수 있다. 지속적 통합 및 지속적 배포(Continuous Integration and Continuous Deployment, CI/CD) 방식은 모델 출시 전에 자동화된 품질 검사(Automated Quality Check)를 수행할 수 있도록 지원한다. 그러나 자동화는 명확하게 정의된 정책과 권한 범위(Authorization Boundary) 내에서 작동해야 한다. 특히 평가 결과가 불확실하거나 배포가 중대한 운영상 또는 사회적 위험을 초래할 수 있는 경우, 영향이 큰 의사결정에는 여전히 사람의 승인이 필요할 수 있다.

모델 폐기(Model Retirement)는 개별 모델의 운영 수명주기에서 마지막 단계에 해당한다. 성능 저하(Performance Degradation), 비즈니스 요구사항 변화(Changing Business Requirement), 오래된 의존성(Outdated Dependency), 보안 문제(Security Concern), 더 적합한 대체 모델의 등장으로 인해 기존 모델이 더 이상 유효하지 않게 될 수 있다. 모델 폐기는 단순히 산출물을 삭제하는 방식이 아니라 계획적이고 신중하게 관리되어야 한다. 조직은 해당 모델이 여전히 애플리케이션에서 참조되고 있는지, 과거 기록을 보존해야 하는지, 그리고 모델 제거 이후에도 종속 시스템(Dependent System)이 정상적으로 작동할 수 있는지를 판단해야 한다.

통제된 폐기 프로세스(Controlled Retirement Process)에서는 과거 모델 정보(Historical Model Information)를 적절하게 처리하는 것도 필요하다. 이전 모델 산출물, 평가 보고서(Evaluation Report), 배포 기록(Deployment Record), 감사 문서(Audit Documentation)는 재현성, 규정 준수, 사고 조사(Incident Investigation)를 위해 계속 필요할 수 있다. 폐기된 모델에 대한 접근은 향후 참조에 필요한 정보를 보존하면서 제한할 수 있다. 경우에 따라서는 대체 모델과 관련된 예상하지 못한 문제에 대응하거나 호환성 테스트(Compatibility Testing)를 지원하기 위해 폐기된 모델을 일정 기간 동안 계속 사용할 수 있는 상태로 유지해야 할 수도 있다.

모델 수명주기 관리와 지속적 학습(Continuous Learning)의 관계는 지속적인 개선 프로세스(Continuous Improvement Process)를 형성한다. 운영 환경 모니터링은 모델 동작의 변화를 식별하고, 피드백 메커니즘(Feedback Mechanism)은 추가적인 관측 데이터를 제공하며, 새로운 학습 절차는 후보 모델 버전을 생성한다. 이러한 후보 모델은 운영 환경에 도입되기 전에 평가와 승인 과정을 거친다. 이후 운영 과정에서 확보된 증거는 다시 다음 개발 활동에 영향을 미칠 수 있다. 이러한 피드백 관계는 모델 개발과 실제 환경의 성능을 연결하며, 수명주기 관리가 서로 단절된 기술적 작업의 연속으로 전락하는 것을 방지한다.

궁극적으로 모델 수명주기 관리(Model Lifecycle Management)는 신뢰할 수 있고, 재현 가능하며, 안전하고, 책임성 있는 머신러닝 운영(Machine Learning Operations)을 위한 기반을 구축한다. 모델 레지스트리(Model Registry), 버전 관리(Versioning), 검증(Validation), 승인(Approval), 거버넌스(Governance), 규정 준수(Compliance), 감사(Auditing), 폐기(Retirement)는 모델의 생성, 배포, 유지보수, 제거 과정을 통제하기 위한 상호 보완적인 메커니즘을 제공한다. 이러한 활동을 개별적인 책임으로 분리하지 않고 서로 연결된 단계로 관리하면 조직은 머신러닝 자산(Machine Learning Asset)에 대한 가시성과 통제력을 유지할 수 있다. 포괄적인 수명주기 접근 방식은 지속적인 개선을 지원하는 동시에 모델 변경이 기술적으로 타당하고, 운영상 신뢰할 수 있으며, 조직 및 규제 요구사항과 일관성을 유지하도록 보장한다.

## 05.01 Model Registry [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 레지스트리(Model Registry)는 기계 학습 모델(Machine Learning Model)의 전체 운영 수명 주기(Operational Lifecycle)에 걸쳐 모델을 구성, 저장, 추적 및 제어하는 중앙 집중식 관리 시스템(Centralized Management System)이다. 모델 개발, 실험, 검증, 배포 및 운영 유지보수 사이에 구조화된 연결을 구축한다. 학습된 모델을 독립적인 파일로 취급하는 대신, 모델 레지스트리는 이를 식별 가능하고 추적 가능하며 재사용 가능한 엔지니어링 자산(Engineering Asset)으로 관리한다.

전통적인 기계 학습 워크플로(Workflow)에서는 학습된 모델이 로컬 디렉터리(Local Directory), 공유 저장 시스템(Shared Storage System) 또는 독립적인 실험 환경(Experiment Environment)에 저장되는 경우가 많다. 실험과 배포된 모델의 수가 증가함에 따라 올바른 모델을 식별하는 작업은 점점 어려워진다. 모델 레지스트리는 권한을 부여받은 사용자와 자동화된 파이프라인(Automated Pipeline)이 모델을 검색하고 가져올 수 있는 통합 저장소(Unified Repository)를 제공하여 이러한 문제를 해결한다.

모델 레지스트리의 기본 구성 요소에는 모델 식별자(Model Identifier), 버전 정보(Version Information), 아티팩트 참조(Artifact Reference), 메타데이터(Metadata), 수명 주기 상태(Lifecycle Status) 및 접근 권한(Access Permission)이 포함된다. 등록된 각각의 모델은 특정 응용 분야 또는 예측 목표와 관련된 논리적 기계 학습 자산(Logical Machine Learning Asset)을 나타낸다. 개별 버전은 서로 다른 데이터셋, 알고리즘, 구성 또는 최적화 전략을 사용하여 생성된 특정 학습 인스턴스(Trained Instance)를 나타낸다.

모델 아티팩트(Model Artifact)는 등록된 기계 학습 모델에서 실행하거나 로드할 수 있는 구성 요소를 의미한다. 이러한 아티팩트에는 직렬화된 모델 객체(Serialized Model Object), 신경망 가중치(Neural Network Weight), 계산 그래프(Computational Graph), 전처리 파이프라인(Preprocessing Pipeline), 토크나이저(Tokenizer) 및 구성 파일(Configuration File)이 포함될 수 있다. 구현 방식에 따라 레지스트리는 이러한 아티팩트를 직접 저장하거나 외부 객체 저장소(Object Storage) 및 전용 아티팩트 저장소(Artifact Repository)에 대한 참조를 유지할 수 있다.

메타데이터 관리(Metadata Management)는 등록된 모델을 이해하고 평가하는 데 필요한 맥락 정보를 제공한다. 일반적인 메타데이터에는 학습 데이터셋 식별자(Training Dataset Identifier), 하이퍼파라미터(Hyperparameter), 평가 지표(Evaluation Metric), 프레임워크 버전(Framework Version), 학습 타임스탬프(Training Timestamp), 하드웨어 구성(Hardware Configuration) 및 소스 코드 참조(Source Code Reference)가 포함된다. 포괄적인 메타데이터는 엔지니어가 모델의 동작을 조사하고 특정 모델이 운영 요구사항(Operational Requirement)을 충족하는지 판단할 수 있도록 지원한다.

모델 계보(Model Lineage)는 등록된 모델과 해당 모델의 생성에 사용된 자원 사이의 관계를 설명한다. 레지스트리는 각각의 모델 버전을 원본 학습 실험(Training Experiment), 데이터셋 스냅샷(Dataset Snapshot), 특징 공학 파이프라인(Feature Engineering Pipeline) 및 소스 코드 리비전(Source Code Revision)과 연결할 수 있다. 이러한 관계를 유지하면 재현성(Reproducibility)이 강화되며, 엔지니어링 팀은 연속적인 모델 세대 사이에서 발생하는 예상치 못한 성능 변화를 조사할 수 있다.

수명 주기 상태 관리(Lifecycle Status Management)는 조직이 실험 모델(Experimental Model)을 검증된 모델(Validated Model), 승인된 모델(Approved Model), 배포된 모델(Deployed Model) 및 폐기된 모델(Retired Model)과 구분할 수 있도록 한다. 이러한 상태는 태그(Tag), 별칭(Alias), 승인 기록(Approval Record) 또는 전용 워크플로 메타데이터(Workflow Metadata)를 통해 표현될 수 있다. 명시적인 수명 주기 정보는 실험 모델이 의도하지 않게 운영 환경에 진입하는 것을 방지하고 개발 환경과 운영 환경 사이의 통제된 전환(Controlled Transition)을 확립한다.

실험 추적 시스템(Experiment Tracking System)과의 통합을 통해 유망한 모델을 완료된 학습 실행(Training Run)으로부터 직접 등록할 수 있다. 평가 결과(Evaluation Result), 모델 아티팩트 및 실험 식별자(Experiment Identifier)를 자동으로 전송함으로써 수동 문서화 작업과 관리상의 오류를 줄일 수 있다. 모델 등록(Model Registration)이 반드시 운영 준비 완료(Production Readiness)를 의미하는 것은 아니며, 배포가 승인되기 전에 추가적인 검증 및 승인 절차가 요구될 수 있다.

자동화된 학습 파이프라인(Automated Training Pipeline)은 응용 프로그래밍 인터페이스(Application Programming Interface, API)를 통해 모델 레지스트리와 통신할 수 있다. 학습과 초기 평가가 완료되면 파이프라인은 생성된 모델을 등록하고 관련 메타데이터를 첨부한다. 이후 검증 프로세스(Validation Process)는 등록된 아티팩트를 가져와 추가적인 테스트를 수행한다. 이러한 아키텍처(Architecture)는 모델 생성과 배포 의사결정을 분리하면서 일관된 수명 주기 자동화(Lifecycle Automation)를 지원한다.

배포 시스템(Deployment System)은 승인된 모델 아티팩트에 대한 공식적인 정보 출처(Authoritative Source)로 모델 레지스트리를 활용한다. 배포 파이프라인(Deployment Pipeline)은 수동으로 관리되는 파일 경로를 통해 모델을 선택하는 대신 등록된 모델 식별자, 불변 버전(Immutable Version) 또는 통제된 별칭(Controlled Alias)을 통해 배포 대상 모델을 식별한다. 이러한 접근 방식은 클라우드 플랫폼(Cloud Platform), 온프레미스 인프라(On-Premises Infrastructure), 컨테이너화 환경(Containerized Environment) 및 자원이 제한된 엣지 장치(Edge Device) 전반에서 배포 일관성(Deployment Consistency)을 향상시킨다.

모델 시그니처(Model Signature)는 등록된 모델에서 요구되는 입력 및 출력 인터페이스(Input and Output Interface)를 정의한다. 여기에는 텐서 차원(Tensor Dimension), 특징 이름(Feature Name), 데이터 유형(Data Type), 예측 구조(Prediction Structure) 및 기타 호환성 요구사항(Compatibility Requirement)이 포함될 수 있다. 이러한 인터페이스를 기록하면 배포 시스템이 호환되지 않는 입력을 감지할 수 있으며, 모델을 추론 서비스(Inference Service), 응용 소프트웨어(Application Software) 또는 자동화된 의사결정 파이프라인(Automated Decision Pipeline)에 통합할 때 발생하는 통합 오류(Integration Failure)를 방지할 수 있다.

보안(Security)과 접근 제어(Access Control)는 레지스트리 아키텍처의 필수 구성 요소이다. 데이터 과학자(Data Scientist)에게는 실험 모델을 등록할 수 있는 권한이 부여될 수 있으며, 지정된 검토자(Reviewer)는 배포 후보 모델을 승인하고 운영 서비스(Production Service)에는 제한된 모델 조회 권한이 부여된다. 인증(Authentication), 인가(Authorization), 아티팩트 무결성 검증(Artifact Integrity Verification) 및 활동 로깅(Activity Logging)은 무단 변경을 줄이고 운영 책임성(Operational Accountability)을 강화한다.

모델 레지스트리는 다양한 전문 분야로 구성된 엔지니어링 팀(Multidisciplinary Engineering Team) 사이의 협업도 지원한다. 데이터 과학자, 기계 학습 엔지니어(Machine Learning Engineer), 인프라 전문가(Infrastructure Specialist), 응용 프로그램 개발자(Application Developer) 및 거버넌스 담당자(Governance Personnel)는 사용 가능한 모델에 대한 일관된 정보에 접근할 수 있다. 공유 문서(Shared Documentation), 표준화된 명명 규칙(Standardized Naming Convention), 검색 가능한 메타데이터 및 소유권 기록(Ownership Record)은 의사소통 부담을 줄이고 개발 전반의 업무 조율을 향상시킨다.

대표적인 모델 레지스트리 구현 사례에는 MLflow Model Registry, Amazon SageMaker Model Registry, Google Vertex AI Model Registry 및 Azure Machine Learning의 모델 관리 서비스(Model Management Service)가 포함된다. 각 시스템의 아키텍처와 지원 기능에는 차이가 있지만, 이러한 시스템은 공통적으로 모델 아티팩트 구성, 메타데이터 관리, 모델 버전 추적(Model Version Tracking) 및 등록된 자산을 운영 기계 학습 워크플로(Operational Machine Learning Workflow)와 통합하기 위한 메커니즘(Mechanism)을 제공한다.

효과적인 모델 레지스트리는 궁극적으로 신뢰성과 확장성을 갖춘 기계 학습 운영(Machine Learning Operations, MLOps)을 위한 조직적 기반(Organizational Foundation)을 제공한다. 모델 아티팩트를 실험 이력(Experiment History), 검증 증거(Validation Evidence), 배포 참조(Deployment Reference) 및 수명 주기 정보와 연결함으로써 독립적으로 학습된 모델을 체계적으로 관리되는 운영 자산(Production Asset)으로 전환한다. 이러한 기반은 모델 버전 관리(Model Versioning), 검증(Validation), 거버넌스(Governance), 규정 준수(Compliance), 모델 폐기(Model Retirement) 및 종단 간 수명 주기 자동화(End-to-End Lifecycle Automation)를 지원한다.

## 05.02 Model Versioning [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 버전 관리(Model Versioning)는 기계 학습 모델(Machine Learning Model)의 전체 운영 수명 주기(Operational Lifecycle)에 걸쳐 서로 다른 버전을 식별, 추적, 보존 및 관리하기 위한 체계적인 접근 방식이다. 기존 소프트웨어와 달리 기계 학습 모델은 학습 데이터(Training Data), 알고리즘(Algorithm), 하이퍼파라미터(Hyperparameter) 및 계산 환경(Computational Environment)의 변화를 통해 발전한다. 모델 버전 관리는 이러한 변화가 운영 시스템(Production System) 내에서 추적 가능하고 재현 가능하며 관리 가능한 상태로 유지되도록 보장한다.

모델 버전 관리의 주요 목적은 등록된 모든 모델 인스턴스(Model Instance)에 고유한 식별 정보(Unique Identity)를 부여하는 것이다. 각 버전은 학습된 파라미터(Trained Parameter), 모델 아키텍처(Model Architecture), 전처리 로직(Preprocessing Logic) 및 관련 구성 정보(Configuration Information)의 특정 조합을 나타낸다. 고유한 버전 식별자(Version Identifier)를 할당하면 엔지니어링 팀이 실험 모델(Experimental Model), 배포 후보 모델(Deployment Candidate), 활성 운영 모델(Active Production Model) 및 이전에 배포된 대체 모델을 구분할 수 있다.

모델 버전 관리는 기계 학습 모델의 동작이 구현 코드와 학습된 파라미터 모두에 의존한다는 점에서 기존 소스 코드 버전 관리(Source Code Versioning)와 차이가 있다. 동일한 소스 코드라도 학습 데이터셋(Training Dataset), 난수 시드(Random Seed) 또는 최적화 구성(Optimization Configuration)이 변경되면 서로 다른 모델이 생성될 수 있다. 따라서 효과적인 버전 관리는 소스 코드 관리를 넘어 모델 아티팩트(Model Artifact), 데이터셋 참조(Dataset Reference), 학습 환경(Training Environment) 및 평가 결과(Evaluation Result)까지 포함해야 한다.

모델 버전은 이상적으로 특정 학습 실행(Training Execution)과 연결된 불변 아티팩트(Immutable Artifact)를 나타내야 한다. 버전이 등록되면 해당 모델의 기본 파라미터와 실행 가능한 구성 요소(Executable Component)를 기록 없이 덮어쓰지 않아야 한다. 예측 동작(Prediction Behavior)에 영향을 미치는 모든 변경은 새로운 버전을 생성해야 한다. 이러한 원칙은 이력의 일관성(Historical Consistency)을 유지하고 연속적인 모델 세대(Model Generation) 사이에서 신뢰할 수 있는 비교를 가능하게 한다.

버전 식별 전략(Version Identification Strategy)은 순차 정수(Sequential Integer), 의미적 버전 관리 규칙(Semantic Versioning Convention), 타임스탬프(Timestamp) 또는 콘텐츠 기반 해시(Content-Based Hash)를 활용할 수 있다. 순차 식별자(Sequential Identifier)는 간단한 시간순 추적(Chronological Tracking)을 제공하며, 의미적 버전 관리는 주요 아키텍처 변경, 소규모 개선 및 호환성을 유지하는 수정 사항을 전달할 수 있다. 콘텐츠 기반 식별자(Content-Based Identifier)는 모델의 식별 정보를 아티팩트의 실제 내용과 연결함으로써 추가적인 무결성 보장(Integrity Guarantee)을 제공한다.

모델 레지스트리(Model Registry)는 모델 버전을 구성하고 조회하기 위한 중앙 집중식 인프라(Centralized Infrastructure)를 제공한다. 등록된 각 모델은 서로 다른 실험, 학습 구성(Training Configuration) 및 운영 목표(Operational Objective)와 관련된 여러 버전을 포함할 수 있다. 레지스트리는 해당 아티팩트와 메타데이터(Metadata)에 대한 참조를 유지하여 권한을 부여받은 사용자와 자동화된 파이프라인(Automated Pipeline)이 수동으로 관리되는 저장 경로(Storage Path)에 의존하지 않고 특정 버전을 가져올 수 있도록 한다.

데이터 버전 관리(Data Versioning)는 학습 데이터가 학습된 모델의 동작에 직접적인 영향을 미치기 때문에 모델 버전 관리와 밀접하게 연결된다. 각 모델 버전은 학습 과정에서 사용된 데이터셋 스냅샷(Dataset Snapshot), 전처리 구성(Preprocessing Configuration) 및 특징 정의(Feature Definition)를 참조해야 한다. 이러한 관계를 유지하면 엔지니어는 관찰된 성능 차이가 데이터 분포(Data Distribution), 모델 아키텍처 또는 최적화 절차(Optimization Procedure)의 변화에서 비롯되었는지 판단할 수 있다.

환경 버전 관리(Environmental Versioning)는 모델이 개발된 계산 조건(Computational Condition)까지 추적성(Traceability)을 확장한다. 프레임워크 버전(Framework Version), 의존성 패키지(Dependency Package), 운영체제(Operating System), 하드웨어 구성(Hardware Configuration) 및 컨테이너 이미지(Container Image)는 학습과 추론 동작(Inference Behavior)에 영향을 미칠 수 있다. 이러한 의존성을 모델 버전과 함께 기록하면 재현성(Reproducibility)이 향상되고 서로 다른 실행 환경(Execution Environment) 사이에서 모델을 이전할 때 발생하는 호환성 문제(Compatibility Issue)를 줄일 수 있다.

모델 계보(Model Lineage)는 모델 버전과 해당 모델의 생성에 사용된 원본 자원(Originating Resource) 사이에 추적 가능한 관계를 구축한다. 새롭게 등록된 버전은 이전 모델, 특정 학습 실험(Training Experiment) 또는 미세 조정 작업(Fine-Tuning Operation)과 연결될 수 있다. 이러한 관계를 보존하면 엔지니어링 팀은 모델 개발 이력(Model Development History)을 재구성하고 성능 퇴행(Performance Regression)을 조사하며, 관찰된 동작 차이를 유발한 기술적 변경 사항을 식별할 수 있다.

버전 비교(Version Comparison)는 모델 수명 주기 관리(Model Lifecycle Management)의 중요한 구성 요소이다. 엔지니어링 팀은 표준화된 데이터셋(Standardized Dataset), 평가 지표(Evaluation Metric), 강건성 테스트(Robustness Test) 및 운영 벤치마크(Operational Benchmark)를 활용하여 연속적인 모델 버전을 평가한다. 새로운 버전이 의미 있는 개선을 제공하는지 판단하기 위해서는 예측 성능(Predictive Performance)뿐만 아니라 추론 지연 시간(Inference Latency), 메모리 사용량(Memory Consumption), 계산 효율성(Computational Efficiency) 및 응용 분야별 제약 조건(Application-Specific Constraint)을 함께 고려해야 한다.

배포 파이프라인(Deployment Pipeline)은 일관된 운영 동작(Operational Behavior)을 보장하기 위해 명시적으로 식별된 모델 버전을 가져와야 한다. 챔피언(Champion), 후보(Candidate) 또는 운영(Production)과 같은 별칭(Alias)은 모델 선택을 단순화할 수 있지만, 이러한 참조는 시간에 따라 변경될 수 있다. 배포 매니페스트(Deployment Manifest)와 운영 로그(Operational Log)에 실제로 선택된 정확한 버전을 기록하면 개별 추론 서비스(Inference Service)를 해당 등록 모델 아티팩트까지 추적할 수 있다.

모델 버전 관리는 새롭게 배포된 모델에서 예상치 못한 동작이 발생할 때 통제된 롤백(Controlled Rollback)도 지원한다. 운영 모델의 업데이트로 인해 정확도 저하(Accuracy Degradation), 과도한 지연 시간(Excessive Latency) 또는 운영 불안정성(Operational Instability)이 발생하면 배포 시스템은 이전에 검증된 버전을 복원할 수 있다. 효과적인 롤백을 위해서는 모델 가중치(Model Weight)만 보존하는 것이 아니라 호환 가능한 모델 아티팩트, 전처리 구성 요소(Preprocessing Component), 실행 환경 의존성(Runtime Dependency) 및 배포 구성(Deployment Configuration)도 함께 유지해야 한다.

지속적 학습(Continuous Learning)은 예약된 재학습(Scheduled Retraining), 점진적 학습(Incremental Learning) 또는 온라인 학습(Online Learning)을 통해 모델이 빈번하게 업데이트될 수 있으므로 추가적인 버전 관리 요구사항을 발생시킨다. 자동화된 파이프라인은 식별 가능한 체크포인트(Checkpoint)를 설정하고 적절한 간격으로 승인된 모델 스냅샷(Model Snapshot)을 등록해야 한다. 이러한 접근 방식은 모델 발전 이력(Model Evolution History)에 대한 의미 있는 기록을 보존하면서 추적성 요구사항과 저장 비용(Storage Cost), 운영 복잡성(Operational Complexity) 사이의 균형을 유지한다.

버전 보존 정책(Version Retention Policy)은 과거 모델과 관련 아티팩트를 얼마나 오랫동안 사용할 수 있는 상태로 유지할 것인지 결정한다. 모든 중간 학습 체크포인트(Intermediate Training Checkpoint)를 무기한 유지하면 상당한 저장 비용과 관리 비용(Administrative Cost)이 발생할 수 있다. 조직은 활성 운영 시스템에 필요한 버전을 보호하면서 배포 이력(Deployment History), 재현성 요구사항(Reproducibility Requirement), 롤백 기능(Rollback Capability), 규제 의무(Regulatory Obligation) 및 사업 관련성(Business Relevance)을 기반으로 보존 규칙(Retention Rule)을 정의해야 한다.

모델 버전 관리는 궁극적으로 통제 가능하고 재현 가능한 기계 학습 운영(Machine Learning Operations, MLOps)을 위한 기반을 구축한다. 일관된 식별 정보, 불변 아티팩트, 맥락적 메타데이터(Contextual Metadata) 및 추적 가능한 개발 이력(Traceable Development History)을 유지함으로써 조직은 운영 신뢰성(Operational Reliability)을 저하시키지 않고 모델의 발전을 관리할 수 있다. 이러한 기능은 체계적인 모델 검증(Model Validation), 승인(Approval), 배포(Deployment), 거버넌스(Governance), 감사(Auditing), 모델 폐기(Model Retirement) 및 지속적인 수명 주기 개선(Continuous Lifecycle Improvement)을 지원한다.

## 05.03 Model Validation and Approval [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 검증 및 승인(Model Validation and Approval)은 기계 학습 수명 주기(Machine Learning Lifecycle) 내에서 중요한 제어 메커니즘(Control Mechanism)을 구성하며, 학습된 모델이 운영 환경에 진입하기 전에 사전에 정의된 기술적, 운영적 및 조직적 요구사항을 충족하도록 보장한다. 모델 학습(Model Training)이 예측 성능(Predictive Performance)의 최적화에 집중하는 반면, 검증은 생성된 모델이 의도된 응용 분야에 적합한지를 판단하고, 승인은 배포에 대한 공식적인 권한 부여(Formal Authorization)를 확립한다.

모델 검증(Model Validation)은 학습 및 하이퍼파라미터 최적화(Hyperparameter Optimization) 과정에서 수행되는 평가의 범위를 넘어선다. 학습 단계 평가(Training-Stage Evaluation)는 주로 모델 선택(Model Selection)을 지원하는 반면, 수명 주기 검증(Lifecycle Validation)은 등록된 특정 모델 버전이 운영에 사용될 준비가 되었는지를 조사한다. 이러한 구분은 실험 결과가 우수하더라도 신뢰성(Reliability), 호환성(Compatibility) 또는 강건성(Robustness)이 충분하지 않은 모델이 운영 환경(Production Environment)에 도입되는 것을 방지한다.

검증 프로세스(Validation Process)는 응용 분야의 요구사항과 운영 제약 조건(Operational Constraint)을 기반으로 명시적인 수용 기준(Acceptance Criteria)을 설정하는 것에서 시작한다. 이러한 기준에는 최소 예측 정확도(Minimum Predictive Accuracy), 최대 추론 지연 시간(Maximum Inference Latency), 허용 오류율(Acceptable Error Rate), 메모리 사용량 제한(Memory Consumption Limit) 및 강건성 임계값(Robustness Threshold)이 포함될 수 있다. 검증 이전에 측정 가능한 요구사항(Measurable Requirement)을 정의하면 주관적인 의사결정을 줄이고 후보 모델을 비교하기 위한 일관된 기반을 확립할 수 있다.

독립적인 평가 데이터셋(Independent Evaluation Dataset)은 신뢰할 수 있는 모델 검증에서 필수적인 역할을 수행한다. 이러한 데이터셋은 실제 운영 조건(Operating Condition)을 반영하면서 학습 및 하이퍼파라미터 최적화 프로세스와 분리되어야 한다. 데이터 누출(Data Leakage), 중복 샘플(Duplicated Sample) 및 부적절한 데이터셋 분할(Dataset Partitioning)은 오해를 유발하는 성능 추정 결과를 생성할 수 있다. 신중한 데이터셋 구성(Dataset Construction)은 검증 결과가 일반화 능력(Generalization Capability)에 대한 의미 있는 증거를 제공하도록 보장한다.

예측 성능 검증(Predictive Performance Validation)은 모델이 관련 평가 시나리오(Evaluation Scenario) 전반에서 요구되는 정확도와 신뢰성을 달성하는지 조사한다. 분류 모델(Classification Model)은 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score) 및 보정 지표(Calibration Metric)를 사용하여 평가할 수 있으며, 회귀 모델(Regression Model)은 절대 오차(Absolute Error), 제곱 오차(Squared Error) 및 잔차 분석(Residual Analysis)이 필요할 수 있다. 평가 지표의 선택은 종합 성능 측정값(Aggregate Performance Measurement)에만 의존하지 않고 예측 오류가 초래하는 결과를 반영해야 한다.

강건성 검증(Robustness Validation)은 표준적인 학습 및 테스트 환경과 다른 조건에서 모델의 동작을 평가한다. 이러한 조건에는 잡음이 포함된 입력(Noisy Input), 누락된 특징(Missing Feature), 센서 성능 저하(Sensor Degradation), 분포 변화(Distribution Shift) 및 비정상적인 운영 시나리오(Unusual Operating Scenario)가 포함될 수 있다. 이러한 변화에 대한 모델의 반응을 평가하면 기존의 성능 테스트 과정에서 발견되지 않을 수 있는 취약점(Vulnerability)을 식별하고 더욱 안전한 운영 배포(Operational Deployment)를 지원할 수 있다.

운영 검증(Operational Validation)은 모델이 의도된 운영 인프라(Production Infrastructure) 내에서 효과적으로 작동할 수 있는지를 조사한다. 추론 지연 시간(Inference Latency), 처리량(Throughput), 메모리 활용률(Memory Utilization), 프로세서 자원 사용량(Processor Consumption) 및 하드웨어 호환성(Hardware Compatibility)은 실제 운영을 대표하는 작업 부하(Representative Workload)에서 평가되어야 한다. 우수한 예측 정확도를 가진 모델이라도 계산 요구사항(Computational Requirement)이 가용 인프라의 용량을 초과하거나 실시간 처리 제약 조건(Real-Time Processing Constraint)을 위반하면 배포에 적합하지 않을 수 있다.

인터페이스 및 통합 검증(Interface and Integration Validation)은 등록된 모델이 주변 소프트웨어 구성 요소(Software Component) 및 데이터 파이프라인(Data Pipeline)과의 호환성을 유지하도록 보장한다. 입력 스키마(Input Schema), 텐서 차원(Tensor Dimension), 특징 정의(Feature Definition), 전처리 변환(Preprocessing Transformation) 및 출력 형식(Output Format)은 응용 분야의 요구사항을 기준으로 검증되어야 한다. 이러한 검사는 의존성 불일치(Mismatched Dependency), 호환되지 않는 데이터 표현(Data Representation) 또는 모델 인터페이스의 예상치 못한 변경으로 발생하는 통합 오류(Integration Failure)를 줄인다.

비교 검증(Comparative Validation)은 후보 모델(Candidate Model)이 기존 운영 모델(Production Model) 또는 확립된 기준 모델(Baseline Model)과 비교하여 충분한 이점을 제공하는지 판단한다. 예측 성능의 개선은 계산 효율성(Computational Efficiency), 운영 안정성(Operational Stability) 및 응용 분야별 위험(Application-Specific Risk)과 함께 고려되어야 한다. 후보 모델이 특정 평가 데이터셋에서 더 높은 정확도를 달성했다는 이유만으로 자동으로 승인을 받아서는 안 된다.

자동화된 검증 파이프라인(Automated Validation Pipeline)은 새로운 모델 버전이 등록될 때마다 조직이 표준화된 테스트(Standardized Test)를 실행할 수 있도록 한다. 이러한 파이프라인은 모델 아티팩트(Model Artifact)를 가져오고, 메타데이터(Metadata)를 검증하며, 성능을 평가하고 구조화된 검증 보고서(Structured Validation Report)를 생성한다. 지속적 통합(Continuous Integration) 및 지속적 전달(Continuous Delivery) 워크플로와의 통합을 통해 검증에 실패한 모델이 승인 없이 다음 단계로 진행하는 것을 차단하면서 반복적인 수동 테스트와 일관되지 않은 평가 관행을 줄일 수 있다.

모델 승인(Model Approval)은 검증된 모델이 배포 단계로 진행할 수 있는지에 대한 공식적인 의사결정(Formal Decision)을 확립한다. 승인 워크플로(Approval Workflow)에는 자동화된 정책 검사(Automated Policy Check), 지정된 기술 검토자(Technical Reviewer), 분야별 전문가(Domain Specialist) 또는 거버넌스 담당자(Governance Personnel)가 참여할 수 있다. 요구되는 감독 수준(Level of Oversight)은 응용 분야의 복잡성, 운영 위험(Operational Risk) 및 조직 정책(Organizational Policy)을 반영해야 하며, 일반적으로 위험도가 높은 시스템일수록 더욱 포괄적인 검토 절차(Review Procedure)가 요구된다.

승인 결정(Approval Decision)은 일반적인 모델 이름이나 변경 가능한 참조(Mutable Reference)가 아니라 특정 불변 모델 버전(Immutable Model Version)과 연결되어야 한다. 모델 레지스트리(Model Registry)는 승인 상태(Approval Status), 검토자 식별 정보(Reviewer Identity), 검증 결과(Validation Result), 의사결정 타임스탬프(Decision Timestamp) 및 적용 가능한 제한 사항(Applicable Restriction)을 기록할 수 있다. 이러한 기록을 유지하면 책임성(Accountability)이 확립되며, 배포 파이프라인(Deployment Pipeline)이 관련 수용 요구사항을 충족한 모델 아티팩트만 가져오도록 보장할 수 있다.

조건부 승인(Conditional Approval)은 모델이 핵심 요구사항을 충족하지만 실제 운영 조건에서 추가적인 증거가 필요한 경우에 적합할 수 있다. 섀도 배포(Shadow Deployment), 카나리 배포(Canary Deployment) 및 통제된 A/B 테스트(Controlled A/B Testing)는 제한 없는 운영 환경에서 사용되기 전에 보충적인 정보를 제공할 수 있다. 이러한 승인은 명시적인 운영 범위(Operational Boundary), 모니터링 요구사항(Monitoring Requirement), 상위 대응 절차(Escalation Procedure) 및 배포를 중단하거나 이전 상태로 복원하기 위한 조건을 정의해야 한다.

검증 및 승인은 운영 조건, 데이터 분포(Data Distribution) 및 조직의 요구사항이 변화할 수 있기 때문에 반드시 영구적인 의사결정을 의미하지는 않는다. 중대한 모델 변경(Model Modification), 새롭게 발견된 취약점 또는 배포 환경(Deployment Environment)의 변화는 새로운 검증을 요구할 수 있다. 재검증 정책(Revalidation Policy)을 수립하면 이전에 승인된 모델이 전체 운영 수명 주기(Operational Lifecycle)에 걸쳐 적용 가능한 요구사항을 지속적으로 충족하도록 보장할 수 있다.

효과적인 모델 검증 및 승인 프레임워크(Model Validation and Approval Framework)는 모델 배포를 비공식적인 엔지니어링 활동에서 통제된 증거 기반 운영 프로세스(Evidence-Based Operational Process)로 전환한다. 표준화된 평가(Standardized Evaluation), 자동화된 품질 관문(Automated Quality Gate), 문서화된 승인 결정(Documented Approval Decision) 및 적절한 인간 감독(Human Oversight)을 결합함으로써 조직은 개발 효율성(Development Efficiency)을 유지하면서 배포 위험(Deployment Risk)을 줄일 수 있다. 이러한 메커니즘은 모델 거버넌스(Model Governance), 규정 준수(Compliance), 감사(Auditing) 및 지속 가능한 기계 학습 운영(Sustainable MLOps)을 위한 필수적인 기반을 제공한다.

## 05.04 Model Governance

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 거버넌스(Model Governance)는 기계 학습 모델(Machine Learning Model)의 개발, 배포, 운영 및 폐기를 관리하는 정책(Policy), 책임(Responsibility), 프로세스(Process) 및 제어 메커니즘(Control Mechanism)으로 구성된 구조화된 프레임워크(Structured Framework)이다. 주요 목적은 모델이 전체 운영 수명 주기(Operational Lifecycle)에 걸쳐 조직의 목표(Organizational Objective), 기술 표준(Technical Standard), 윤리적 원칙(Ethical Principle) 및 적용 가능한 규제 요구사항(Regulatory Requirement)에 부합하도록 보장하는 것이다.

기존의 소프트웨어 거버넌스(Software Governance)와 달리 모델 거버넌스는 기계 학습 시스템의 동적 특성(Dynamic Nature)과 확률적 특성(Probabilistic Nature)을 고려해야 한다. 모델의 동작은 학습 데이터(Training Data), 학습된 파라미터(Learned Parameter), 계산 환경(Computational Environment) 및 변화하는 운영 조건(Operating Condition)에 의존한다. 따라서 거버넌스 프레임워크(Governance Framework)는 지속적 학습 프로세스(Continuous Learning Process) 전반에서 모델의 발전을 제어하고, 불확실성(Uncertainty)을 평가하며, 운영 위험(Operational Risk)을 관리하고, 책임성(Accountability)을 유지하기 위한 메커니즘을 구축해야 한다.

조직적 책임성(Organizational Accountability)은 모델 거버넌스의 기본 구성 요소이다. 모든 운영 모델(Production Model)에는 개발, 검증, 배포, 모니터링 및 유지보수를 담당하는 명확하게 식별된 모델 소유자(Model Owner)가 존재해야 한다. 명시적인 역할과 책임(Roles and Responsibilities)을 확립하면 운영 사고(Operational Incident)가 발생했을 때 책임의 모호성을 줄이고, 기술적 의사결정(Technical Decision)이 조직 정책(Organizational Policy) 및 사업 목표(Business Objective)와 지속적으로 연결되도록 보장할 수 있다.

모델 인벤토리 관리(Model Inventory Management)는 조직에 기계 학습 자산(Machine Learning Asset)에 대한 포괄적인 가시성(Visibility)을 제공한다. 중앙 집중식 모델 레지스트리(Centralized Model Registry)는 모델 소유권(Model Ownership), 등록된 버전(Registered Version), 의도된 응용 분야(Intended Application), 배포 위치(Deployment Location) 및 수명 주기 상태(Lifecycle Status)에 관한 정보를 유지할 수 있다. 정확한 인벤토리를 유지하면 거버넌스 팀은 승인되지 않은 모델(Unauthorized Model)을 식별하고, 운영 의존성(Operational Dependency)을 평가하며, 수명 주기 관리 활동을 조율할 수 있다.

위험 분류(Risk Classification)는 조직이 모델 실패(Model Failure)로 인해 발생할 수 있는 잠재적 결과에 비례하여 거버넌스 제어(Governance Control)를 적용할 수 있도록 한다. 영향도가 낮은 추천 기능을 지원하는 모델에는 비교적 간소한 감독(Lightweight Oversight)이 요구될 수 있다. 반면 금융 의사결정(Financial Decision), 의료 서비스(Healthcare Service), 산업 자동화(Industrial Automation) 또는 안전 필수 운영(Safety-Critical Operation)에 영향을 미치는 모델에는 광범위한 검증, 공식 승인(Formal Approval), 지속적 모니터링(Continuous Monitoring) 및 문서화된 인간 감독(Documented Human Supervision)이 요구될 수 있다.

데이터 거버넌스(Data Governance)는 학습 데이터의 품질(Quality), 출처(Origin) 및 허용된 사용 범위(Permitted Use)가 모델의 동작에 직접적인 영향을 미치기 때문에 모델 거버넌스와 밀접하게 연결된다. 거버넌스 정책(Governance Policy)은 데이터셋 출처 이력(Dataset Provenance), 데이터 품질(Data Quality), 개인정보 보호(Privacy Protection), 접근 권한(Access Permission) 및 보존 기간(Retention Period)에 대한 요구사항을 확립해야 한다. 이러한 제어는 승인되지 않은 데이터 사용을 방지하고 편향되거나 불완전하거나 부적절하게 수집된 학습 정보와 관련된 위험을 줄이는 데 도움이 된다.

모델 문서화(Model Documentation)는 책임 있는 모델 관리(Responsible Model Management)에 필요한 기술적 및 운영적 맥락을 제공한다. 문서에는 모델 카드(Model Card), 의도된 사용 사례(Intended Use Case), 아키텍처 설명(Architectural Description), 학습 방법론(Training Methodology), 평가 결과(Evaluation Result), 알려진 한계(Known Limitation) 및 운영 제한 사항(Operational Restriction)이 포함될 수 있다. 표준화된 문서화(Standardized Documentation)는 엔지니어링 팀과 거버넌스 담당자 사이의 의사소통을 개선하고 모델 적합성(Model Suitability)에 대한 충분한 정보 기반의 의사결정을 지원한다.

모델 검증 및 승인 메커니즘(Model Validation and Approval Mechanism)은 거버넌스 정책을 실제로 집행 가능한 운영 제어(Enforceable Operational Control)로 전환한다. 조직은 측정 가능한 수용 기준(Measurable Acceptance Criteria), 표준화된 평가 절차(Standardized Evaluation Procedure) 및 명확하게 정의된 승인 권한(Approval Authority)을 확립해야 한다. 자동화된 품질 관문(Automated Quality Gate)과 문서화된 인간 검토(Documented Human Review)는 등록된 모델 버전이 운영 환경으로 진행하거나 확대된 운영 권한(Operational Permission)을 부여받기 전에 적용 가능한 요구사항을 충족하도록 보장하는 데 도움이 된다.

공정성(Fairness)과 투명성(Transparency)은 기계 학습 모델이 개인, 공동체 또는 조직의 의사결정에 영향을 미치는 경우 중요한 고려사항이다. 거버넌스 프레임워크는 잠재적 편향(Potential Bias)을 식별하고, 관련 인구 집단(Population Group) 전반의 성능을 평가하며, 모델의 한계를 전달하기 위한 절차를 확립해야 한다. 설명 가능성 기법(Explainability Technique)은 모델의 동작을 이해하기 위한 추가적인 증거를 제공할 수 있지만, 이러한 기법만으로 공정성이나 신뢰성(Reliability)을 보장할 수는 없다.

보안 거버넌스(Security Governance)는 승인되지 않은 접근(Unauthorized Access), 변경(Modification), 공개(Disclosure) 및 운영상 오용(Operational Misuse)으로부터 기계 학습 자산을 보호한다. 접근 제어 정책(Access Control Policy), 아티팩트 무결성 검증(Artifact Integrity Verification), 안전한 저장소(Secure Storage), 의존성 관리(Dependency Management) 및 활동 로깅(Activity Logging)은 등록된 모델을 보호하는 데 기여한다. 거버넌스 절차는 데이터 오염 공격(Data Poisoning), 적대적 입력(Adversarial Input), 모델 추출(Model Extraction) 및 침해된 학습 파이프라인(Compromised Training Pipeline)을 포함한 모델 특화 위협(Model-Specific Threat)도 다루어야 한다.

지속적 모니터링(Continuous Monitoring)은 모델 배포 이후에도 거버넌스 프레임워크가 효과적으로 유지되도록 한다. 성능 저하(Performance Degradation), 데이터 드리프트(Data Drift), 개념 드리프트(Concept Drift), 예상치 못한 예측 패턴(Unexpected Prediction Pattern) 및 운영 사고는 사전에 정의된 임계값(Predefined Threshold)을 기준으로 평가되어야 한다. 모니터링 결과는 조사(Investigation), 시정 조치(Corrective Action), 재학습(Retraining) 또는 재승인 절차(Renewed Approval Procedure)를 촉발할 수 있으며, 이를 통해 거버넌스가 일회성 관리 업무가 아닌 능동적인 운영 기능(Active Operational Function)으로 유지되도록 보장한다.

변경 관리(Change Management)는 모델과 이를 지원하는 인프라를 수정하기 위한 통제된 절차(Controlled Procedure)를 확립한다. 학습 데이터셋(Training Dataset), 모델 아키텍처(Model Architecture), 전처리 파이프라인(Preprocessing Pipeline), 의존성(Dependency) 또는 배포 구성(Deployment Configuration)에 대한 변경 사항은 잠재적 영향(Potential Impact)에 따라 문서화되고 평가되어야 한다. 버전 관리(Versioning), 검증(Validation), 승인(Approval) 및 롤백 메커니즘(Rollback Mechanism)은 의도하지 않은 운영 중단(Operational Disruption)을 줄이면서 통제된 모델 발전(Controlled Model Evolution)을 종합적으로 지원한다.

인간 감독(Human Oversight)은 자동화된 모델 의사결정(Automated Model Decision)이 상당한 불확실성 또는 중대한 결과를 수반하는 경우 추가적인 책임성 계층(Layer of Accountability)을 제공한다. 거버넌스 정책은 인간 개입(Human Intervention), 상위 대응(Escalation), 검토(Review) 또는 자동화된 운영의 중단(Suspension of Automated Operation)이 필요한 상황을 정의해야 한다. 효과적인 감독을 위해서는 적절한 권한(Appropriate Authority), 충분한 맥락 정보(Contextual Information) 및 필요한 경우 모델 출력을 무효화하거나 대체할 수 있는 실질적인 재정의 메커니즘(Override Mechanism)이 필요하다.

모델 폐기(Model Retirement) 역시 중요한 거버넌스 책임이다. 노후화되거나 더 이상 지원되지 않는 모델(Unsupported Model)은 불필요한 운영 위험을 초래할 수 있기 때문이다. 폐기 정책(Retirement Policy)은 모델의 운영 종료(Decommissioning), 의존 응용 프로그램(Dependent Application)의 이전, 필요한 과거 기록(Historical Record)의 보존 및 불필요한 접근 권한의 제거에 대한 기준을 확립해야 한다. 통제된 모델 폐기(Controlled Retirement)는 비활성 모델(Inactive Model)이 운영 인프라(Production Infrastructure) 내에서 의도하지 않게 사용 가능한 상태로 남아 있지 않도록 보장한다.

효과적인 모델 거버넌스 프레임워크(Model Governance Framework)는 조직 정책을 모델 레지스트리(Model Registry), 버전 관리(Version Management), 검증 파이프라인(Validation Pipeline), 모니터링 시스템(Monitoring System) 및 감사 메커니즘(Audit Mechanism)을 포함하는 실질적인 기계 학습 운영(Machine Learning Operations, MLOps) 기능과 통합한다. 거버넌스 제어를 모델 수명 주기(Model Lifecycle)에 직접 내재화함으로써 조직은 혁신(Innovation)과 책임성(Accountability), 운영 효율성(Operational Efficiency)과 위험 관리(Risk Management), 자동화된 의사결정(Automated Decision-Making)과 적절한 인간 감독 사이의 균형을 유지할 수 있다.

## 05.05 Compliance and Audit

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

규정 준수 및 감사(Compliance and Audit)는 기계 학습 수명 주기 관리(Machine Learning Lifecycle Management)의 필수 구성 요소로서, 모델이 적용 가능한 규제(Regulation), 조직 정책(Organizational Policy), 계약상 의무(Contractual Obligation) 및 기술 표준(Technical Standard)에 따라 개발, 배포 및 유지되도록 보장한다. 규정 준수(Compliance)는 기계 학습 시스템이 충족해야 하는 요구사항을 확립하는 반면, 감사(Audit)는 이러한 요구사항이 충족되었는지를 검증하기 위한 체계적인 프로세스(Systematic Process)를 제공한다.

기존 소프트웨어 시스템과 달리 기계 학습 응용 시스템(Machine Learning Application)은 데이터 의존성(Data Dependency), 확률적 동작(Probabilistic Behavior), 자동화된 의사결정(Automated Decision-Making) 및 지속적인 모델 발전(Continuous Model Evolution)과 관련된 규정 준수 문제를 발생시킨다. 초기 요구사항을 충족한 모델이라도 운영 조건(Operating Condition)이나 규제 요구 수준(Regulatory Expectation)이 변화함에 따라 부적합해질 수 있다. 따라서 규정 준수는 배포 이전에만 평가되는 것이 아니라 전체 수명 주기(Lifecycle)에 걸쳐 지속적으로 유지되어야 한다.

규제 요구사항(Regulatory Requirement)은 지리적 관할권(Geographical Jurisdiction), 산업 분야(Industry Sector), 응용 영역(Application Domain) 및 자동화된 의사결정의 잠재적 결과에 따라 달라진다. 의료(Healthcare), 금융 서비스(Financial Service), 제조(Manufacturing) 또는 공공 인프라(Public Infrastructure)에서 운영되는 기계 학습 시스템은 안전성(Safety), 개인정보 보호(Privacy), 투명성(Transparency) 및 책임성(Accountability)에 관한 서로 다른 의무를 적용받을 수 있다. 조직은 적용 가능한 요구사항을 식별하고 이를 측정 가능한 운영 제어(Measurable Operational Control)로 전환해야 한다.

데이터 규정 준수(Data Compliance)는 기계 학습 워크플로(Machine Learning Workflow) 전반에서 이루어지는 정보의 수집, 처리, 저장 및 활용을 다룬다. 조직은 학습 데이터셋(Training Dataset)이 합법적으로 획득되었는지, 그리고 의도된 사용 목적이 관련 권한(Permission), 라이선스 조건(Licensing Condition) 및 개인정보 보호 의무(Privacy Obligation)를 준수하는지 확인해야 한다. 데이터 출처 이력(Data Provenance), 접근 제한(Access Restriction), 보존 정책(Retention Policy) 및 삭제 절차(Deletion Procedure)는 책임 있는 데이터 관리(Responsible Data Management)를 입증하기 위한 필수적인 증거를 제공한다.

모델 규정 준수(Model Compliance)는 배포된 모델이 적용 가능한 기술적, 윤리적 및 운영적 요구사항을 충족한다는 사실을 조직이 입증하도록 요구한다. 응용 분야에 따라 이러한 요구사항에는 예측 신뢰성(Predictive Reliability), 강건성(Robustness), 공정성(Fairness), 설명 가능성(Explainability), 보안(Security) 및 인간 감독(Human Oversight)이 포함될 수 있다. 규정 준수 평가(Compliance Assessment)는 의도된 기능뿐만 아니라 예측 가능한 오용(Foreseeable Misuse)도 고려하여 모델이 명시적으로 정의되고 적절하게 통제된 범위 내에서 작동하도록 보장해야 한다.

감사 가능성(Auditability)은 기계 학습 시스템과 관련된 활동, 의사결정 및 기술적 변경 사항을 재구성하고 조사할 수 있는 능력을 의미한다. 감사 가능한 시스템(Auditable System)은 어떤 모델 버전이 배포되었는지, 어떻게 학습되었는지, 어떤 데이터셋이 사용되었는지, 그리고 누가 배포를 승인했는지를 식별할 수 있는 충분한 기록을 유지한다. 이러한 기능은 내부 조사(Internal Investigation), 외부 평가(External Assessment), 규제 검사(Regulatory Inspection) 및 운영 사고 분석(Operational Incident Analysis)을 지원한다.

감사 추적 기록(Audit Trail)은 모델 수명 주기(Model Lifecycle) 전반에서 발생하는 주요 활동에 대한 시간순 기록(Chronological Record)을 제공한다. 이러한 기록에는 모델 등록 이벤트(Model Registration Event), 버전 변경(Version Change), 검증 결과(Validation Result), 승인 결정(Approval Decision), 배포 작업(Deployment Action), 구성 변경(Configuration Modification) 및 접근 시도(Access Attempt)가 포함될 수 있다. 감사 추적 기록에는 승인되지 않은 변경을 방지하고 기록된 증거의 신뢰성을 유지하기 위해 신뢰할 수 있는 타임스탬프(Timestamp), 인증된 식별 정보(Authenticated Identity) 및 무결성 보호(Integrity Protection)가 포함되어야 한다.

모델 레지스트리(Model Registry)는 모델 자산(Model Asset)과 관련 메타데이터(Metadata)에 대한 중앙 집중식 기록(Centralized Record)을 유지함으로써 규정 준수 및 감사 활동을 위한 중요한 인프라 역할을 수행한다. 등록된 각 모델 버전은 학습 실험(Training Experiment), 데이터셋 스냅샷(Dataset Snapshot), 평가 보고서(Evaluation Report), 승인 기록(Approval Record) 및 배포 이력(Deployment History)을 참조할 수 있다. 이러한 관계를 통해 감사 담당자(Auditor)는 모델 계보(Model Lineage)를 조사하고 운영 모델이 적절하게 승인된 아티팩트(Authorized Artifact)와 일치하는지 검증할 수 있다.

문서 관리(Documentation Management)는 모델 개발 및 운영 동작을 이해하는 데 필요한 정보를 보존함으로써 규정 준수를 지원한다. 모델 카드(Model Card), 데이터셋 문서(Dataset Documentation), 위험 평가(Risk Assessment), 검증 보고서(Validation Report) 및 배포 명세서(Deployment Specification)는 시스템의 기능과 한계에 대한 상호 보완적인 증거(Complementary Evidence)를 제공한다. 기록된 정보와 실제 배포된 모델의 동작 사이에 불일치가 발생하지 않도록 문서는 실제 모델 버전 및 운영 구성(Operational Configuration)과 동기화된 상태로 유지되어야 한다.

자동화된 규정 준수 검사(Automated Compliance Check)는 조직이 규제 및 정책 요구사항을 기계 학습 운영(Machine Learning Operations, MLOps) 파이프라인에 직접 통합할 수 있도록 한다. 이러한 검사는 배포를 허용하기 전에 필수 메타데이터(Mandatory Metadata), 승인된 데이터 출처(Approved Data Source), 보안 구성(Security Configuration), 평가 임계값(Evaluation Threshold) 및 권한 부여 기록(Authorization Record)을 검증할 수 있다. 자동화된 집행(Automated Enforcement)은 관리 부담(Administrative Overhead)을 줄이고 규정을 준수하지 않는 모델(Noncompliant Model)이 확립된 수명 주기 단계로 진행하는 것을 방지하는 데 도움이 된다.

내부 감사(Internal Audit)는 조직 정책과 운영 제어(Operational Control)가 기계 학습 프로젝트 전반에서 일관되게 구현되고 있는지를 평가한다. 감사 담당자는 대표적인 모델 버전을 조사하고, 승인 절차(Approval Procedure)를 검토하며, 모니터링 기록(Monitoring Record)을 검사하고, 접근 제어 메커니즘(Access Control Mechanism)의 효과성을 평가할 수 있다. 독립적인 검토(Independent Review)는 모델 개발 및 운영을 직접 담당하는 팀이 발견하지 못할 수 있는 취약점(Weakness)을 식별하는 데 도움이 된다.

외부 감사(External Audit)는 규제 기관(Regulatory Authority), 인증 기관(Certification Organization), 고객(Customer) 또는 독립 평가 기관(Independent Assessment Provider)에 의해 수행될 수 있다. 이러한 평가는 적용 가능한 요구사항이 충족되었음을 입증하는 구조화된 증거(Structured Evidence)를 요구하는 경우가 많다. 접근 가능하고 정확하며 적절하게 보호된 문서를 유지하면 조직은 분산된 운영 기록(Fragmented Operational Record)으로부터 과거 정보를 재구성할 필요 없이 감사 요청(Audit Request)에 효율적으로 대응할 수 있다.

지속적 규정 준수 모니터링(Continuous Compliance Monitoring)은 이전에 승인된 모델이 더 이상 적용 가능한 요구사항을 충족하지 못할 가능성에 대응한다. 데이터 분포(Data Distribution), 운영 환경(Operational Environment), 모델 동작(Model Behavior), 보안 취약점(Security Vulnerability) 또는 규제 의무(Regulatory Obligation)의 변화는 새로운 규정 준수 위험(Compliance Risk)을 발생시킬 수 있다. 모니터링 시스템(Monitoring System)은 관련 기준 이탈(Deviation)을 식별하고 필요한 경우 조사, 시정 조치(Corrective Action), 재검증(Renewed Validation) 또는 일시적 운영 중단(Temporary Suspension)을 촉발해야 한다.

규정 미준수 관리(Noncompliance Management)는 확립된 요구사항에 대한 위반 사항을 식별, 문서화, 조사 및 해결하기 위한 절차를 확립한다. 시정 조치에는 모델 접근 제한(Model Access Restriction), 승인된 버전의 복원(Restoration), 데이터 처리 절차(Data Processing Procedure)의 수정 또는 추가 검증(Additional Validation)이 포함될 수 있다. 사고 원인(Incident Cause), 개선 활동(Remediation Activity), 책임 담당자(Responsible Personnel) 및 검증 결과(Verification Result)를 기록하면 책임성을 강화하고 유사한 위반 사항이 반복적으로 발생하는 것을 방지하는 데 도움이 된다.

효과적인 규정 준수 및 감사 프레임워크(Compliance and Audit Framework)는 거버넌스 정책(Governance Policy)을 모델 레지스트리, 버전 관리(Version Management), 검증 파이프라인(Validation Pipeline), 모니터링 인프라(Monitoring Infrastructure) 및 안전한 증거 관리(Secure Evidence Management)와 통합한다. 기계 학습 수명 주기 전반에 규정 준수 제어(Compliance Control)와 감사 가능성을 내재화함으로써 조직은 운영 투명성(Operational Transparency)을 강화하고, 책임성을 입증하며, 규제 및 조직적 위험(Regulatory and Organizational Risk)을 줄이고, 신뢰할 수 있는 기계 학습 운영(Trustworthy MLOps)을 위한 지속 가능한 기반을 확립할 수 있다.

## 05.06 Model Retirement [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 폐기(Model Retirement)는 기계 학습 수명 주기(Machine Learning Lifecycle)의 마지막 단계로, 모델을 활성 운영 환경(Active Operational Environment)에서 체계적으로 철수시키는 과정이다. 모델 폐기는 단순히 모델 아티팩트(Model Artifact)를 삭제하거나 추론 서비스(Inference Service)를 종료하는 것 이상의 의미를 가진다. 이는 운영 의존성(Operational Dependency), 과거 기록(Historical Record), 자원 할당(Resource Allocation), 보안 의무(Security Obligation) 및 조직적 책임성(Organizational Accountability)을 다루는 통제된 프로세스(Controlled Process)를 요구한다.

모델 폐기의 필요성은 예측 성능 저하(Predictive Performance Degradation), 지속적인 데이터 드리프트(Data Drift), 변화하는 사업 요구사항(Business Requirement), 기술적 노후화(Technological Obsolescence) 또는 더욱 우수한 대체 모델(Replacement Model)의 도입으로 인해 발생할 수 있다. 규제 요구사항(Regulatory Requirement)의 변경이나 새롭게 발견된 보안 취약점(Security Vulnerability) 역시 모델 폐기의 근거가 될 수 있다. 조직은 일관되고 증거에 기반한 의사결정(Evidence-Based Decision-Making)을 지원하기 위해 명시적인 폐기 기준(Retirement Criteria)을 확립해야 한다.

모델 폐기는 모델 사용 중단 예고(Model Deprecation) 및 일시적 운영 중단(Temporary Suspension)과 구분되어야 한다. 사용 중단 예고는 모델이 향후 철수될 예정이지만 전환 기간(Transition Period) 동안 계속 사용될 수 있음을 의미한다. 일시적 운영 중단은 식별된 문제를 조사하는 동안 모델의 운영을 일시적으로 제한하는 것이다. 모델 폐기는 활성 운영 사용(Active Operational Use)을 공식적으로 종료하지만, 과거 아티팩트(Historical Artifact) 및 관련 문서는 승인된 목적을 위해 계속 사용 가능한 상태로 유지될 수 있다.

폐기 계획(Retirement Planning)은 해당 모델에 의존하는 응용 프로그램(Application), 서비스(Service), 데이터 파이프라인(Data Pipeline) 및 조직 프로세스(Organizational Process)를 식별하는 것에서 시작한다. 의존성 분석(Dependency Analysis)은 특정 모델 버전의 철수가 하위 운영(Downstream Operation)을 중단시키거나 다른 기계 학습 구성 요소(Machine Learning Component)에 영향을 미칠 수 있는지를 판단하는 데 도움이 된다. 포괄적인 의존성 인벤토리(Dependency Inventory)는 엔지니어링 팀이 운영 중단(Operational Disruption)을 최소화하면서 폐기 활동을 조율할 수 있도록 한다.

대체 전략(Replacement Strategy)은 폐기 대상 모델이 사업 또는 운영 연속성(Operational Continuity)을 위해 여전히 필요한 기능을 수행하는 경우 특히 중요하다. 후속 모델(Successor Model)은 운영 책임을 인수하기 전에 적절한 검증(Validation) 및 승인(Approval) 절차를 완료해야 한다. 카나리 배포(Canary Deployment), 섀도 테스트(Shadow Testing) 및 점진적 트래픽 이전(Gradual Traffic Migration)은 즉각적인 모델 교체(Immediate Model Replacement)와 관련된 위험을 줄이면서 통제된 전환(Controlled Transition)을 지원할 수 있다.

모델 레지스트리(Model Registry)는 폐기 상태(Retirement Status) 및 관련 수명 주기 정보(Lifecycle Information)를 관리하기 위한 중앙 집중식 메커니즘(Centralized Mechanism)을 제공한다. 특정 모델 버전이 폐기 대상으로 지정되면 해당 메타데이터(Metadata)에 폐기 사유(Retirement Reason), 발효일(Effective Date), 책임 담당자(Responsible Personnel) 및 해당하는 경우 대체 버전(Replacement Version)을 기록해야 한다. 명시적인 수명 주기 상태(Lifecycle State)는 폐기된 모델이 자동화된 배포 파이프라인(Automated Deployment Pipeline)이나 운영 응용 프로그램에 의해 실수로 선택되는 것을 방지한다.

통제된 운영 종료(Controlled Decommissioning)는 폐기된 모델을 활성 추론 환경(Active Inference Environment) 및 관련 운영 워크플로(Operational Workflow)에서 제거하는 과정을 포함한다. 이 프로세스에는 API 엔드포인트(API Endpoint) 비활성화, 서빙 컨테이너(Serving Container) 종료, 예약된 배치 추론 작업(Scheduled Batch Inference Job) 제거 및 트래픽 라우팅 구성(Traffic Routing Configuration) 업데이트가 포함될 수 있다. 운영 종료 과정에서는 공유 컴퓨팅 자원(Shared Computational Resource)을 해제하기 전에 의존 응용 프로그램(Dependent Application)이 성공적으로 이전되었는지도 검증해야 한다.

아티팩트 보관(Artifact Archival)은 모델이 운영 환경에서 철수된 이후에도 중요한 과거 정보에 접근할 수 있도록 보장한다. 모델 파라미터(Model Parameter), 학습 구성(Training Configuration), 데이터셋 참조(Dataset Reference), 평가 보고서(Evaluation Report) 및 배포 이력(Deployment History)은 조직의 보존 정책(Retention Policy)에 따라 보존되어야 할 수 있다. 보관된 아티팩트(Archived Artifact)는 과거 기록 조사(Historical Investigation), 재현성 평가(Reproducibility Assessment), 규제 감사(Regulatory Audit) 및 승인된 기술 분석(Authorized Technical Analysis)을 지원한다.

보안 고려사항(Security Consideration)은 모델이 활성 운영 환경에서 폐기된 이후에도 여전히 중요하다. 폐기된 모델과 관련된 불필요한 접근 권한(Access Permission), 서비스 자격 증명(Service Credential), 배포 토큰(Deployment Token) 및 네트워크 연결(Network Connection)은 검토되어야 하며, 적절한 경우 철회되어야 한다. 보관된 아티팩트는 특히 민감 정보(Sensitive Information) 또는 독점 정보(Proprietary Information)를 포함하는 경우 승인되지 않은 접근(Unauthorized Access), 변경(Modification) 또는 재배포(Redistribution)로부터 지속적으로 보호되어야 한다.

자원 회수(Resource Reclamation)는 체계적인 모델 폐기가 제공하는 중요한 운영적 및 경제적 이점이다. 비활성 모델(Inactive Model)이 적절하게 운영 종료되지 않으면 저장 용량(Storage Capacity), 컴퓨팅 자원(Computing Resource), 모니터링 인프라(Monitoring Infrastructure) 및 유지보수 노력(Maintenance Effort)을 지속적으로 소비할 수 있다. 불필요한 자원을 제거하면 조직은 인프라 비용(Infrastructure Cost)을 절감하고 가용 자원을 활성 기계 학습 작업 부하(Active Machine Learning Workload)에 할당할 수 있다.

자동화된 폐기 워크플로(Automated Retirement Workflow)는 모델 레지스트리, 배포 플랫폼(Deployment Platform), 인프라 관리 시스템(Infrastructure Management System) 및 거버넌스 메커니즘(Governance Mechanism)을 통합할 수 있다. 이러한 워크플로는 폐기 권한 부여(Retirement Authorization)를 검증하고, 활성 의존성(Active Dependency)을 검사하며, 수명 주기 메타데이터(Lifecycle Metadata)를 업데이트하고, 배포 권한(Deployment Permission)을 비활성화하며, 보관 절차(Archival Procedure)를 시작할 수 있다. 자동화된 실행(Automated Execution)에는 적절한 승인 없이 되돌릴 수 없는 작업(Irreversible Operation)이 수행되는 것을 방지하기 위한 보호 장치(Safeguard)가 포함되어야 한다.

폐기 후 검증(Post-Retirement Verification)은 폐기된 모델이 더 이상 운영 요청(Production Request)을 처리하거나 활성 처리 워크플로(Active Processing Workflow)에 참여하지 않는다는 사실을 확인한다. 잔존 의존성(Residual Dependency)을 식별하기 위해 모니터링 기록(Monitoring Record), 서비스 인벤토리(Service Inventory), 예약 작업(Scheduled Task) 및 배포 구성(Deployment Configuration)을 조사해야 한다. 또한 검증은 필요한 과거 기록에 지속적으로 접근할 수 있으며, 자원 제거(Resource Removal)가 의도하지 않은 운영 장애(Operational Failure)를 발생시키지 않았음을 보장한다.

규정 준수 및 감사 요구사항(Compliance and Audit Requirement)은 폐기된 모델과 관련 정보가 관리되는 방식에 영향을 미친다. 적용 가능한 규제(Regulation), 계약상 의무(Contractual Obligation) 및 내부 정책(Internal Policy)은 과거 모델 버전(Historical Model Version)이 지정된 기간 동안 사용 가능한 상태로 유지되도록 요구할 수 있다. 영구 삭제(Permanent Deletion)는 보존 요구사항(Retention Requirement)이 충족되고 모든 법적, 운영적 또는 조사 관련 제한 사항(Investigative Restriction)이 해결된 이후에만 수행되어야 한다.

효과적인 모델 폐기 프레임워크(Model Retirement Framework)는 통제된 철수(Controlled Withdrawal), 의존성 관리(Dependency Management), 아티팩트 보존(Artifact Preservation), 보안 집행(Security Enforcement) 및 자원 최적화(Resource Optimization)를 통해 기계 학습 수명 주기를 완성한다. 폐기 절차(Retirement Procedure)를 모델 레지스트리, 거버넌스 정책(Governance Policy) 및 자동화된 기계 학습 운영 파이프라인(Automated MLOps Pipeline)과 통합함으로써 조직은 운영 연속성과 과거 기록에 대한 책임성(Historical Accountability)을 유지하면서 노후화된 모델(Obsolete Model)이 불필요한 위험을 초래하는 것을 방지할 수 있다.

## 05.07 End to End MLOps Pipeline [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

종단 간 기계 학습 운영 파이프라인(End-to-End MLOps Pipeline)은 전체 기계 학습 수명 주기(Machine Learning Lifecycle)를 조율되고 반복 가능한 운영 워크플로(Operational Workflow)로 통합한다. 이는 데이터 준비(Data Preparation), 모델 학습(Model Training), 평가(Evaluation), 등록(Registration), 검증(Validation), 승인(Approval), 배포(Deployment), 모니터링(Monitoring), 지속적 학습(Continuous Learning) 및 폐기(Retirement)를 연결한다. 주요 목적은 신뢰성(Reliability), 재현성(Reproducibility) 및 조직적 책임성(Organizational Accountability)을 유지하면서 기계 학습 모델이 체계적으로 발전할 수 있도록 보장하는 것이다.

파이프라인은 데이터 수집 및 준비(Data Ingestion and Preparation)에서 시작하며, 이 과정에서 지정된 데이터 출처(Data Source)로부터 정보를 수집하고 적합한 학습 데이터셋(Training Dataset)으로 변환한다. 자동화된 데이터 검증(Automated Data Validation)은 스키마 일관성(Schema Consistency), 결측값(Missing Value), 데이터 품질(Data Quality) 및 분포 특성(Distribution Characteristic)을 검사한다. 데이터셋 버전 관리(Dataset Versioning)와 출처 이력 추적(Provenance Tracking)은 학습 정보와 이후 생성되는 모델 사이에 추적 가능한 관계(Traceable Relationship)를 확립한다.

모델 학습 파이프라인(Model Training Pipeline)은 표준화된 계산 워크플로(Standardized Computational Workflow)를 통해 준비된 데이터셋을 학습된 기계 학습 아티팩트(Machine Learning Artifact)로 변환한다. 학습 구성(Training Configuration), 하이퍼파라미터(Hyperparameter), 소프트웨어 의존성(Software Dependency), 난수 시드(Random Seed) 및 하드웨어 환경(Hardware Environment)은 체계적으로 기록되어야 한다. 실험 추적(Experiment Tracking)은 엔지니어링 팀이 대안적 접근 방식을 비교하고, 가능한 범위에서 이전 결과를 재현하며, 추가 평가에 적합한 후보 모델(Candidate Model)을 식별할 수 있도록 한다.

모델 평가(Model Evaluation)는 학습된 후보 모델이 사전에 정의된 예측 및 운영 요구사항(Predictive and Operational Requirement)을 충족하는지 판단한다. 평가 파이프라인(Evaluation Pipeline)은 정확도(Accuracy), 강건성(Robustness), 추론 지연 시간(Inference Latency), 자원 사용량(Resource Consumption) 및 응용 분야별 성능 지표(Application-Specific Performance Indicator)를 조사할 수 있다. 확립된 기준 모델(Baseline Model) 및 기존 운영 모델(Production Model)과의 비교는 후보 모델이 허용할 수 없는 위험을 초래하지 않으면서 충분한 성능 개선을 제공하는지 판단하기 위한 증거를 제공한다.

모델 레지스트리(Model Registry)는 실험적 개발(Experimental Development)과 운영 수명 주기 관리(Operational Lifecycle Management)를 연결하는 중앙 조정 메커니즘(Central Coordination Mechanism)으로 기능한다. 평가를 성공적으로 완료한 후보 모델은 고유 버전 식별자(Unique Version Identifier), 관련 아티팩트(Associated Artifact), 학습 메타데이터(Training Metadata) 및 평가 결과(Evaluation Result)와 함께 등록된다. 레지스트리 기록(Registry Record)은 모델 계보(Model Lineage)를 확립하고 검증, 승인, 배포, 모니터링 및 폐기 활동을 위한 일관된 참조 기준(Consistent Reference)을 제공한다.

모델 버전 관리(Model Versioning)는 파이프라인 전체에서 각 후보 모델과 운영 모델을 독립적으로 식별할 수 있도록 보장한다. 불변 아티팩트(Immutable Artifact)와 버전별 메타데이터(Version-Specific Metadata)는 의도하지 않은 변경으로 인해 재현성이나 운영 일관성(Operational Consistency)이 훼손되는 것을 방지한다. 명시적인 버전 참조(Explicit Version Reference)는 배포 시스템(Deployment System)이 승인된 아티팩트를 신뢰성 있게 가져올 수 있도록 하면서 통제된 업그레이드(Controlled Upgrade), 비교 평가(Comparative Evaluation) 및 롤백 작업(Rollback Operation)을 지원한다.

검증 및 승인(Validation and Approval)은 모델 개발(Model Development)과 운영 배포(Production Deployment) 사이에 공식적인 품질 관문(Formal Quality Gate)을 도입한다. 자동화된 검증 절차(Automated Validation Procedure)는 기술적 호환성(Technical Compatibility), 성능 임계값(Performance Threshold), 보안 요구사항(Security Requirement) 및 적용 가능한 거버넌스 정책(Governance Policy)을 검증한다. 운영 위험(Operational Risk)에 따라 지정된 검토자(Designated Reviewer)는 검증 증거(Validation Evidence)를 조사하고 배포 파이프라인의 진행이 허용되기 전에 특정 모델 버전을 승인할 수 있다.

배포 자동화(Deployment Automation)는 표준화되고 버전 관리되는 구성(Version-Controlled Configuration)을 사용하여 승인된 모델을 지정된 추론 환경(Inference Environment)으로 이전한다. 응용 분야의 요구사항에 따라 배포 대상(Deployment Target)에는 클라우드 플랫폼(Cloud Platform), 온프레미스 서버(On-Premise Server), 쿠버네티스 클러스터(Kubernetes Cluster) 또는 엣지 컴퓨팅 장치(Edge Computing Device)가 포함될 수 있다. 카나리 배포(Canary Deployment), 섀도 배포(Shadow Deployment) 및 블루-그린 배포(Blue-Green Deployment) 전략은 모델 버전 사이의 통제된 전환(Controlled Transition)을 지원한다.

지속적 모니터링(Continuous Monitoring)은 실제 운영 조건(Actual Operating Condition)에서 배포된 모델을 평가한다. 모니터링 시스템(Monitoring System)은 예측 통계(Prediction Statistics), 추론 지연 시간(Inference Latency), 자원 활용률(Resource Utilization), 오류율(Error Rate) 및 데이터 드리프트(Data Drift) 또는 개념 드리프트(Concept Drift)의 지표를 수집한다. 신뢰할 수 있는 실제 정답 정보(Ground-Truth Information)를 확보할 수 있게 되면 예측 성능(Predictive Performance)도 평가하여 운영 모델이 확립된 운영 요구사항(Operational Requirement)을 지속적으로 충족하는지 판단할 수 있다.

피드백 루프(Feedback Loop)는 운영 환경에서의 관측 결과(Production Observation)를 후속 모델 개발 활동과 연결한다. 새롭게 수집된 데이터, 검증된 예측 결과(Verified Prediction Outcome), 운영 사고(Operational Incident) 및 모니터링 결과(Monitoring Result)는 향후 모델 버전을 개선하기 위한 증거를 제공할 수 있다. 재학습(Retraining)은 적절한 데이터 품질 및 거버넌스 제어(Governance Control)를 전제로 사전에 정의된 일정(Predefined Schedule), 성능 저하(Performance Degradation), 분포 변화(Distribution Change) 또는 승인된 엔지니어링 의사결정(Authorized Engineering Decision)에 의해 촉발될 수 있다.

지속적 통합(Continuous Integration, CI), 지속적 전달(Continuous Delivery, CD) 및 지속적 학습(Continuous Training, CT)은 종단 간 MLOps 파이프라인 내에서 상호 보완적인 자동화 기능(Automation Capability)을 제공한다. 지속적 통합은 코드 및 파이프라인 구성 요소(Pipeline Component)의 변경 사항을 검증하고, 지속적 전달은 검증된 아티팩트를 통제된 릴리스(Controlled Release)를 위해 준비하며, 지속적 학습은 모델 재생성(Model Regeneration)을 자동화한다. 새롭게 학습된 모델은 운영 환경에 진입하기 전에 여전히 적용 가능한 검증 및 승인 요구사항을 충족해야 한다.

모델 거버넌스(Model Governance)와 규정 준수(Compliance)는 독립적인 관리 활동으로 기능하는 것이 아니라 모든 파이프라인 단계에 걸쳐 작동한다. 접근 권한(Access Permission), 승인 권한(Approval Authority), 감사 추적 기록(Audit Trail), 아티팩트 무결성 검사(Artifact Integrity Check) 및 문서화 요구사항(Documentation Requirement)은 자동화된 워크플로에 직접 내재화되어야 한다. 이러한 제어는 조직 정책(Organizational Policy), 기술적 의사결정(Technical Decision), 모델 버전(Model Version) 및 운영 활동(Operational Activity) 사이에 추적 가능한 관계를 확립한다.

장애 관리(Failure Management)와 롤백 메커니즘(Rollback Mechanism)은 파이프라인 오류(Pipeline Error) 또는 실패한 모델 업데이트(Model Update)가 운영 서비스를 불필요하게 중단시키지 않도록 보장한다. 검증에 실패한 단계는 승인되지 않은 후속 단계로의 진행을 차단해야 하며, 배포 실패(Deployment Failure)는 적절한 복구 절차(Recovery Procedure)를 촉발해야 한다. 새롭게 배포된 모델이 허용할 수 없는 동작(Unacceptable Behavior)을 나타내는 경우 이전에 승인된 모델 버전을 복원함으로써 운영 연속성(Operational Continuity)을 지원할 수 있다.

모델 폐기(Model Retirement)는 노후화되거나 더 이상 지원되지 않거나 부적합한 모델을 활성 운영 환경(Active Operational Environment)에서 체계적으로 철수시킴으로써 파이프라인을 완성한다. 폐기 워크플로(Retirement Workflow)는 운영 의존성(Operational Dependency)을 검증하고, 대체 활동(Replacement Activity)을 조율하며, 레지스트리 상태(Registry Status)를 업데이트하고, 필요한 과거 기록(Historical Record)을 보존하며, 불필요한 자원을 해제해야 한다. 폐기 절차를 자동화된 수명 주기 관리(Automated Lifecycle Management)에 통합하면 비활성 모델(Inactive Model)이 의도하지 않게 사용 가능한 상태로 남아 있는 것을 방지할 수 있다.

성숙한 종단 간 MLOps 파이프라인(Mature End-to-End MLOps Pipeline)은 개발, 배포, 모니터링, 개선(Improvement) 및 통제된 폐기(Controlled Retirement)를 연결하는 지속적인 운영 순환 구조(Continuous Operational Cycle)를 확립한다. 모델 레지스트리, 버전 관리, 검증, 승인, 거버넌스, 규정 준수 및 인프라 자동화(Infrastructure Automation)를 통합함으로써 조직은 개별적으로 수행되는 기계 학습 실험(Machine Learning Experiment)을 신뢰성(Reliability), 확장성(Scalability), 추적 가능성(Traceability) 및 통제된 발전(Controlled Evolution)을 특징으로 하는 지속 가능한 운영 시스템(Sustainable Production System)으로 전환할 수 있다.
