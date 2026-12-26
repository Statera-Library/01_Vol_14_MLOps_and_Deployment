**Volume 14. MLOps and Deployment**

# 07. MLOps Tools and Frameworks

## 07.00 Tools Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

기계학습 운영(Machine Learning Operations, MLOps) 도구와 프레임워크는 기계학습 시스템의 전체 운영 수명주기(Operational Lifecycle)에 걸쳐 개발, 배포, 모니터링 및 유지보수를 수행하기 위한 기술적 기반을 제공한다. 이러한 도구는 독립적인 실험 워크플로(Experimental Workflow)를 구조화되고 재현 가능하며 확장 가능한 엔지니어링 프로세스로 전환한다. 주요 목적은 운영 복잡성(Operational Complexity)을 감소시키면서 프로덕션 AI 시스템의 신뢰성(Reliability)과 유지보수성(Maintainability)을 향상시키는 것이다.

MLOps 생태계(Ecosystem)는 기계학습 수명주기(Machine Learning Lifecycle)의 다양한 단계를 지원하는 여러 범주의 도구로 구성된다. 이러한 범주에는 실험 추적(Experiment Tracking), 워크플로 오케스트레이션(Workflow Orchestration), 모델 등록(Model Registration), 파이프라인 자동화(Pipeline Automation), 특징 관리(Feature Management), 모델 서빙(Model Serving) 및 운영 모니터링(Operational Monitoring)이 포함된다. 일부 플랫폼은 통합된 기능을 제공하지만, 다른 플랫폼은 개별 기능에 특화되어 있으며 맞춤형 MLOps 아키텍처를 구축하기 위해 결합될 수 있다.

실험 추적(Experiment Tracking)은 MLOps 플랫폼의 가장 기본적인 기능 중 하나이다. 모델 개발 과정에서 엔지니어는 다양한 데이터셋(Dataset), 아키텍처(Architecture), 하이퍼파라미터(Hyperparameter) 및 최적화 전략(Optimization Strategy)을 활용하여 수많은 실험을 수행한다. 실험 추적 도구는 이러한 구성 정보를 평가 지표(Evaluation Metrics), 모델 산출물(Model Artifacts) 및 실행 메타데이터(Execution Metadata)와 함께 체계적으로 기록함으로써 의미 있는 실험 비교와 실험 재현성(Experimental Reproducibility)을 지원한다.

MLflow는 기계학습 실험, 모델 산출물(Model Artifacts) 및 모델 수명주기(Model Lifecycle) 관련 활동을 관리하기 위해 널리 활용되는 오픈소스(Open Source) 프레임워크이다. 실험 추적 기능을 통해 엔지니어는 실험 결과를 체계적으로 관리할 수 있으며, 모델 레지스트리(Model Registry)는 버전 관리(Version Management)와 통제된 모델 승격(Model Promotion)을 지원한다. MLflow는 다양한 기계학습 프레임워크와 통합될 수 있으므로 이기종 개발 환경(Heterogeneous Development Environment)과 유연한 배포 아키텍처(Deployment Architecture)에 적합하다.

Kubeflow는 컨테이너화된 인프라(Containerized Infrastructure)에서 확장 가능한 기계학습 워크플로를 구현하기 위한 쿠버네티스(Kubernetes) 중심의 생태계를 제공한다. 구성 요소는 파이프라인 오케스트레이션(Pipeline Orchestration), 분산 학습(Distributed Training) 및 모델 서빙 기술과의 통합을 지원한다. Kubeflow는 쿠버네티스의 자원 관리(Resource Management) 기능을 활용하여 조직이 운영 일관성(Operational Consistency)을 유지하면서 분산 컴퓨팅 환경(Distributed Computing Environment)에서 복잡한 기계학습 워크로드를 실행할 수 있도록 한다.

Apache Airflow는 방향성 비순환 그래프(Directed Acyclic Graph, DAG)의 정의와 실행을 통해 워크플로 오케스트레이션(Workflow Orchestration)을 지원한다. 개별 작업(Task)은 데이터 수집(Data Ingestion), 전처리(Preprocessing), 특징 공학(Feature Engineering), 모델 학습(Model Training) 및 평가(Evaluation)와 같은 연산을 나타낸다. Airflow는 작업 의존성(Task Dependency), 스케줄링(Scheduling), 재시도(Retry) 및 실행 모니터링(Execution Monitoring)을 관리하여 반복적인 기계학습 워크플로를 자동화하고 기존 기업 데이터 엔지니어링 파이프라인과 통합할 수 있도록 한다.

TensorFlow Extended(TFX)는 특히 TensorFlow 생태계에서 표준화된 기계학습 파이프라인을 구축하기 위한 프로덕션 지향 프레임워크(Production-oriented Framework)를 제공한다. 구성 요소는 데이터 검증(Data Validation), 특징 변환(Feature Transformation), 모델 학습(Model Training), 평가(Evaluation) 및 배포 준비(Deployment Preparation)를 지원한다. TFX는 학습 환경(Training Environment)과 서빙 환경(Serving Environment) 간의 일관성을 강조함으로써 호환되지 않는 전처리 절차나 예상하지 못한 입력 데이터 변화로 인해 발생하는 운영 오류(Operational Error)를 감소시킨다.

Weights & Biases(W&B)는 협업 기반 기계학습 개발(Collaborative Machine Learning Development)을 지원하는 실험 관리(Experiment Management) 및 시각화(Visualization) 기능을 제공한다. 엔지니어는 학습 지표(Training Metrics)를 추적하고, 하이퍼파라미터 구성(Hyperparameter Configuration)을 비교하며, 모델 동작(Model Behavior)을 분석하고, 버전이 관리되는 산출물(Versioned Artifacts)을 관리할 수 있다. 공유 실험 대시보드(Shared Experimental Dashboard)는 연구자와 엔지니어 간의 의사소통을 개선하여 성능 향상 요인을 식별하고 예상하지 못한 학습 결과를 더욱 효율적으로 분석할 수 있도록 한다.

모델 서빙 프레임워크(Model Serving Framework)는 학습된 모델 산출물을 실제 운영 추론 서비스(Operational Inference Service)로 전환하는 과정을 지원한다. Seldon과 KServe는 기계학습 추론 워크로드(Inference Workload)를 배포하고 관리하기 위한 쿠버네티스 중심의 기능을 제공한다. 구성 방식과 지원되는 실행 환경(Runtime)에 따라 이러한 프레임워크는 표준화된 추론 인터페이스(Inference Interface), 자원 할당(Resource Allocation), 트래픽 관리(Traffic Management), 모델 업데이트(Model Update) 및 분산 프로덕션 환경에서의 확장 가능한 서빙(Scalable Serving)을 지원한다.

특징 저장소 도구(Feature Store Tools)는 학습 환경과 추론 환경 전반에서 기계학습 특징(Feature)을 관리하기 위한 특화된 인프라를 제공한다. 이러한 도구는 특징 정의(Feature Definition), 과거 특징 검색(Historical Feature Retrieval), 메타데이터 관리(Metadata Management) 및 온라인 특징 서빙(Online Feature Serving)을 지원한다. 일관된 특징 연산(Feature Computation)과 통제된 특징 재사용(Feature Reuse)을 촉진함으로써 특징 저장소는 학습-서빙 불일치(Training-Serving Skew), 중복 엔지니어링 작업 및 실험 워크플로와 프로덕션 워크플로 간의 불일치를 감소시킨다.

MLOps 도구의 통합(Integration)을 위해서는 개별 시스템 구성 요소 간에 명확하게 정의된 인터페이스(Interface)가 필요하다. 워크플로 오케스트레이터(Workflow Orchestrator)는 학습 작업을 시작하고, 실험 추적 플랫폼은 그 결과를 기록하며, 모델 레지스트리는 승인된 산출물을 관리할 수 있다. 이후 모델 서빙 프레임워크는 선택된 모델 버전을 배포하고, 모니터링 시스템(Monitoring System)은 운영 피드백(Operational Feedback)을 수집한다. 이러한 구성 요소는 상호 연계되어 체계적이고 추적 가능한 기계학습 수명주기를 구축한다.

도구 선택(Tool Selection) 과정에서는 조직의 요구사항(Organizational Requirements), 인프라 호환성(Infrastructure Compatibility), 워크로드 특성(Workload Characteristics), 보안 정책(Security Policy) 및 운영 성숙도(Operational Maturity)를 고려해야 한다. 소규모 개발팀은 경량 실험 추적 도구와 단순한 배포 솔루션을 통해 이점을 얻을 수 있지만, 대규모 기업은 분산 오케스트레이션(Distributed Orchestration), 중앙집중형 거버넌스(Centralized Governance) 및 고급 자원 관리 기능을 필요로 할 수 있다. 과도한 도구 도입은 불필요한 복잡성, 유지보수 비용 및 통합 문제를 초래할 수 있다.

오픈소스 플랫폼(Open Source Platform)과 관리형 상용 플랫폼(Managed Commercial Platform)은 MLOps 기능을 구현하기 위한 서로 다른 접근 방식을 나타낸다. 오픈소스 솔루션은 일반적으로 높은 수준의 사용자 정의(Customization)와 인프라 제어(Infrastructure Control)를 제공하지만, 유지보수와 통합을 위한 전담 엔지니어링 자원이 필요하다. 관리형 플랫폼은 통합 서비스를 통해 관리 업무 부담을 줄일 수 있지만, 조직은 관련 비용, 서비스 의존성(Service Dependency), 데이터 거버넌스(Data Governance) 요구사항 및 잠재적인 공급업체 종속성(Vendor Lock-in)을 평가해야 한다.

궁극적으로 효과적인 MLOps 엔지니어링은 단일 범용 프레임워크(Universal Framework)에 의존하기보다는 상호 보완적인 도구(Complementary Tools)를 선택하는 데 달려 있다. MLflow, Kubeflow, Airflow, TFX, Weights & Biases, Seldon, KServe 및 특징 저장소 기술은 서로 구별되면서도 상호 연결된 운영 요구사항을 충족한다. 이러한 기술의 체계적인 통합은 재현 가능한 실험(Reproducible Experimentation), 자동화된 배포(Automated Deployment), 확장 가능한 추론(Scalable Inference), 지속적인 개선(Continuous Improvement) 및 지속 가능한 프로덕션 AI 운영(Sustainable Production AI Operations)을 위한 기반을 구축한다.

## 07.01 MLflow [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

MLflow는 실험 추적(Experiment Tracking), 모델 패키징(Model Packaging), 모델 등록(Model Registration) 및 배포(Deployment)를 위한 표준화된 기능을 제공함으로써 기계학습 수명주기(Machine Learning Lifecycle)를 관리하도록 설계된 오픈소스(Open Source) 플랫폼이다. 이기종 환경(Heterogeneous Environment)에서 기계학습 시스템을 개발하고 유지보수하는 과정에서 발생하는 운영상의 문제를 해결한다. 프레임워크 독립적 아키텍처(Framework-independent Architecture)는 재현성(Reproducibility), 협업(Collaboration) 및 체계적인 모델 관리(Model Management)를 지원한다.

MLflow Tracking은 기계학습 실험을 기록하고 체계적으로 관리하기 위한 중앙집중형 메커니즘(Centralized Mechanism)을 제공한다. 각 실험(Experiment)은 서로 다른 구성으로 수행되는 개별 학습 실행을 나타내는 여러 실행 단위(Run)를 포함할 수 있다. 엔지니어는 하이퍼파라미터(Hyperparameter), 평가 지표(Evaluation Metrics), 소스 코드 참조(Source Code Reference), 실행 타임스탬프(Execution Timestamp) 및 모델 산출물(Model Artifacts)을 기록하여 체계적인 성능 분석과 모델 비교를 지원하는 구조화된 실험 이력(Experimental History)을 구축할 수 있다.

MLflow의 실행 단위(Run)는 실험 실행(Experimental Execution)의 기본 단위를 나타낸다. 모델 학습 과정에서 파라미터(Parameter)는 학습률(Learning Rate), 배치 크기(Batch Size) 및 아키텍처 설정(Architectural Settings)과 같은 구성 선택 사항을 나타내며, 지표(Metrics)는 정확도(Accuracy), 손실(Loss) 및 추론 지연시간(Inference Latency)과 같은 측정 가능한 결과를 기록한다. 산출물(Artifacts)에는 학습된 모델, 평가 보고서(Evaluation Report), 구성 파일(Configuration File) 및 후속 분석이나 배포에 필요한 기타 생성 자원이 포함된다.

MLflow는 수동 로깅(Manual Logging)과 자동 로깅(Automatic Logging) 메커니즘을 모두 지원한다. 수동 로깅은 엔지니어가 기록해야 하는 파라미터, 지표 및 산출물을 명시적으로 정의할 수 있도록 한다. 자동 로깅은 호환되는 기계학습 프레임워크에서 지원하는 학습 정보를 직접 수집함으로써 반복적인 계측 코드 작성(Instrumentation) 요구사항을 감소시킨다. 이러한 메커니즘은 특수한 워크로드(Workload)에 대한 사용자 정의(Customization)를 허용하면서 실험 일관성(Experimental Consistency)을 향상시킨다.

MLflow Tracking Server는 분산 개발 환경(Distributed Development Environment) 전반에서 실험 정보에 대한 중앙집중형 접근(Centralized Access)을 제공한다. 백엔드 저장소(Backend Store)는 구조화된 메타데이터(Structured Metadata)를 관리하며, 산출물 저장소(Artifact Store)는 모델 가중치(Model Weights) 및 평가 결과(Evaluation Outputs)와 같은 대용량 자원을 관리한다. 데이터베이스 시스템(Database System)과 객체 저장소 서비스(Object Storage Service)는 이러한 구성 요소를 지원하여 여러 엔지니어가 공유 실험 인프라(Shared Experimental Infrastructure)를 통해 협업할 수 있도록 한다.

MLflow Models는 학습된 기계학습 모델을 위한 표준화된 패키징 형식(Standardized Packaging Format)을 정의한다. 각 모델 패키지(Model Package)는 직렬화된 모델 산출물(Serialized Model Artifacts), 의존성 명세(Dependency Specification), 입출력 시그니처(Input and Output Signature) 및 지원되는 실행 인터페이스(Execution Interface)를 설명하는 메타데이터를 포함할 수 있다. 이러한 표준화된 표현(Standardized Representation)은 모델 이식성(Model Portability)을 향상시키고 다양한 추론 환경(Inference Environment)에 모델을 통합하는 데 필요한 엔지니어링 작업을 감소시킨다.

모델 플레이버(Model Flavor)는 기계학습 모델을 저장하고, 불러오며, 실행하기 위한 프레임워크별 메커니즘(Framework-specific Mechanism)을 정의한다. MLflow는 scikit-learn, TensorFlow, PyTorch 및 XGBoost를 포함한 다양한 프레임워크를 지원한다. 일반적으로 PyFunc라고 불리는 파이썬 함수 플레이버(Python Function Flavor)는 범용 예측 인터페이스(Generalized Prediction Interface)를 제공하여 호환되는 모델의 내부 구현 방식(Underlying Implementation)과 관계없이 일관된 추상화(Consistent Abstraction)를 통해 모델에 접근할 수 있도록 한다.

실행 환경(Execution Environment)과 모델 의존성(Model Dependencies)의 체계적인 관리를 통해 재현성(Reproducibility)을 강화할 수 있다. MLflow는 모델 산출물을 파이썬 패키지 요구사항(Python Package Requirements), 환경 명세(Environment Specification) 및 관련 구성 정보(Configuration Information)와 연계할 수 있다. 버전 관리되는 소스 코드(Version-controlled Source Code), 데이터셋 식별자(Dataset Identifier) 및 통제된 난수 시드(Random Seed)와 결합하면 엔지니어가 이전 실험을 재구성하고 예상하지 못한 성능 차이(Performance Difference)를 분석할 수 있다.

MLflow Model Registry는 전체 운영 수명주기(Operational Lifecycle)에 걸쳐 등록된 모델(Registered Model)과 해당 버전을 관리하기 위한 중앙집중형 저장소(Centralized Repository)를 제공한다. 개별 모델 버전(Model Version)은 학습 실행(Training Run), 평가 결과(Evaluation Results), 설명형 메타데이터(Descriptive Metadata) 및 배포 관련 정보와 연계될 수 있다. 모델 별칭(Model Alias)과 태그(Tag)는 유연한 식별 및 분류를 지원하여 승인된 후보 모델(Approved Candidate Model)을 실험 모델이나 이전에 배포된 모델과 구분할 수 있도록 한다.

모델 검증 및 승인(Model Validation and Approval) 프로세스는 MLflow Model Registry와 통합되어 통제된 배포 워크플로(Controlled Deployment Workflow)를 구축할 수 있다. 후보 모델(Candidate Model)은 승인되기 전에 사전에 정의된 성능 임계값(Performance Threshold), 강건성 요구사항(Robustness Requirements) 및 운영 제약조건(Operational Constraints)에 따라 평가될 수 있다. 이후 외부 자동화(External Automation) 및 거버넌스 메커니즘(Governance Mechanism)은 모델 별칭을 업데이트하거나 배포 절차를 시작하여 평가와 프로덕션 의사결정 간의 추적성(Traceability)을 유지한다.

MLflow는 표준화된 예측 인터페이스(Standardized Prediction Interface)와 외부 서빙 인프라(External Serving Infrastructure)와의 통합을 통해 모델 배포(Model Deployment)를 지원한다. 패키징된 모델은 REST 기반 추론 서비스(REST-based Inference Service)로 제공되거나 배치 처리 워크플로(Batch Processing Workflow)에 통합될 수 있다. 컨테이너화된 환경(Containerized Environment)과 클라우드 배포 플랫폼(Cloud Deployment Platform)은 이러한 기능을 더욱 확장할 수 있지만, 자동 확장(Autoscaling), 인증(Authentication) 및 트래픽 관리(Traffic Management)와 같은 프로덕션 요구사항에는 일반적으로 추가적인 인프라가 필요하다.

자동화된 MLOps 파이프라인(Automated MLOps Pipeline)에서 MLflow는 모델 개발(Model Development), 평가(Evaluation), 등록(Registration) 및 배포(Deployment) 사이의 중간 연결 계층(Intermediary)으로 기능한다. 워크플로 오케스트레이션 도구(Workflow Orchestration Tools)는 학습 작업을 시작하고, 실험 결과를 기록하며, 후보 모델을 비교하고, 검증된 산출물을 등록할 수 있다. 이후 지속적 통합 및 지속적 전달(Continuous Integration and Continuous Delivery, CI/CD) 파이프라인은 승인된 모델 버전을 가져오고, 배포 테스트(Deployment Test)를 실행하며, 통제된 프로덕션 환경(Production Environment)으로 모델을 승격할 수 있다.

MLflow는 실험 기록(Experimental Records)과 등록된 모델에 대한 공유 접근(Shared Access)을 제공함으로써 협업 개발(Collaborative Development)을 지원한다. 연구자는 대안적인 아키텍처(Alternative Architecture)를 조사하고, 데이터 과학자(Data Scientist)는 평가 결과를 비교하며, 배포 엔지니어(Deployment Engineer)는 표준화된 모델 패키지를 가져올 수 있다. 협업의 보안성, 체계성 및 운영 지속 가능성(Operational Sustainability)을 유지하기 위해서는 적절한 접근 제어(Access Control), 산출물 저장 정책(Artifact Storage Policy) 및 메타데이터 규약(Metadata Convention)이 필요하다.

MLflow는 광범위한 수명주기 관리(Lifecycle Management) 기능을 제공하지만, 완전한 MLOps 아키텍처의 모든 요구사항을 독립적으로 해결하지는 않는다. 대규모 워크플로 스케줄링(Large-scale Workflow Scheduling), 특징 서빙(Feature Serving), 인프라 프로비저닝(Infrastructure Provisioning) 및 지속적인 프로덕션 모니터링(Continuous Production Monitoring)을 위해서는 상호 보완적인 기술(Complementary Technology)이 필요할 수 있다. Airflow, Kubeflow, 특징 저장소(Feature Store) 및 전용 모니터링 플랫폼(Dedicated Monitoring Platform)과 같은 도구와의 통합은 더 광범위한 기계학습 생태계 전반으로 MLflow의 기능을 확장한다.

궁극적으로 MLflow는 재현 가능한 실험(Reproducible Experimentation), 표준화된 모델 패키징(Standardized Model Packaging), 통제된 모델 버전 관리(Controlled Model Versioning) 및 추적 가능한 배포(Traceable Deployment)를 위한 실용적인 기반을 구축한다. 모듈형 아키텍처(Modular Architecture)를 통해 조직은 개별 기능을 선택적으로 도입하거나 포괄적인 MLOps 파이프라인(Comprehensive MLOps Pipeline)에 통합할 수 있다. 실험적 근거(Experimental Evidence)와 운영 모델 산출물(Operational Model Artifacts)을 연결함으로써 MLflow는 기계학습 개발을 체계적이고 협업 가능하며 유지보수 가능한 엔지니어링 분야(Engineering Discipline)로 발전시키는 데 기여한다.

## 07.02 Kubeflow [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Kubeflow는 쿠버네티스(Kubernetes) 인프라에서 기계학습 워크플로(Machine Learning Workflow)를 개발하고, 오케스트레이션하며, 관리하도록 설계된 오픈소스(Open Source) 기계학습 플랫폼이다. 컨테이너 오케스트레이션(Container Orchestration) 기능을 확장하여 분산 학습(Distributed Training), 실험 관리(Experiment Management), 파이프라인 자동화(Pipeline Automation) 및 모델 서빙 통합(Model Serving Integration)을 포함한 기계학습 시스템의 특수한 요구사항을 지원한다. 주요 목적은 이식 가능하고 확장 가능하며 재현 가능한 기계학습 환경을 구축하는 것이다.

쿠버네티스(Kubernetes)는 분산 컴퓨팅 클러스터(Distributed Computing Cluster) 전반에서 컨테이너화된 워크로드(Containerized Workload), 컴퓨팅 자원(Computational Resources), 네트워킹(Networking) 및 저장소(Storage)를 관리함으로써 Kubeflow의 기반 인프라를 제공한다. Kubeflow는 기계학습 구성 요소(Machine Learning Components)와 특화된 자원 정의(Resource Definition)를 도입하여 이러한 기능을 확장한다. 이러한 아키텍처 접근 방식은 조직이 일관된 운영 메커니즘(Operational Mechanism)을 활용하여 클라우드(Cloud), 온프레미스(On-premises) 및 하이브리드(Hybrid) 인프라 환경에서 기계학습 워크로드를 실행할 수 있도록 한다.

Kubeflow Pipelines는 재현 가능한 기계학습 워크플로를 정의하고, 실행하며, 관리하기 위한 프레임워크를 제공한다. 파이프라인(Pipeline)은 데이터 수집(Data Ingestion), 전처리(Preprocessing), 특징 공학(Feature Engineering), 모델 학습(Model Training), 평가(Evaluation) 및 배포 준비(Deployment Preparation)와 같은 연산을 나타내는 상호 연결된 구성 요소로 이루어진다. 구성 요소 간의 의존성(Dependency)은 실행 순서(Execution Order)를 정의하며, 오케스트레이션 인프라(Orchestration Infrastructure)는 쿠버네티스 환경에서 이러한 구성 요소의 스케줄링(Scheduling)과 실행을 관리한다.

파이프라인 구성 요소(Pipeline Component)는 명시적으로 정의된 입력(Input), 출력(Output) 및 의존성을 갖는 재사용 가능한 실행 단위(Reusable Execution Unit)로 개별 연산을 캡슐화(Encapsulation)한다. 컨테이너 이미지(Container Image)는 각 구성 요소에 필요한 소프트웨어 라이브러리(Software Library)와 런타임 구성(Runtime Configuration)을 포함하는 격리된 실행 환경(Isolated Execution Environment)을 제공한다. 이러한 모듈형 아키텍처(Modular Architecture)를 통해 엔지니어는 여러 프로젝트에서 파이프라인 구성 요소를 재사용하고, 개별 처리 단계를 교체하며, 기계학습 워크플로 전반의 일관성을 유지할 수 있다.

Kubeflow Pipelines는 매개변수화된 실행(Parameterized Execution), 산출물 추적(Artifact Tracking), 메타데이터 관리(Metadata Management) 및 구성 요소 캐싱(Component Caching)을 지원한다. 파이프라인 매개변수(Pipeline Parameter)는 엔지니어가 서로 다른 데이터셋(Dataset), 하이퍼파라미터(Hyperparameter) 및 자원 구성(Resource Configuration)을 사용하여 동일한 워크플로 정의를 실행할 수 있도록 한다. 산출물 추적은 중간 출력(Intermediate Output)과 후속 처리 단계 간의 관계를 구축하며, 캐싱(Caching)은 이전 실행에서 생성된 호환 가능한 결과를 재사용하여 중복 연산(Redundant Computation)을 감소시킬 수 있다.

Kubeflow Notebooks는 기계학습 연구자와 엔지니어를 위한 대화형 개발 환경(Interactive Development Environment)을 제공한다. 노트북 서버(Notebook Server)는 쿠버네티스에서 관리되는 컨테이너 내부에서 동작하며, 특정 소프트웨어 의존성(Software Dependencies), 영구 저장소(Persistent Storage) 및 컴퓨팅 자원으로 구성될 수 있다. 이러한 기능을 통해 개발자는 기반 인프라와의 일관성을 유지하면서 탐색적 데이터 분석(Exploratory Data Analysis), 모델 프로토타이핑(Model Prototyping) 및 프로덕션 워크플로(Production Workflow) 준비를 수행할 수 있다.

분산 학습(Distributed Training)은 Kubeflow 생태계의 중요한 기능이다. 학습 구성 요소(Training Component)는 여러 컴퓨팅 노드(Computing Node)와 하드웨어 가속기(Hardware Accelerator)에 걸쳐 기계학습 워크로드를 조정한다. 프레임워크별 분산 실행 메커니즘(Framework-specific Distributed Execution Mechanism)은 PyTorch 및 TensorFlow와 같은 기술을 지원한다. 쿠버네티스는 자원 스케줄링(Resource Scheduling)과 워크로드 실행을 관리하며, 학습 프레임워크는 참여하는 작업자(Worker) 간의 통신(Communication), 동기화(Synchronization) 및 매개변수 최적화(Parameter Optimization)를 처리한다.

하이퍼파라미터 최적화(Hyperparameter Optimization)는 자동화된 실험(Automated Experimentation)과 모델 구성 탐색(Model Configuration Search)을 지원하는 쿠버네티스 네이티브(Kubernetes-native) 구성 요소인 Katib을 통해 구현할 수 있다. Katib은 서로 다른 하이퍼파라미터 조합을 사용하여 여러 학습 시행(Training Trial)을 실행하고, 사전에 정의된 목적 지표(Objective Metrics)를 기준으로 성능을 평가한다. 지원되는 최적화 전략(Optimization Strategy)에는 구성된 구현 방식에 따라 무작위 탐색(Random Search), 격자 탐색(Grid Search) 및 더욱 발전된 탐색 알고리즘(Search Algorithm)이 포함될 수 있다.

Kubeflow 생태계에서의 모델 서빙(Model Serving)은 KServe와 같은 프레임워크와의 통합을 통해 구현할 수 있다. 파이프라인 실행을 통해 생성된 학습 모델은 패키징되어 표준화된 인터페이스(Standardized Interface)를 사용하는 추론 서비스(Inference Service)로 배포될 수 있다. 서빙 구성(Serving Configuration)에 따라 쿠버네티스 기반 인프라는 자원 할당(Resource Allocation), 확장(Scaling), 트래픽 관리(Traffic Management) 및 서비스 가용성(Service Availability)을 지원하여 실험 워크플로와 운영 추론 시스템(Operational Inference System) 간의 연결을 구축한다.

Kubeflow는 쿠버네티스 스케줄링(Kubernetes Scheduling), 자원 요청(Resource Request), 자원 제한(Resource Limit) 및 네임스페이스 기반 워크로드 구성(Namespace-based Workload Organization)과의 통합을 통해 자원 관리(Resource Management)를 지원한다. 기계학습 작업은 연산 특성(Computational Characteristics)에 따라 CPU, GPU, 메모리(Memory) 및 저장소에 대한 요구사항을 지정할 수 있다. 추가적인 스케줄링 및 할당량 메커니즘(Quota Mechanism)은 조직이 가용 자원을 여러 팀에 분배하고, 자원 경합(Resource Contention)을 방지하며, 인프라 활용률(Infrastructure Utilization)을 향상시키는 데 기여한다.

저장소 및 메타데이터 관리(Storage and Metadata Management)는 Kubeflow 워크플로 전반에서 재현성을 유지하기 위한 필수 요소이다. 데이터셋, 중간 산출물(Intermediate Artifacts), 학습된 모델 및 평가 결과(Evaluation Results)는 영구 볼륨(Persistent Volume)과 호환되는 객체 저장소 시스템(Object Storage System)을 통해 관리될 수 있다. 파이프라인 메타데이터(Pipeline Metadata)는 실행과 생성된 산출물 간의 관계를 구축하여 엔지니어가 모델 출처 및 이력(Model Provenance)을 조사하고, 처리 이력(Processing History)을 재구성하며, 체계적인 운영 감사(Operational Auditing)를 수행할 수 있도록 한다.

보안(Security)과 다중 사용자 관리(Multi-user Management)는 공유 기업 환경(Shared Enterprise Environment)에서 Kubeflow를 운영할 때 중요한 고려사항이다. 쿠버네티스 네임스페이스(Kubernetes Namespace), 역할 기반 접근 제어(Role-based Access Control, RBAC), 인증 메커니즘(Authentication Mechanism) 및 네트워크 정책(Network Policy)은 워크로드 격리(Workload Isolation)와 통제된 자원 접근(Controlled Resource Access)을 위한 기반을 제공한다. 민감한 데이터셋, 모델 산출물 및 조직의 컴퓨팅 인프라를 보호하기 위해서는 자격 증명(Credentials), 저장소 접근 권한(Storage Permissions) 및 서비스 인터페이스(Service Interface)를 적절하게 구성해야 한다.

Kubeflow는 기계학습 수명주기(Machine Learning Lifecycle)를 자동화하기 위해 지속적 통합 및 지속적 전달(Continuous Integration and Continuous Delivery, CI/CD) 파이프라인과 통합될 수 있다. 소스 코드 변경(Source Code Change), 업데이트된 데이터셋 또는 예약된 이벤트(Scheduled Event)는 외부 자동화 메커니즘(External Automation Mechanism)을 통해 파이프라인 실행을 시작할 수 있다. 이후 검증된 모델(Validated Model)은 상호 보완적인 수명주기 관리 도구(Lifecycle Management Tools)를 통해 등록되고 배포되어 개발 활동, 실험적 근거(Experimental Evidence) 및 프로덕션 릴리스(Production Release) 간의 추적 가능한 연결을 구축한다.

Kubeflow는 확장 가능한 기계학습 운영(Scalable Machine Learning Operations)을 위한 광범위한 기능을 제공하지만, 도입 과정에서 인프라 및 운영 복잡성(Infrastructure and Operational Complexity)이 증가할 수 있다. 조직은 쿠버네티스 클러스터(Kubernetes Cluster)를 유지보수하고, 저장소와 네트워킹을 구성하며, 소프트웨어 의존성을 관리하고, 분산 워크로드(Distributed Workload)를 모니터링해야 한다. 소규모 개발팀은 경량 대안(Lightweight Alternative)을 선호할 수 있지만, 여러 기계학습 프로젝트를 운영하는 조직은 Kubeflow의 표준화되고 확장 가능한 아키텍처(Standardized and Extensible Architecture)를 통해 이점을 얻을 수 있다.

궁극적으로 Kubeflow는 대화형 개발(Interactive Development), 파이프라인 오케스트레이션(Pipeline Orchestration), 분산 학습(Distributed Training), 하이퍼파라미터 최적화(Hyperparameter Optimization) 및 모델 서빙(Model Serving)을 연결하는 통합 기계학습 플랫폼(Integrated Machine Learning Platform)을 구축하기 위한 쿠버네티스 네이티브 기반을 제공한다. 모듈형 생태계(Modular Ecosystem)는 조직이 특화된 구성 요소를 기존 MLOps 기술과 결합할 수 있도록 한다. 체계적인 인프라 관리(Infrastructure Management)와 워크플로 자동화(Workflow Automation)를 통해 Kubeflow는 확장 가능하고 재현 가능하며 유지보수 가능한 프로덕션 AI 시스템을 지원한다.

## 07.03 Airflow [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Apache Airflow는 복잡한 연산 워크플로(Computational Workflow)를 정의하고, 스케줄링하며, 실행하고, 모니터링하도록 설계된 오픈소스(Open Source) 워크플로 오케스트레이션 플랫폼(Workflow Orchestration Platform)이다. 기계학습 운영(Machine Learning Operations, MLOps)에서 Airflow는 데이터 처리(Data Processing), 모델 학습(Model Training), 평가(Evaluation) 및 배포(Deployment) 활동을 조정하기 위한 체계적인 메커니즘을 제공한다. 프로그래밍 가능한 아키텍처(Programmable Architecture)를 통해 조직은 수동으로 실행되는 기계학습 절차를 자동화되고 유지보수 가능한 운영 파이프라인(Operational Pipeline)으로 전환할 수 있다.

Airflow의 기본적인 추상화(Abstraction)는 명시적으로 정의된 의존성을 갖는 상호 연결된 작업의 집합으로 워크플로를 표현하는 방향성 비순환 그래프(Directed Acyclic Graph, DAG)이다. 각 작업(Task)은 특정 연산을 수행하며, 방향성 관계(Directed Relationship)는 실행 순서(Execution Order)를 결정한다. 비순환 구조(Acyclic Structure)는 순환 의존성(Circular Dependency)을 방지하여 오케스트레이션 시스템이 독립적으로 실행할 수 있는 작업과 선행 연산이 완료될 때까지 대기해야 하는 작업을 식별할 수 있도록 한다.

Airflow 워크플로는 파이썬(Python)을 사용하여 프로그래밍 방식으로 정의되므로 엔지니어는 유연하고 재사용 가능한 파이프라인 정의(Pipeline Definition)를 구축할 수 있다. 워크플로 구성(Workflow Configuration)은 애플리케이션 코드(Application Code) 및 인프라 명세(Infrastructure Specification)와 함께 버전 관리 저장소(Version-controlled Repository)에서 관리될 수 있다. 이러한 코드 기반 워크플로(Workflow-as-Code) 접근 방식은 유지보수성(Maintainability)을 향상시키고, 협업 개발(Collaborative Development)을 지원하며, 운영 파이프라인의 변경 사항에 대한 체계적인 테스트와 검토를 가능하게 한다.

Airflow 내부의 작업은 실행 가능한 연산을 정의하는 오퍼레이터(Operator) 또는 데코레이터가 적용된 파이썬 함수(Decorated Python Function)를 통해 구현된다. 오퍼레이터는 파이썬 함수, 셸 명령어(Shell Command), 데이터베이스 질의(Database Query), 컨테이너화된 애플리케이션(Containerized Application) 및 외부 서비스 요청(External Service Request)을 실행할 수 있다. 기계학습 엔지니어는 이러한 메커니즘을 활용하여 데이터 변환 프로세스(Data Transformation Process)를 시작하고, 모델 학습 작업을 실행하며, 평가 스크립트(Evaluation Script)를 수행하고, 상호 보완적인 MLOps 플랫폼과 상호작용할 수 있다.

Airflow 스케줄러(Scheduler)는 작업 의존성(Task Dependency), 스케줄링 구성(Scheduling Configuration) 및 운영 조건(Operational Condition)을 평가하여 워크플로 실행을 조정한다. 작업이 실행 가능한 상태가 되면 구성된 실행기(Executor)가 해당 워크로드(Workload)의 실행 전달 방식을 결정한다. 배포 아키텍처(Deployment Architecture)에 따라 작업은 로컬 환경, 분산 작업자 프로세스(Distributed Worker Process) 또는 동적으로 할당되는 쿠버네티스 파드(Kubernetes Pod) 내부에서 실행될 수 있으며, 이를 통해 다양한 확장성 요구사항(Scalability Requirements)을 지원한다.

Airflow는 지원되는 스케줄링 메커니즘을 통해 시간 기반 스케줄링(Time-based Scheduling), 수동 실행(Manual Execution) 및 이벤트 기반 워크플로 활성화(Event-driven Workflow Activation)를 지원한다. 기계학습 파이프라인은 새롭게 수집된 데이터셋을 처리하고, 모델을 재학습(Retraining)하거나, 예측 결과를 생성하기 위해 주기적으로 실행될 수 있다. 이벤트 기반 실행(Event-driven Execution)은 관련 데이터 자산(Data Asset)이 업데이트될 때 후속 워크플로(Downstream Workflow)를 시작하여 불필요한 연산을 감소시키고 상호 연결된 처리 시스템 간의 조정 능력을 향상시킬 수 있다.

데이터 수집(Data Ingestion)과 전처리(Preprocessing)는 MLOps 아키텍처에서 Airflow의 대표적인 활용 분야이다. 개별 작업은 데이터베이스(Database), 객체 저장소 시스템(Object Storage System), 애플리케이션 인터페이스(Application Interface) 및 외부 데이터 소스(External Data Source)에서 정보를 가져올 수 있다. 후속 작업은 데이터 검증(Data Validation), 정제(Data Cleaning), 변환(Data Transformation) 및 특징 생성(Feature Generation)을 수행한다. 명시적인 의존성(Explicit Dependency)은 필요한 데이터 준비 작업(Data Preparation Operation)이 성공적으로 완료된 이후에만 모델 학습이 시작되도록 보장한다.

모델 학습 워크플로(Model Training Workflow)는 Airflow를 특화된 기계학습 프레임워크 및 분산 컴퓨팅 플랫폼(Distributed Computing Platform)과 통합할 수 있다. Airflow는 오케스트레이션 계층(Orchestration Layer) 내부에서 학습 알고리즘(Learning Algorithm)을 직접 구현하는 대신 적절한 실행 인터페이스(Execution Interface)를 사용하여 외부 학습 프로세스(External Training Process)를 조정한다. 이러한 기능 분리(Separation)를 통해 학습 워크로드는 전용 컴퓨팅 자원(Dedicated Computational Resources)을 활용하면서 워크플로 의존성과 실행 상태(Execution Status)에 대한 중앙집중형 제어(Centralized Control)를 유지할 수 있다.

실험 추적(Experiment Tracking)과 모델 수명주기 관리(Model Lifecycle Management)는 MLflow 및 Weights & Biases와 같은 플랫폼과의 통합을 통해 구현할 수 있다. Airflow 작업은 학습 실험(Training Experiment)을 시작하고, 평가 결과(Evaluation Results)를 가져오며, 후보 모델(Candidate Model)을 비교하고, 검증된 산출물(Validated Artifacts)을 등록할 수 있다. 조건부 실행 메커니즘(Conditional Execution Mechanism)은 사전에 정의된 성능 요구사항(Performance Requirements)과 운영 검증 기준(Operational Validation Criteria)이 충족된 경우에만 후속 배포 절차가 진행되도록 한다.

Airflow는 구성 가능한 재시도(Retry), 재시도 지연시간(Retry Delay), 시간 초과(Timeout) 및 작업 상태 관리(Task State Management)를 통해 실행 실패(Execution Failure)를 관리하는 메커니즘을 제공한다. 실패한 작업은 성공적으로 완료된 선행 연산(Upstream Operation)을 반드시 반복하지 않고도 재시도할 수 있다. 엔지니어는 반복 실행으로 인해 데이터 불일치(Inconsistent Data)나 의도하지 않은 부작용(Unintended Side Effects)이 발생하지 않도록 작업을 멱등성(Idempotency)을 갖도록 설계해야 하며, 이를 통해 워크플로 신뢰성(Workflow Reliability)과 운영 복구 능력(Operational Recovery Capability)을 향상시킬 수 있다.

Airflow 작업 간의 통신은 작업들이 소규모 값과 실행 메타데이터(Execution Metadata)를 교환할 수 있도록 하는 교차 통신(Cross-Communication, XCom)을 통해 구현할 수 있다. 그러나 대규모 데이터셋(Large Dataset), 모델 가중치(Model Weights) 및 중간 산출물(Intermediate Artifacts)은 일반적으로 외부 저장소 시스템(External Storage System)에서 관리해야 한다. 작업 간에 대용량 객체를 직접 전송하는 대신 산출물 위치(Artifact Location)와 식별자(Identifier)를 교환함으로써 오케스트레이션 오버헤드(Orchestration Overhead)를 감소시키고 확장성(Scalability)을 향상시킬 수 있다.

Airflow 웹 인터페이스(Web Interface)는 워크플로 실행, 작업 의존성, 실행 이력(Execution History) 및 운영 실패(Operational Failure)에 대한 중앙집중형 가시성(Centralized Visibility)을 제공한다. 엔지니어는 작업 상태(Task State)를 확인하고, 실행 로그(Execution Log)에 접근하며, 병목 현상(Bottleneck)을 식별하고, 실패한 파이프라인 실행을 분석할 수 있다. 외부 모니터링 및 알림 시스템(Monitoring and Notification System)과의 통합을 통해 조직은 운영 이상 현상(Operational Anomaly)을 감지하고 워크플로 실패가 후속 서비스(Downstream Service)에 중대한 영향을 미치기 전에 대응할 수 있다.

보안(Security)과 구성 관리(Configuration Management)는 Airflow를 기업 기계학습 인프라(Enterprise Machine Learning Infrastructure)와 통합할 때 필수적인 요소이다. 연결 관리(Connections)와 비밀정보 관리(Secrets Management) 메커니즘은 데이터베이스, 클라우드 서비스(Cloud Service) 및 외부 실행 플랫폼(External Execution Platform)에 대한 통제된 접근을 지원한다. 민감한 정보(Sensitive Information)를 보호하고 프로덕션 워크플로에 대한 무단 접근(Unauthorized Access)을 방지하기 위해 역할 기반 접근 제어(Role-based Access Control), 안전한 자격 증명 저장(Secure Credential Storage) 및 워크로드 격리(Workload Isolation)를 적절하게 구성해야 한다.

Airflow는 강력한 오케스트레이션 기능을 제공하지만, 본질적으로 기계학습 학습 프레임워크(Machine Learning Training Framework), 모델 레지스트리(Model Registry) 또는 실시간 스트림 처리 엔진(Real-time Stream Processing Engine)은 아니다. Airflow의 아키텍처는 특히 유한한 의존성 기반 워크플로(Finite Dependency-driven Workflow)와 예약된 배치 연산(Scheduled Batch Operation)에 적합하다. 조직은 운영 요구사항에 따라 연속 스트리밍(Continuous Streaming), 저지연 추론(Low-latency Inference), 분산 모델 학습(Distributed Model Training) 및 모델 거버넌스(Model Governance)를 위한 특화된 기술을 통합해야 한다.

궁극적으로 Apache Airflow는 데이터 엔지니어링(Data Engineering)과 기계학습 운영(Machine Learning Operations)을 연결하기 위한 유연한 오케스트레이션 기반(Flexible Orchestration Foundation)을 구축한다. 프로그래밍 가능한 워크플로 정의(Programmable Workflow Definition), 의존성 관리(Dependency Management), 스케줄링 기능(Scheduling Capability) 및 장애 복구 메커니즘(Failure Recovery Mechanism)은 복잡한 AI 파이프라인 전반에서 신뢰성 높은 자동화(Reliable Automation)를 지원한다. 상호 보완적인 MLOps 도구와의 통합을 통해 Airflow는 조직이 확장 가능하고, 관측 가능하며, 재현 가능하고, 유지보수 가능한 기계학습 워크플로를 구축할 수 있도록 한다.

## 07.04 TFX [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

TensorFlow Extended(TFX)는 신뢰성 높은 기계학습 파이프라인(Machine Learning Pipeline)을 구축하고, 자동화하며, 유지보수하도록 설계된 오픈소스(Open Source) 기반의 프로덕션 지향 기계학습 플랫폼(Production-oriented Machine Learning Platform)이다. 데이터 수집(Data Ingestion), 검증(Validation), 변환(Transformation), 학습(Training), 평가(Evaluation) 및 배포 준비(Deployment Preparation)를 위한 표준화된 구성 요소를 제공함으로써 TensorFlow 생태계를 모델 개발 영역 이상으로 확장한다. 주요 목적은 일관되고 재현 가능한 프로덕션 기계학습 워크플로를 구축하는 것이다.

TFX의 아키텍처(Architecture)는 기계학습 수명주기(Machine Learning Lifecycle) 전반에서 특화된 연산을 수행하는 모듈형 파이프라인 구성 요소(Modular Pipeline Component)를 기반으로 한다. 각 구성 요소는 입력 산출물(Input Artifacts)을 받아 정의된 연산 프로세스(Computational Process)를 실행하고 후속 단계를 위한 출력 산출물(Output Artifacts)을 생성한다. 구성 요소 간의 명시적인 의존성(Explicit Dependency)은 구조화된 실행 워크플로(Structured Execution Workflow)를 구축하여 엔지니어가 추적성(Traceability)과 운영 일관성(Operational Consistency)을 유지하면서 복잡한 프로세스를 자동화할 수 있도록 한다.

ExampleGen은 일반적인 TFX 파이프라인에서 초기 데이터 수집 구성 요소(Data Ingestion Component)를 나타낸다. 지원되는 외부 데이터 소스(External Data Source)로부터 데이터셋을 가져와 후속 처리(Downstream Processing)에 적합한 표준화된 표현(Standardized Representation)으로 변환한다. ExampleGen은 데이터셋을 학습 및 평가 부분집합(Training and Evaluation Subset)으로 분할하는 기능도 지원한다. 일관된 데이터 수집 절차(Ingestion Procedure)는 후속 파이프라인 구성 요소가 적절하게 구조화되고 식별 가능한 데이터 산출물(Data Artifacts)을 기반으로 동작하도록 지원한다.

StatisticsGen은 입력 데이터셋의 분포(Distribution)와 속성(Property)을 특성화하는 기술 통계량(Descriptive Statistics)을 생성한다. 특징 값(Feature Value), 결측 데이터(Missing Data), 범주형 빈도(Categorical Frequency), 수치형 분포(Numerical Distribution) 및 기타 통계적 특성(Statistical Characteristics)을 분석한다. 이러한 통계 정보는 자동화된 데이터 검증(Automated Data Validation)을 위한 기반을 제공하며, 엔지니어가 높은 연산 비용이 요구되는 모델 학습 절차를 시작하기 전에 데이터셋 구성(Dataset Composition)의 예상하지 못한 변화를 식별할 수 있도록 한다.

SchemaGen은 관측된 데이터셋의 통계적 속성(Statistical Properties)을 기반으로 초기 데이터 스키마(Data Schema)를 도출한다. 스키마는 예상되는 특징 유형(Feature Type), 값의 정의역(Value Domain), 존재 요구사항(Presence Requirements) 및 구조적 제약조건(Structural Constraints)을 정의한다. 엔지니어는 자동으로 생성된 스키마를 검토하고 개선하여 애플리케이션별 요구사항(Application-specific Requirements)을 반영할 수 있다. 통제된 스키마(Controlled Schema)는 선행 데이터 엔지니어링 프로세스(Upstream Data Engineering Process)와 후속 기계학습 구성 요소 간의 공식적인 데이터 계약(Data Contract)을 구축한다.

ExampleValidator는 데이터셋 통계량(Dataset Statistics)을 예상 스키마(Expected Schema)와 비교하여 이상 현상(Anomaly)과 잠재적인 데이터 품질 문제(Data Quality Issue)를 식별한다. 감지되는 문제에는 누락된 특징(Missing Feature), 예상하지 못한 데이터 유형(Unexpected Data Type), 유효하지 않은 범주형 값(Invalid Categorical Value) 및 통계적 제약조건(Statistical Constraints) 위반이 포함될 수 있다. TFX는 검증 절차를 자동화된 파이프라인에 통합함으로써 조직이 문제가 있는 입력을 조기에 감지하고 부적합한 데이터셋이 모델 학습 단계에 도달하지 않도록 방지하는 정책을 구현할 수 있도록 한다.

Transform 구성 요소는 TensorFlow Transform을 통해 일관된 데이터 전처리(Data Preprocessing)와 특징 공학(Feature Engineering)을 구현한다. 정규화(Normalization), 어휘 집합 구축(Vocabulary Construction), 범주형 인코딩(Categorical Encoding) 및 특징 추출(Feature Extraction)과 같은 연산은 재사용 가능한 변환(Reusable Transformation)으로 정의될 수 있다. 변환 매개변수(Transformation Parameter)는 일반적으로 학습 데이터셋에 해당하는 지정된 분석 데이터(Analysis Data)로부터 도출되며, 이후 평가 데이터와 프로덕션 추론 입력(Production Inference Input)에 일관되게 적용된다.

학습-서빙 일관성(Training-Serving Consistency)은 TFX의 중요한 설계 원칙(Design Principle)이다. 모델 학습과 프로덕션 추론 과정에서 사용되는 전처리 절차의 차이는 학습-서빙 불일치(Training-Serving Skew)를 유발하고 예측 신뢰성(Predictive Reliability)을 저하시킬 수 있다. TensorFlow Transform은 내보낸 모델 패키지(Exported Model Package)에 통합될 수 있는 재사용 가능한 변환 그래프(Reusable Transformation Graph)를 생성하여 호환되는 전처리 연산이 학습 환경과 서빙 환경 전반에서 일관성을 유지하도록 한다.

Trainer 구성 요소는 검증되고 변환된 데이터셋을 사용하여 모델 학습(Model Training)을 조정한다. 엔지니어는 지원되는 인터페이스를 통해 모델 정의(Model Definition), 최적화 절차(Optimization Procedure), 학습 구성(Training Configuration) 및 평가 로직(Evaluation Logic)을 제공한다. Trainer는 적절하게 구성된 경우 분산 실행(Distributed Execution)을 포함하여 다양한 TensorFlow 아키텍처와 학습 전략(Training Strategy)을 수용할 수 있다. 출력에는 일반적으로 체계적인 평가와 배포 준비에 적합한 학습된 모델 산출물(Trained Model Artifacts)이 포함된다.

Tuner 구성 요소는 KerasTuner와 같은 호환 가능한 튜닝 메커니즘(Tuning Mechanism)과의 통합을 통해 자동화된 하이퍼파라미터 최적화(Automated Hyperparameter Optimization)를 지원한다. 여러 학습 구성은 사전에 정의된 목적 지표(Objective Metrics)를 기준으로 평가되어 유망한 학습률(Learning Rate), 아키텍처 매개변수(Architectural Parameter) 및 정규화 설정(Regularization Settings)의 조합을 식별할 수 있다. 선택된 하이퍼파라미터는 이후 Trainer 구성 요소에 전달되어 실험(Experimentation)과 프로덕션 학습(Production Training) 간의 구조화된 관계를 구축할 수 있다.

Evaluator 구성 요소는 TensorFlow Model Analysis(TFMA)를 사용하여 학습된 모델의 성능을 분석한다. 평가에는 종합 지표(Aggregate Metrics), 특정 데이터 슬라이스(Data Slice)에 대한 성능 및 이전에 승인된 기준 모델(Baseline Model)과의 비교가 포함될 수 있다. 엔지니어는 후보 모델(Candidate Model)이 배포 요구사항(Deployment Requirements)을 충족하는지 판단하기 위해 지표 임계값(Metric Threshold)과 허용 가능한 성능 변화(Acceptable Performance Change)를 정의할 수 있으며, 이를 통해 기존의 학습 정확도(Training Accuracy)를 넘어서는 체계적인 검증을 지원한다.

Pusher 구성 요소는 검증된 모델을 지정된 서빙 목적지(Serving Destination)로 조건부 내보내기(Conditional Export)하는 과정을 관리한다. 평가 결과와 기타 구성된 검증 신호(Validation Signal)는 후보 모델이 릴리스(Release) 조건을 충족하는지 결정할 수 있다. 승인된 모델 산출물(Approved Model Artifacts)은 서빙 인프라(Serving Infrastructure)가 모니터링하는 저장소 위치(Storage Location)로 전송될 수 있다. 검증과 릴리스 간의 이러한 기능 분리(Separation)는 확립된 품질 요구사항(Quality Requirements)을 충족하지 못하는 모델이 배포될 위험을 감소시킨다.

기계학습 메타데이터(Machine Learning Metadata, MLMD)는 파이프라인 실행(Pipeline Execution), 산출물 속성(Artifact Properties) 및 생성된 자원 간의 관계를 기록하기 위한 인프라를 제공한다. 메타데이터를 통해 엔지니어는 학습된 모델과 연계된 데이터셋, 변환 출력(Transformation Output), 학습 구성 및 평가 결과를 역추적할 수 있다. 이러한 계보 정보(Lineage Information)는 재현성(Reproducibility), 디버깅(Debugging), 운영 감사(Operational Auditing) 및 예상하지 못한 모델 동작(Model Behavior)에 대한 효율적인 분석을 지원한다.

TFX 파이프라인은 Apache Airflow, Kubeflow Pipelines 및 로컬 실행 메커니즘(Local Execution Mechanism)을 포함한 호환 가능한 오케스트레이션 환경(Orchestration Environment)을 통해 실행될 수 있다. 오케스트레이션 계층(Orchestration Layer)은 해당 기능에 따라 구성 요소 의존성(Component Dependency), 실행 스케줄링(Execution Scheduling), 자원 할당(Resource Allocation) 및 운영 모니터링(Operational Monitoring)을 조정한다. 조직은 예약된 재학습(Scheduled Retraining), 데이터 기반 트리거 워크플로(Data-triggered Workflow) 및 통제된 모델 업데이트(Controlled Model Update)를 지원하기 위해 파이프라인 실행을 외부 자동화 시스템(External Automation System)과 통합할 수 있다.

궁극적으로 TensorFlow Extended는 데이터 품질(Data Quality), 재현성(Reproducibility), 변환 일관성(Transformation Consistency) 및 통제된 모델 배포(Controlled Model Deployment)를 강조하는 프로덕션 기계학습 시스템을 구축하기 위한 구조화된 기반을 제공한다. 모델 서빙(Model Serving), 모니터링(Monitoring), 보안(Security) 및 기업 거버넌스(Enterprise Governance)를 위해 추가적인 인프라가 필요할 수 있지만, TFX의 모듈형 구성 요소(Modular Component)는 실험적 모델 개발(Experimental Model Development)과 신뢰성 높고 유지보수 가능한 프로덕션 AI 운영(Production AI Operations)을 연결하는 일관된 파이프라인 아키텍처(Coherent Pipeline Architecture)를 구축한다.

## 07.05 WandB [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Weights & Biases(W&B)는 AI 워크플로(AI Workflow)의 재현성(Reproducibility), 관측 가능성(Observability) 및 협업 관리(Collaborative Management)를 향상시키도록 설계된 기계학습 개발 및 실험 관리 플랫폼(Machine Learning Development and Experiment Management Platform)이다. 기계학습 운영(Machine Learning Operations, MLOps)에서 W&B는 다양한 개발 환경에 걸쳐 실험 추적(Experiment Tracking), 성능 시각화(Performance Visualization), 하이퍼파라미터 최적화(Hyperparameter Optimization), 산출물 관리(Artifact Management) 및 모델 수명주기 조정(Model Lifecycle Coordination)을 위한 기능을 제공한다.

실험 추적(Experiment Tracking)은 W&B의 가장 기본적인 기능 중 하나이다. 각 모델 학습 실행(Model Training Execution)은 하이퍼파라미터(Hyperparameter), 평가 지표(Evaluation Metrics), 구성 설정(Configuration Settings) 및 컴퓨팅 자원 정보(Computational Resource Information)를 포함하는 개별 실행 기록(Run)으로 저장될 수 있다. 이러한 기록을 통해 엔지니어는 실험 결과를 체계적으로 비교하고, 효과적인 학습 구성(Training Configuration)을 식별하며, 모델 성능(Model Performance)에 영향을 미치는 요인을 분석할 수 있다.

W&B 소프트웨어 개발 키트(Software Development Kit, SDK)는 실험 추적 기능을 기계학습 애플리케이션에 통합하기 위한 프로그래밍 인터페이스(Programmable Interface)를 제공한다. 엔지니어는 학습 코드(Training Code) 내부에서 실험 실행(Experimental Run)을 초기화하고, 구성 매개변수(Configuration Parameter)를 기록하며, 성능 지표(Performance Metrics)를 직접 로깅(Logging)할 수 있다. PyTorch, TensorFlow, Keras 및 Hugging Face와 같은 프레임워크와의 통합은 구현 오버헤드(Implementation Overhead)를 감소시키고 다양한 모델 아키텍처(Model Architecture)에서 일관된 실험 관리를 지원한다.

모델 학습 과정에서 W&B는 학습 손실(Training Loss), 검증 정확도(Validation Accuracy), 학습률(Learning Rate) 및 평가 점수(Evaluation Score)와 같은 지표를 수집하고 시각화할 수 있다. 이러한 측정값은 중앙집중형 대시보드(Centralized Dashboard) 내부에서 대화형 시계열 표현(Interactive Time-series Representation)으로 표시될 수 있다. 학습 동작(Training Behavior)에 대한 지속적인 가시성(Continuous Visibility)을 통해 엔지니어는 높은 비용이 요구되는 실험이 완료되기 전에 수렴 문제(Convergence Problem), 과적합(Overfitting), 불안정한 최적화(Unstable Optimization) 및 예상하지 못한 성능 저하(Performance Degradation)를 식별할 수 있다.

W&B는 기계학습 실험 과정에서 컴퓨팅 자원 활용률(Computational Resource Utilization)에 대한 모니터링도 지원한다. 시스템 지표(System Metrics)에는 실행 환경(Execution Environment)에 따라 CPU 활용률(CPU Utilization), GPU 활용률(GPU Utilization), 메모리 사용량(Memory Consumption) 및 하드웨어 온도(Hardware Temperature)가 포함될 수 있다. 인프라 측정값(Infrastructure Measurements)과 모델 성능 지표를 결합함으로써 엔지니어는 연산 병목 현상(Computational Bottleneck)을 식별하고, 하드웨어 효율성(Hardware Efficiency)을 평가하며, 학습 워크로드(Training Workload) 전반의 자원 할당(Resource Allocation)을 최적화할 수 있다.

하이퍼파라미터 최적화(Hyperparameter Optimization)는 사전에 정의된 탐색 구성(Search Configuration)을 사용하여 여러 실험 실행을 조정하는 W&B Sweeps를 통해 구현할 수 있다. 엔지니어는 매개변수 범위(Parameter Range), 최적화 목적(Optimization Objective) 및 격자 탐색(Grid Search), 무작위 탐색(Random Search), 베이지안 최적화(Bayesian Optimization)와 같은 탐색 전략(Search Strategy)을 지정한다. 자동화된 실행(Automated Execution)과 중앙집중형 결과 집계(Centralized Result Aggregation)는 수동 실험(Manual Experimentation)을 감소시키면서 모델 구성에 대한 체계적인 탐색을 가능하게 한다.

W&B Artifacts는 기계학습 워크플로 전반에서 생성되는 데이터셋(Dataset), 학습된 모델(Trained Model), 전처리 출력(Preprocessing Output) 및 기타 자원에 대한 버전 관리(Versioned Management) 기능을 제공한다. 각 산출물(Artifact)은 메타데이터(Metadata), 버전 식별자(Version Identifier) 및 실험 실행과의 관계에 연결될 수 있다. 이러한 메커니즘은 입력 자원(Input Resources)과 생성된 출력(Generated Output) 간의 추적 가능한 연결(Traceable Connection)을 구축하여 재현성과 모델 개발 이력(Model Development History)에 대한 체계적인 분석을 지원한다.

산출물 계보(Artifact Lineage)를 통해 엔지니어는 특정 모델의 생성에 기여한 데이터셋 버전(Dataset Version), 전처리 절차(Preprocessing Procedure) 및 학습 실행(Training Execution)을 확인할 수 있다. 예상하지 못한 모델 동작(Model Behavior)이 발생하면 기록된 관계는 성능 저하의 잠재적인 원인(Potential Source of Degradation)을 식별하기 위한 근거를 제공한다. 실험 자원(Experimental Resources) 간의 명시적인 의존성(Explicit Dependency)을 유지하는 것은 통제된 모델 업데이트(Controlled Model Update), 비교 평가(Comparative Evaluation) 및 조직 지식 관리(Organizational Knowledge Management)에도 기여한다.

W&B Tables는 기계학습 예측(Machine Learning Prediction), 평가 결과(Evaluation Results) 및 관련 메타데이터에 대한 구조화된 로깅(Structured Logging)과 대화형 분석(Interactive Analysis)을 지원한다. 엔지니어는 개별 샘플(Individual Sample)을 검토하고, 예측 출력(Predicted Output)과 실제 출력(Actual Output)을 비교하며, 다양한 데이터 범주(Data Category)에서 발생하는 실패 패턴(Failure Pattern)을 분석할 수 있다. 이러한 기능은 모델 평가(Model Evaluation)를 종합 성능 지표(Aggregate Performance Metrics) 이상의 영역으로 확장하고, 체계적인 오류 분석(Error Analysis)과 데이터셋 품질 개선(Dataset Quality Improvement)을 위한 기반을 제공한다.

협업 기반 실험 관리(Collaborative Experiment Management)는 공유 프로젝트(Shared Project), 작업 공간(Workspace), 대시보드(Dashboard) 및 보고서(Report)를 통해 지원된다. 연구자와 엔지니어는 공통 환경(Common Environment)에서 실험 실행을 구성하고, 연구 결과를 공유하며, 모델 개발 전략(Model Development Strategy)을 비교할 수 있다. 공유된 실험 기록(Shared Experimental Records)은 중복 작업(Duplicated Work)을 감소시키고 데이터 과학자(Data Scientist), 기계학습 엔지니어(Machine Learning Engineer), 인프라 전문가(Infrastructure Specialist) 및 운영팀(Operational Team) 간의 의사소통을 향상시킨다.

W&B Registry는 버전이 관리되는 모델 산출물(Versioned Model Artifacts)과 기타 기계학습 자원을 수명주기(Lifecycle) 전반에 걸쳐 체계적으로 구성하기 위한 기능을 제공한다. 컬렉션(Collection), 별칭(Alias) 및 관련 메타데이터는 후보 모델(Candidate Model)과 승인된 모델 버전(Approved Model Version)을 통제된 방식으로 식별하는 데 활용될 수 있다. 외부 검증 및 배포 워크플로(External Validation and Deployment Workflow)와의 통합을 통해 조직은 실험(Experimentation), 모델 승인(Model Approval) 및 프로덕션 릴리스(Production Release) 간의 체계적인 전환을 구축할 수 있다.

W&B는 Apache Airflow, Kubeflow Pipelines 및 지속적 통합 시스템(Continuous Integration System)과 같은 오케스트레이션 프레임워크(Orchestration Framework)와 통합될 수 있다. 자동화된 학습 워크플로(Automated Training Workflow)는 중앙집중형 프로젝트(Centralized Project) 내부에 실험 구성(Experimental Configuration), 평가 지표 및 생성된 산출물을 기록할 수 있다. 이후 외부 자동화 메커니즘(External Automation Mechanism)은 기록된 결과를 활용하여 모델 선택(Model Selection), 검증 의사결정(Validation Decision), 배포 준비(Deployment Preparation) 및 예약된 재학습(Scheduled Retraining) 활동을 지원할 수 있다.

보안(Security)과 배포 고려사항(Deployment Considerations)은 기업 환경(Enterprise Environment)에서 W&B를 도입할 때 중요한 요소이다. 조직은 적절한 접근 권한(Access Permission), 자격 증명 관리 절차(Credential Management Procedure), 데이터 보존 정책(Data Retention Policy) 및 산출물 저장소 구성(Artifact Storage Configuration)을 수립해야 한다. 사용 가능한 배포 옵션(Deployment Option)과 조직의 요구사항에 따라 관리형 인프라(Managed Infrastructure) 또는 자체 관리형 인프라(Self-managed Infrastructure)는 서로 다른 수준의 운영 통제(Operational Control)와 데이터 기밀성(Data Confidentiality)을 지원할 수 있다.

W&B는 광범위한 실험 관리 기능을 제공하지만, 워크플로 오케스트레이션(Workflow Orchestration), 분산 학습 인프라(Distributed Training Infrastructure) 또는 프로덕션 추론 플랫폼(Production Inference Platform)을 독립적으로 대체하지는 않는다. 주요 강점은 실험 관측 가능성(Experimental Observability), 재현성(Reproducibility), 최적화(Optimization), 산출물 추적성(Artifact Traceability) 및 협업(Collaboration)에 있다. 따라서 포괄적인 프로덕션 기계학습 아키텍처(Comprehensive Production Machine Learning Architecture)를 구축하기 위해서는 상호 보완적인 MLOps 기술과의 통합이 필요하다.

궁극적으로 Weights & Biases는 기계학습 운영의 실험 및 개발 영역(Experimental and Developmental Dimensions)을 관리하기 위한 체계적인 기반을 구축한다. 학습 구성(Training Configuration), 성능 측정값(Performance Measurements), 컴퓨팅 자원(Computational Resources) 및 버전 관리된 산출물(Versioned Artifacts)을 연결함으로써 모델 개발 전반의 투명성(Transparency)을 향상시킨다. 이러한 기능은 효율적인 실험(Efficient Experimentation), 근거 기반 모델 선택(Evidence-based Model Selection) 및 프로덕션 AI 시스템(Production AI System)으로의 신뢰성 높은 전환(Reliable Transition)을 지원한다.

## 07.06 Seldon and KServe [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Seldon Core와 KServe는 쿠버네티스(Kubernetes) 환경에서 기계학습 추론 서비스(Machine Learning Inference Service)를 배포하고, 관리하며, 확장하도록 설계된 오픈소스(Open Source) 모델 서빙 프레임워크(Model Serving Framework)이다. 두 프레임워크는 학습된 모델(Trained Model)을 신뢰성 높은 프로덕션 서비스(Production Service)로 전환하는 과정에서 발생하는 운영상의 문제를 해결한다. 이러한 아키텍처는 표준화된 배포 메커니즘(Standardized Deployment Mechanism), 추론 인터페이스(Inference Interface), 자원 관리 기능(Resource Management Capability) 및 광범위한 기계학습 운영(Machine Learning Operations, MLOps) 생태계와의 통합을 제공한다.

기존의 모델 배포(Model Deployment)에서는 엔지니어가 사용자 정의 추론 서버(Custom Inference Server)를 구현하고, 네트워킹 인프라(Networking Infrastructure)를 구성하며, 컴퓨팅 자원(Computational Resources)을 관리하고, 모니터링 메커니즘(Monitoring Mechanism)을 개발해야 하는 경우가 많다. Seldon Core와 KServe는 일반적인 서빙 요구사항(Serving Requirements)을 캡슐화하는 쿠버네티스 네이티브 추상화(Kubernetes-native Abstraction)를 통해 이러한 활동을 단순화한다. 선언적 구성(Declarative Configuration)을 통해 엔지니어는 원하는 배포 특성을 정의할 수 있으며, 컨트롤러(Controller)는 기반 인프라와 서비스 수명주기(Service Lifecycle)를 조정한다.

Seldon Core는 다양한 기계학습 프레임워크와 서빙 아키텍처(Serving Architecture)를 수용하는 프로덕션 추론 시스템(Production Inference System)을 구축하기 위한 유연한 프레임워크를 제공한다. TensorFlow, PyTorch, scikit-learn, XGBoost 및 기타 기술을 사용하여 개발된 모델은 호환 가능한 모델 서버(Model Server) 또는 사용자 정의 추론 구성 요소(Customized Inference Component)를 통해 배포될 수 있다. 이러한 유연성(Flexibility)을 통해 조직은 이기종 기계학습 환경(Heterogeneous Machine Learning Environment) 전반에서 일관된 배포 방식(Deployment Practice)을 구축할 수 있다.

Seldon Core의 중요한 아키텍처 기능 중 하나는 추론 파이프라인(Inference Pipeline)과 연산 그래프(Computational Graph)를 구축하는 것이다. 개별 구성 요소는 상호 연결된 서빙 워크플로(Serving Workflow) 내부에서 전처리(Preprocessing), 모델 추론(Model Inference), 후처리(Postprocessing) 및 의사결정 집계(Decision Aggregation)를 수행할 수 있다. Seldon Core의 버전에 따라 서로 다른 자원 정의(Resource Definition)와 실행 메커니즘(Execution Mechanism)이 이러한 아키텍처를 지원하여 엔지니어가 독립형 모델 엔드포인트(Standalone Model Endpoint)를 넘어서는 복잡한 예측 서비스(Prediction Service)를 구현할 수 있도록 한다.

Seldon Core는 쿠버네티스 사용자 정의 자원(Kubernetes Custom Resource)과 서빙 인프라를 관리하는 특화된 컨트롤러(Specialized Controller)를 통해 모델 배포를 지원한다. 엔지니어는 선언적 명세(Declarative Specification)를 사용하여 모델 위치(Model Location), 런타임 환경(Runtime Environment), 연산 요구사항(Computational Requirements) 및 서비스 구성(Service Configuration)을 정의할 수 있다. 프레임워크는 이러한 구성을 실제 운영 가능한 서빙 자원(Operational Serving Resources)으로 변환하여 개별 컨테이너와 네트워킹 구성 요소(Networking Component)를 수동으로 구성해야 하는 필요성을 감소시킨다.

KServe는 표준화된 추론 서비스(Standardized Inference Service)를 중심으로 하는 쿠버네티스 네이티브 모델 서빙 아키텍처(Kubernetes-native Model Serving Architecture)를 제공한다. InferenceService 자원은 엔지니어가 모델 형식(Model Format), 저장소 위치(Storage Location), 런타임 구성(Runtime Configuration) 및 자원 할당(Resource Allocation)을 포함한 모델 서빙 요구사항을 정의할 수 있도록 한다. 쿠버네티스 컨트롤러(Kubernetes Controller)는 이러한 선언적 정의와 실제 인프라 상태(Infrastructure State)가 일치하도록 조정하여 자동화된 배포(Automated Deployment)와 프로덕션 추론 워크로드(Production Inference Workload)의 일관된 관리를 지원한다.

KServe는 호환 가능한 서빙 런타임(Serving Runtime)과 표준화된 추론 프로토콜(Standardized Inference Protocol)을 통해 여러 기계학습 프레임워크를 지원한다. 사전 구축된 런타임(Prebuilt Runtime)은 일반적으로 사용되는 모델 형식의 배포를 단순화할 수 있으며, 사용자 정의 런타임(Custom Runtime)은 특화된 추론 요구사항(Specialized Inference Requirements)을 수용한다. 모델 산출물(Model Artifacts)과 서빙 인프라 간의 이러한 기능 분리(Separation)를 통해 조직은 다양한 AI 애플리케이션과 컴퓨팅 환경(Computational Environment)에서 배포 메커니즘을 재사용할 수 있다.

추론 요청 처리(Inference Request Processing)는 두 프레임워크가 공통으로 제공하는 기본적인 기능이다. 클라이언트 애플리케이션(Client Application)은 일반적으로 HTTP 또는 gRPC 프로토콜을 사용하는 지원 인터페이스를 통해 예측 요청(Prediction Request)을 제출한다. 서빙 구성 요소(Serving Component)는 입력 데이터(Input Data)를 수신하고, 모델 추론을 실행하며, 구조화된 예측 결과(Structured Prediction Results)를 반환한다. 표준화된 추론 프로토콜은 클라이언트 애플리케이션, 모델 서버 및 상호 보완적인 인프라 구성 요소 간의 상호운용성(Interoperability)을 향상시킨다.

자동 확장(Automatic Scaling)은 모델 서빙 인프라가 변화하는 추론 워크로드(Inference Workload)에 동적으로 대응할 수 있도록 한다. 배포 모드(Deployment Mode)와 인프라 구성(Infrastructure Configuration)에 따라 Seldon Core와 KServe는 쿠버네티스 확장 메커니즘(Kubernetes Scaling Mechanism)과 통합되어 서빙 처리 용량(Serving Capacity)을 조정할 수 있다. 일부 구성에서는 비활성 상태에서 서비스 인스턴스 수를 0으로 축소하는 기능(Scale-to-Zero)도 지원하지만, 엔지니어는 콜드 스타트 지연시간(Cold-start Latency)과 애플리케이션별 가용성 요구사항(Application-specific Availability Requirements)을 고려해야 한다.

트래픽 관리(Traffic Management)는 업데이트된 모델을 프로덕션 환경(Production Environment)에 도입할 때 특히 중요하다. 지원되는 라우팅 메커니즘(Routing Mechanism)은 서로 다른 모델 버전(Model Version) 또는 서빙 엔드포인트(Serving Endpoint) 간에 추론 요청을 분배할 수 있다. 카나리 배포(Canary Deployment), 섀도 테스트(Shadow Testing) 및 통제된 트래픽 할당(Controlled Traffic Allocation)을 통해 조직은 기존 프로덕션 서비스를 즉시 교체하는 과정에서 발생하는 위험을 감소시키면서 실제와 유사한 운영 조건(Operational Condition)에서 후보 모델(Candidate Model)을 평가할 수 있다.

모델 서빙 관측 가능성(Model Serving Observability)은 추론 지연시간(Inference Latency), 요청 처리량(Request Throughput), 오류율(Error Rate) 및 컴퓨팅 자원 활용률(Computational Resource Utilization)과 같은 운영 지표(Operational Metrics)를 수집하는 것을 포함한다. Seldon Core와 KServe는 Prometheus 및 Grafana와 같은 모니터링 기술과 통합되어 중앙집중형 운영 가시성(Centralized Operational Visibility)을 제공할 수 있다. 이러한 통합은 엔지니어가 서빙 병목 현상(Serving Bottleneck)을 식별하고, 인프라 장애(Infrastructure Failure)를 감지하며, 배포된 모델이 확립된 서비스 수준 목표(Service-level Objective, SLO)를 충족하는지 평가할 수 있도록 지원한다.

고급 프로덕션 아키텍처(Advanced Production Architecture)는 상호 보완적인 구성 요소와 모니터링 서비스를 통해 모델 설명 가능성(Model Explainability), 예측 로깅(Prediction Logging) 및 드리프트 감지(Drift Detection) 기능을 통합할 수 있다. 기록된 추론 입력과 출력(Inference Input and Output)은 이후 모델 동작(Model Behavior)과 변화하는 데이터 분포(Data Distribution)에 대한 분석을 지원할 수 있다. 그러나 이러한 기능은 기본 서빙 구성(Default Serving Configuration)에서 보편적으로 제공되는 것이 아니라 적절한 통합(Integration), 구성(Configuration) 및 데이터 거버넌스(Data Governance) 방식이 요구된다.

보안(Security)은 쿠버네티스 기반 프레임워크(Kubernetes-based Framework)를 통해 추론 서비스를 배포할 때 필수적인 고려사항이다. 인증(Authentication), 인가(Authorization), 암호화된 통신(Encrypted Communication), 네트워크 정책(Network Policy) 및 모델 산출물에 대한 통제된 접근(Controlled Access)은 서빙 아키텍처에 통합되어야 한다. 또한 조직은 민감한 정보(Sensitive Information)를 보호하고 공유 인프라(Shared Infrastructure) 전반에서 신뢰성 높은 서비스 운영(Reliable Service Operation)을 유지하기 위해 자원 격리(Resource Isolation)와 적절한 요청 검증 메커니즘(Request Validation Mechanism)을 구현해야 한다.

Seldon Core와 KServe는 모델 레지스트리(Model Registry), 실험 추적 플랫폼(Experiment Tracking Platform) 및 자동화된 기계학습 파이프라인(Automated Machine Learning Pipeline)과 통합될 수 있다. 학습 워크플로(Training Workflow)를 통해 생성된 검증된 모델 산출물(Validated Model Artifacts)은 통제된 배포 절차(Controlled Deployment Procedure)를 통해 서빙 인프라로 전달될 수 있다. 지속적 통합 및 지속적 전달(Continuous Integration and Continuous Delivery, CI/CD) 메커니즘은 모델 릴리스(Model Release) 전반의 추적성(Traceability)을 유지하면서 구성 업데이트(Configuration Update), 배포 검증(Deployment Validation) 및 롤백 절차(Rollback Procedure)를 자동화할 수 있다.

궁극적으로 Seldon Core와 KServe는 확장 가능한 쿠버네티스 네이티브 모델 서빙(Scalable Kubernetes-native Model Serving)을 위한 상호 보완적인 접근 방식을 제공한다. Seldon Core는 유연한 추론 아키텍처(Flexible Inference Architecture)와 복잡한 서빙 워크플로(Complex Serving Workflow)를 강조하는 반면, KServe는 표준화된 추론 서비스(Standardized Inference Service)와 재사용 가능한 서빙 런타임(Reusable Serving Runtime)을 강조한다. 적절한 프레임워크를 선택하기 위해서는 모델 복잡성(Model Complexity), 인프라 요구사항(Infrastructure Requirements), 운영 전문성(Operational Expertise), 확장성 목표(Scalability Objectives) 및 기존 MLOps 시스템과의 통합을 고려해야 한다.

## 07.07 Feature Store Tools [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

특징 저장소(Feature Store)는 기계학습 특징(Machine Learning Feature)을 학습 및 프로덕션 추론 환경(Production Inference Environment) 전반에서 구성하고, 저장하며, 검색하고, 배포하도록 설계된 특화된 데이터 관리 시스템(Data Management System)이다. 기계학습 운영(Machine Learning Operations, MLOps)에서 특징 저장소 도구(Feature Store Tools)는 모델 수명주기(Model Lifecycle) 전반에 걸쳐 특징 정의(Feature Definition), 변환 로직(Transformation Logic), 과거 특징 값(Historical Feature Value) 및 실시간 특징 접근(Real-time Feature Access)을 관리하기 위한 일관된 인프라를 구축한다.

기존의 기계학습 워크플로(Machine Learning Workflow)는 개별 프로젝트마다 특징 공학(Feature Engineering)을 독립적으로 구현하는 경우가 많으며, 이로 인해 중복 연산(Duplicated Computation), 일관되지 않은 변환(Inconsistent Transformation) 및 제한적인 특징 재사용(Limited Feature Reuse)이 발생한다. 특징 저장소는 중앙집중형 특징 관리 메커니즘(Centralized Feature Management Mechanism)을 구축하여 이러한 문제를 해결한다. 엔지니어는 기존 특징을 검색하고, 표준화된 정의(Standardized Definition)를 유지하며, 검증된 특징 자원(Validated Feature Resources)을 여러 모델과 개발팀 간에 공유할 수 있다.

특징 저장소의 아키텍처(Architecture)는 일반적으로 오프라인 저장소(Offline Store), 온라인 저장소(Online Store), 특징 레지스트리(Feature Registry) 및 특징 검색 인터페이스(Feature Retrieval Interface)로 구성된다. 이러한 구성 요소는 대규모 과거 데이터 처리(Historical Data Processing)와 저지연 추론(Low-latency Inference)에 관련된 서로 다른 운영 요구사항(Operational Requirements)을 충족한다. 각 구성 요소의 조정된 동작(Coordinated Operation)은 대규모 특징 공학 파이프라인(Large-scale Feature Engineering Pipeline)과 특징 값에 대한 신뢰성 높은 접근이 필요한 프로덕션 기계학습 애플리케이션 간의 연결을 구축한다.

오프라인 저장소(Offline Store)는 모델 학습(Model Training), 평가(Evaluation) 및 분석 처리(Analytical Processing)에 필요한 과거 특징 값을 관리한다. 데이터 웨어하우스(Data Warehouse), 데이터 레이크(Data Lake) 및 분산 저장소 플랫폼(Distributed Storage Platform)은 일반적으로 이러한 기반 인프라를 제공한다. 엔지니어는 관측값(Observation), 특징 값(Feature Value) 및 해당 예측 대상(Prediction Target) 간의 시간적 관계(Temporal Relationship)를 유지하면서 대량의 과거 특징을 검색하고 학습 데이터셋(Training Dataset)을 구축할 수 있다.

온라인 저장소(Online Store)는 프로덕션 추론 과정에서 필요한 특징 값에 대한 저지연 접근(Low-latency Access)을 제공한다. 키-값 데이터베이스(Key-value Database)와 기타 고성능 저장소 시스템(High-performance Storage System)은 일반적으로 고객(Customer), 장치(Device), 제품(Product) 또는 로봇(Robot)과 같은 특정 엔터티(Entity)에 연결된 특징을 검색하는 데 사용된다. 온라인 특징 검색(Online Feature Retrieval)을 통해 추론 서비스(Inference Service)는 높은 비용이 요구되는 특징 연산 절차(Feature Computation Procedure)를 반복적으로 실행하지 않고도 관련 문맥 정보(Contextual Information)를 활용할 수 있다.

특징 레지스트리(Feature Registry)는 사용 가능한 특징, 엔터티 식별자(Entity Identifier), 데이터 소스(Data Source), 스키마(Schema), 변환 정의(Transformation Definition) 및 소유권 정보(Ownership Information)를 설명하는 메타데이터(Metadata)를 관리한다. 중앙집중형 메타데이터 관리(Centralized Metadata Management)를 통해 엔지니어는 재사용 가능한 특징을 검색하고 해당 특징의 의도된 의미 체계(Semantics)를 이해할 수 있다. 버전 관리(Version Control)와 문서화 메커니즘(Documentation Mechanism)은 상호 연결된 기계학습 애플리케이션 간의 불일치를 감소시키면서 특징 정의에 대한 통제된 변경(Controlled Change)을 지원한다.

시점 정확성(Point-in-time Correctness)은 과거 학습 데이터셋(Historical Training Dataset)을 구축할 때 요구되는 기본적인 조건이다. 특징 검색 과정에서는 각 관측값이 해당 예측 시점(Prediction Time)에 실제로 사용 가능했을 특징 값과만 연결되도록 보장해야 한다. 시점 기반 조인(Point-in-time Join)은 미래 정보(Future Information)를 포함함으로써 발생하는 데이터 누출(Data Leakage)을 방지하는 데 기여하며, 이를 통해 모델 평가의 타당성(Validity)과 추정된 프로덕션 성능(Estimated Production Performance)의 신뢰성(Reliability)을 향상시킨다.

특징 구체화(Feature Materialization)는 계산된 특징 값을 후속 검색에 적합한 저장소 시스템으로 전송하는 프로세스를 의미한다. 배치 구체화(Batch Materialization)는 예약된 데이터 처리 워크플로(Scheduled Data Processing Workflow)를 사용하여 특징 값을 주기적으로 업데이트하며, 스트리밍 메커니즘(Streaming Mechanism)은 더욱 빈번한 업데이트를 지원할 수 있다. 구체화 전략(Materialization Strategy)은 특징 최신성(Feature Freshness), 연산 비용(Computational Cost), 저장소 요구사항(Storage Requirements) 및 프로덕션 추론 서비스의 지연시간 제약조건(Latency Constraints) 간의 균형을 유지해야 한다.

Feast는 기계학습 특징을 정의하고, 등록하며, 검색하기 위한 표준화된 메커니즘(Standardized Mechanism)을 제공하는 오픈소스 특징 저장소 프레임워크(Open-source Feature Store Framework)이다. 중앙집중형 특징 메타데이터(Centralized Feature Metadata)를 유지하면서 호환 가능한 오프라인 및 온라인 저장소 기술(Offline and Online Storage Technology)과 통합된다. Feast는 주로 특징 관리(Feature Management)와 검색(Retrieval)에 중점을 두며, 많은 특징 연산(Feature Computation)과 변환 작업(Transformation Operation)을 외부 데이터 처리 인프라(External Data Processing Infrastructure)에 의존한다.

Hopsworks는 특징 공학(Feature Engineering), 저장소(Storage), 메타데이터 관리(Metadata Management) 및 특징 서빙(Feature Serving) 기능을 통합하는 특징 저장소 플랫폼(Feature Store Platform)을 제공한다. 해당 아키텍처는 과거 특징 검색(Historical Feature Retrieval), 온라인 접근(Online Access), 특징 버전 관리(Feature Versioning) 및 기계학습 워크플로와의 통합을 지원한다. 이러한 기능을 통해 조직은 특징 정의, 학습 데이터셋 및 프로덕션 애플리케이션 간의 추적 가능한 관계(Traceable Relationship)를 구축하면서 재사용 가능한 특징 자원(Reusable Feature Resources)을 관리할 수 있다.

Amazon SageMaker Feature Store, Vertex AI Feature Store 및 Databricks의 특징 공학 기능을 포함하는 관리형 특징 저장소 기술(Managed Feature Store Technology)은 독립적으로 운영되는 인프라(Independently Operated Infrastructure)에 대한 대안을 제공한다. 이러한 플랫폼은 특징 관리 기능을 각각의 클라우드 또는 데이터 생태계(Cloud or Data Ecosystem)와 통합한다. 조직은 기존 인프라(Existing Infrastructure), 운영 전문성(Operational Expertise), 확장성 요구사항(Scalability Requirements) 및 데이터 거버넌스 정책(Data Governance Policy)에 따라 관리형 솔루션(Managed Solution)을 선택할 수 있다.

학습-서빙 일관성(Training-Serving Consistency)은 특징 저장소 도입을 통해 얻을 수 있는 가장 중요한 이점 중 하나이다. 공유된 특징 정의(Shared Feature Definition)와 조정된 검색 메커니즘(Coordinated Retrieval Mechanism)은 모델 학습과 프로덕션 추론에서 사용되는 특징 간의 불일치(Discrepancy)를 감소시킨다. 그러나 이러한 일관성을 유지하기 위해서는 변환 로직(Transformation Logic), 특징 최신성(Feature Freshness), 스키마 호환성(Schema Compatibility) 및 과거 데이터 처리 환경과 실시간 데이터 처리 환경(Real-time Data Processing Environment) 간의 차이를 신중하게 관리해야 한다.

특징 품질 모니터링(Feature Quality Monitoring)과 거버넌스(Governance)는 신뢰성 높은 프로덕션 기계학습 시스템(Production Machine Learning System)을 유지하기 위한 필수 요소이다. 엔지니어는 결측값(Missing Value), 통계적 분포(Statistical Distribution), 업데이트 빈도(Update Frequency), 검색 지연시간(Retrieval Latency) 및 예상하지 못한 스키마 변경(Unexpected Schema Change)을 모니터링해야 한다. 접근 제어(Access Control), 특징 소유권(Feature Ownership), 계보 추적(Lineage Tracking) 및 데이터 보존 정책(Retention Policy)은 조직이 민감한 정보(Sensitive Information)를 보호하고 특징 관리 수명주기(Feature Management Lifecycle) 전반에 걸쳐 책임성(Accountability)을 확립하는 데 기여한다.

특징 저장소는 워크플로 오케스트레이션 프레임워크(Workflow Orchestration Framework), 실험 추적 플랫폼(Experiment Tracking Platform), 모델 레지스트리(Model Registry) 및 추론 서비스(Inference Service)와 통합될 수 있다. 자동화된 파이프라인(Automated Pipeline)은 특징을 계산하고 구체화하며, 학습 워크플로(Training Workflow)는 과거 데이터셋을 검색하고, 프로덕션 서비스(Production Service)는 온라인 특징 값에 접근한다. 이러한 책임 분리(Separation of Responsibilities)는 특징 관리가 개별 모델 구현(Model Implementation)과 독립적으로 발전할 수 있는 모듈형 아키텍처(Modular Architecture)를 구축한다.

궁극적으로 특징 저장소 도구는 프로덕션 MLOps 아키텍처(Production MLOps Architecture) 내부에서 재사용 가능하고, 일관되며, 확장 가능한 특징 관리(Scalable Feature Management)를 위한 체계적인 기반을 제공한다. 여러 모델이 공통 특징(Common Feature)을 공유하거나 빈번하게 업데이트되는 정보에 대한 저지연 접근이 필요한 경우 특징 저장소의 도입은 특히 높은 가치를 제공한다. 적절한 특징 저장소를 선택하기 위해서는 데이터 규모(Data Volume), 최신성 요구사항(Freshness Requirements), 인프라 호환성(Infrastructure Compatibility), 거버넌스(Governance) 및 운영 복잡성(Operational Complexity)을 고려해야 한다.
