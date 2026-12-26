**Volume 14. MLOps and Deployment**

# 06. MLOps Infrastructure

## 06.00 Infrastructure Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

MLOps 인프라(MLOps Infrastructure)는 기계학습(Machine Learning) 시스템의 전체 운영 수명주기(Operational Lifecycle)에 걸쳐 개발, 학습, 배포, 모니터링 및 유지관리를 수행하는 데 필요한 기술적 기반을 의미한다. 이는 컴퓨팅 자원(Computing Resources), 저장 시스템(Storage Systems), 네트워킹 구성요소(Networking Components), 보안 메커니즘(Security Mechanisms), 자동화 플랫폼(Automation Platforms)을 포괄한다. 체계적으로 설계된 인프라는 다양한 개발 및 운영 환경에서 기계학습 워크로드(Workload)가 안정적이고 효율적이며 일관되게 실행될 수 있도록 지원한다.

기존 소프트웨어 인프라(Conventional Software Infrastructure)와 달리 MLOps 인프라는 높은 연산량을 요구하는 학습 워크로드(Training Workload)와 지속적인 가용성이 요구되는 추론 서비스(Inference Service)를 모두 수용해야 한다. 학습 환경에서는 상당한 연산 능력, 메모리 용량 및 고처리량 데이터 접근(High-throughput Data Access)이 요구되는 반면, 추론 환경에서는 응답 지연시간(Response Latency), 가용성(Availability), 운영 안정성(Operational Stability)이 중요하다. 이러한 서로 다른 요구사항은 인프라 아키텍처(Infrastructure Architecture), 자원 할당(Resource Allocation), 배포 전략(Deployment Strategy)에 영향을 미친다.

클라우드 컴퓨팅 플랫폼(Cloud Computing Platform)은 기계학습 개발 및 운영 환경을 위한 유연한 인프라를 제공한다. Amazon Web Services(AWS), Google Cloud Platform(GCP), Microsoft Azure는 컴퓨팅 인스턴스(Computing Instance), 관리형 저장소(Managed Storage), 기계학습 서비스(Machine Learning Service), 오케스트레이션(Orchestration) 기능을 제공한다. 조직은 워크로드 요구사항에 따라 자원을 동적으로 프로비저닝(Provisioning)함으로써 초기 인프라 투자 비용을 절감하면서 확장 가능한 실험 및 배포 환경을 구축할 수 있다.

온프레미스 인프라(On-premise Infrastructure)는 조직이 자체 시설 내에서 컴퓨팅 자원을 운영하는 대안적 접근 방식이다. 이러한 아키텍처는 하드웨어 구성(Hardware Configuration), 민감 정보(Sensitive Information), 네트워크 환경(Network Environment), 운영 정책(Operational Policy)에 대한 높은 수준의 제어권을 제공한다. 온프레미스 배포는 특히 산업 환경, 규제 대상 산업, 예측 가능한 지연시간(Predictable Latency), 제한된 연결성(Restricted Connectivity), 엄격한 데이터 주권(Data Sovereignty)이 요구되는 응용 분야에서 중요하다.

하이브리드 인프라(Hybrid Infrastructure)는 클라우드 기반 서비스(Cloud-based Service)와 로컬에서 관리되는 컴퓨팅 환경을 결합한다. 기계학습 모델은 확장 가능한 클라우드 자원을 활용하여 학습하고, 추론 서비스는 산업 시설이나 엣지 디바이스(Edge Device)에서 운영할 수 있다. 이러한 아키텍처는 연산 유연성(Computational Flexibility)과 운영 독립성(Operational Independence) 사이의 균형을 제공하며, 조직이 보안 요구사항, 통신 제약조건(Communication Constraints), 응용 분야별 성능 목표에 따라 인프라를 최적화할 수 있도록 지원한다.

컴퓨팅 자원 관리(Computing Resource Management)는 MLOps 인프라의 핵심 구성요소이다. 중앙처리장치(Central Processing Unit, CPU), 그래픽처리장치(Graphics Processing Unit, GPU), 특수 AI 가속기(AI Accelerator)는 기계학습 워크플로(Workflow)의 다양한 단계를 지원한다. 효율적인 자원 스케줄링(Resource Scheduling), 워크로드 격리(Workload Isolation), 가속기 할당(Accelerator Allocation), 자원 활용률 모니터링(Utilization Monitoring)은 자원 경합(Resource Contention)과 불필요한 인프라 지출을 방지하면서 연산 효율성을 극대화하는 데 기여한다.

저장 인프라(Storage Infrastructure)는 원시 데이터셋(Raw Dataset), 전처리된 특징(Processed Features), 모델 매개변수(Model Parameters), 학습 체크포인트(Training Checkpoint), 실험 결과(Experimental Results), 운영 로그(Operational Logs)의 관리를 지원한다. 객체 저장소(Object Storage), 블록 저장소(Block Storage), 파일 시스템(File System), 데이터베이스(Database) 등 다양한 저장 기술은 서로 다른 접근성 및 성능 요구사항을 충족한다. 효과적인 저장 아키텍처는 데이터 내구성(Data Durability), 검색 속도(Retrieval Speed), 확장성(Scalability), 버전 관리(Versioning) 기능, 운영 비용 사이의 균형을 확보해야 한다.

네트워킹 인프라(Networking Infrastructure)는 데이터 소스(Data Source), 학습 환경(Training Environment), 모델 저장소(Model Repository), 추론 서비스(Inference Service), 모니터링 플랫폼(Monitoring Platform) 사이의 통신을 구축한다. 고대역폭(High Bandwidth) 및 저지연(Low Latency) 통신은 분산 학습(Distributed Training)과 실시간 추론(Real-time Inference) 시스템에서 특히 중요하다. 네트워크 분할(Network Segmentation), 부하 분산(Load Balancing), 트래픽 관리(Traffic Management), 보안 통신 프로토콜(Secure Communication Protocol)은 안정적인 연결성을 확보하면서 운영 및 보안 위험을 감소시킨다.

보안 메커니즘(Security Mechanism)은 배포 이후에만 도입하는 것이 아니라 MLOps 인프라 전반에 통합되어야 한다. 신원 및 접근 관리(Identity and Access Management, IAM), 역할 기반 접근 제어(Role-Based Access Control, RBAC), 암호화(Encryption), 네트워크 격리(Network Isolation), 보안 감사(Security Auditing)는 민감한 데이터셋, 독점 모델(Proprietary Model), 컴퓨팅 자원을 보호한다. 인프라 보안에는 취약점 관리(Vulnerability Management), 의존성 검증(Dependency Verification), 비인가 활동(Unauthorized Activity)에 대한 지속적인 모니터링도 요구된다.

지속적 통합(Continuous Integration)과 지속적 전달 또는 배포(Continuous Delivery or Deployment, CI/CD)는 기계학습 인프라 및 관련 소프트웨어 구성요소를 유지관리하기 위한 자동화 메커니즘을 제공한다. 자동화 파이프라인(Automated Pipeline)은 코드 검증(Code Validation), 의존성 테스트(Dependency Testing), 컨테이너 이미지 구축(Container Image Construction), 모델 평가(Model Evaluation), 통제된 배포(Controlled Deployment)를 수행할 수 있다. 기존 소프트웨어 파이프라인과 달리 기계학습 파이프라인은 데이터셋 의존성(Dataset Dependency), 모델 산출물(Model Artifact), 통계적 성능 요구사항(Statistical Performance Requirements)을 추가적으로 고려해야 한다.

비밀정보 및 구성 관리(Secrets and Configuration Management)는 인증 자격증명(Authentication Credentials), API 키(API Key), 데이터베이스 비밀번호(Database Password), 환경별 매개변수(Environment-specific Parameters)가 안전하고 일관되게 관리되도록 보장한다. 민감 정보는 소스 코드(Source Code), 컨테이너 이미지(Container Image), 공개 저장소(Public Repository)와 분리되어야 한다. 중앙집중형 비밀정보 관리(Centralized Secret Management), 자격증명 순환 갱신(Credential Rotation), 구성 버전 관리(Configuration Versioning), 통제된 접근 정책(Controlled Access Policy)은 보안 노출 위험을 감소시키면서 운영 재현성(Operational Reproducibility)을 향상시킨다.

인프라 자동화(Infrastructure Automation)는 코드형 인프라(Infrastructure as Code, IaC), 컨테이너화(Containerization), 오케스트레이션(Orchestration) 기술을 통해 일관성을 더욱 향상시킨다. 선언적 인프라 정의(Declarative Infrastructure Definition)는 컴퓨팅, 저장 및 네트워킹 환경을 체계적으로 프로비저닝하고 재구축할 수 있도록 지원한다. 이러한 메커니즘은 모니터링(Monitoring), 자동 복구(Automated Recovery), 자원 확장(Resource Scaling)과 결합하여 구성 오류(Configuration Error)와 수동 관리 작업을 감소시키면서 복원력 있는 운영(Resilient Operations)을 지원한다.

MLOps 인프라의 궁극적인 목표는 기계학습 시스템을 위한 확장 가능하고 안전하며 재현 가능하고 경제적으로 지속 가능한 운영 기반(Operational Foundation)을 구축하는 것이다. 인프라 관련 의사결정(Infrastructure Decision)은 응용 분야의 요구사항, 조직의 역량(Organizational Capabilities), 규제 제약조건(Regulatory Constraints), 장기적인 유지관리 목표(Long-term Maintenance Objectives)를 반영해야 한다. 클라우드 플랫폼, 컴퓨팅 자원, 저장소, 네트워킹, 보안 및 자동화 기술을 통합함으로써 전체 기계학습 수명주기(Machine Learning Lifecycle)를 안정적으로 관리할 수 있다.

## 06.01 Cloud Platforms AWS GCP Azure

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

클라우드 컴퓨팅 플랫폼(Cloud Computing Platform)은 확장 가능한 기계학습(Machine Learning) 시스템을 위한 연산 및 운영 기반을 제공한다. Amazon Web Services(AWS), Google Cloud Platform(GCP), Microsoft Azure는 전체 기계학습 수명주기(Machine Learning Lifecycle)를 지원하는 대표적인 세 가지 클라우드 생태계(Cloud Ecosystem)이다. 이러한 플랫폼은 컴퓨팅 자원(Computing Resources), 데이터 저장소(Data Storage), 모델 개발 환경(Model Development Environment), 배포 서비스(Deployment Service), 모니터링 기능(Monitoring Capability)을 통합된 인프라 환경 내에서 제공한다.

클라우드 플랫폼의 근본적인 장점은 워크로드 요구사항(Workload Requirements)에 따라 인프라를 동적으로 프로비저닝(Provisioning)할 수 있다는 것이다. 조직은 전용 물리적 하드웨어(Physical Hardware)를 구매하지 않고도 가상 머신(Virtual Machine), GPU 가속기(GPU Accelerator), 저장 용량(Storage Capacity), 네트워킹 자원(Networking Resources)을 할당할 수 있다. 탄력적 자원 할당(Elastic Resource Allocation)은 불필요한 인프라 자원 사용을 줄이면서 높은 연산량을 요구하는 학습 실험과 운영 추론 서비스(Production Inference Service)를 모두 지원한다.

Amazon Web Services(AWS)는 기계학습 인프라를 구현하기 위한 포괄적인 생태계를 제공한다. Amazon Elastic Compute Cloud(EC2)는 심층학습 워크로드(Deep Learning Workload)를 위한 GPU 가속 환경(GPU-accelerated Environment)을 포함하여 구성이 가능한 컴퓨팅 인스턴스(Computing Instance)를 제공한다. Amazon Simple Storage Service(S3)는 데이터셋(Dataset), 모델 산출물(Model Artifact), 학습 체크포인트(Training Checkpoint), 실험 결과(Experimental Results)를 위한 확장 가능한 객체 저장소(Object Storage)를 제공하며, 기계학습 파이프라인 전반의 통합을 지원한다.

Amazon SageMaker AI는 기계학습 개발, 학습, 평가 및 배포를 위한 관리형 기능(Managed Capability)을 제공한다. 이는 노트북 환경(Notebook Environment), 분산 학습(Distributed Training), 하이퍼파라미터 최적화(Hyperparameter Optimization), 모델 등록(Model Registration), 추론 엔드포인트(Inference Endpoint)를 지원한다. 다른 AWS 서비스와의 통합을 통해 조직은 기반 인프라 관리에 수반되는 관리 복잡성(Administrative Complexity)을 감소시키면서 자동화된 MLOps 워크플로(Automated MLOps Workflow)를 구축할 수 있다.

Google Cloud Platform(GCP)은 컴퓨팅, 저장소, 데이터 분석(Data Analytics), 인공지능(Artificial Intelligence) 서비스를 통해 기계학습 인프라를 제공한다. Compute Engine은 구성이 가능한 가상 머신(Virtual Machine)을 제공하며, Google Kubernetes Engine(GKE)은 컨테이너 오케스트레이션(Container Orchestration)을 지원한다. Google Cloud Storage는 확장 가능한 객체 저장소(Object Storage)를 제공하고, BigQuery는 대규모 분석 처리(Large-scale Analytical Processing) 및 데이터 엔지니어링 워크플로(Data Engineering Workflow)와의 통합을 지원한다.

Vertex AI는 Google Cloud 생태계 내에서 핵심적인 기계학습 플랫폼(Machine Learning Platform)으로 기능한다. 이는 모델 개발(Model Development), 관리형 학습(Managed Training), 실험 추적(Experiment Tracking), 파이프라인 오케스트레이션(Pipeline Orchestration), 모델 등록(Model Registration), 배포 및 모니터링을 통합한다. Google Cloud는 또한 호환되는 기계학습 워크로드, 특히 대규모 텐서 연산(Large-scale Tensor Computation)을 지원하도록 설계된 특수 가속기인 텐서처리장치(Tensor Processing Unit, TPU)에 대한 접근을 제공한다.

Microsoft Azure는 기업용 기계학습 개발 및 운영 환경을 지원하는 클라우드 인프라(Cloud Infrastructure)를 제공한다. Azure Virtual Machines는 유연한 컴퓨팅 환경(Computing Environment)을 제공하며, Azure Blob Storage는 대규모 데이터 및 모델 산출물 관리(Model Artifact Management)를 지원한다. Azure Kubernetes Service(AKS)는 컨테이너화된 애플리케이션 배포(Containerized Application Deployment)와 오케스트레이션을 지원하여 확장 가능한 추론 서비스 및 분산 운영 환경(Distributed Operational Environment)을 구축할 수 있도록 한다.

Azure Machine Learning은 기계학습 모델의 개발, 학습, 등록, 배포 및 모니터링을 위한 관리형 서비스(Managed Service)를 제공한다. 이는 자동화된 기계학습(Automated Machine Learning), 실험 추적(Experiment Tracking), 분산 컴퓨팅(Distributed Computing), 파이프라인 실행(Pipeline Execution), 관리형 추론 엔드포인트(Managed Inference Endpoint)를 지원한다. Microsoft Entra ID, Azure DevOps 및 기업 정보 시스템(Enterprise Information System)과의 통합은 중앙집중형 접근 관리(Centralized Access Management)와 조직의 워크플로 자동화(Workflow Automation)를 촉진한다.

AWS, GCP, Azure는 유사한 인프라 기능을 제공하지만, 각 생태계는 서비스 아키텍처(Service Architecture), 통합 메커니즘(Integration Mechanism), 가속기 가용성(Accelerator Availability), 가격 구조(Pricing Structure), 운영 인터페이스(Operational Interface)에서 차이를 보인다. 플랫폼 선택(Platform Selection)은 개별 서비스의 기능에만 의존하기보다 기존 조직 인프라(Organizational Infrastructure), 기술 전문성(Technical Expertise), 응용 분야의 요구사항, 지역별 가용성(Regional Availability), 규제 준수 의무(Regulatory Obligations)를 종합적으로 고려해야 한다.

컨테이너화(Containerization) 및 오케스트레이션(Orchestration) 기술은 다양한 클라우드 플랫폼에 걸쳐 중요한 추상화 계층(Abstraction Layer)을 제공한다. Docker 컨테이너는 기계학습 애플리케이션과 소프트웨어 의존성(Software Dependencies)을 함께 패키징하며, Kubernetes는 워크로드 스케줄링(Workload Scheduling), 자원 할당(Resource Allocation), 서비스 가용성(Service Availability), 확장(Scaling)을 관리한다. Amazon Elastic Kubernetes Service(EKS), Google Kubernetes Engine(GKE), Azure Kubernetes Service(AKS)는 워크로드 이식성(Workload Portability)을 향상시킬 수 있는 관리형 Kubernetes 환경을 제공한다.

클라우드 기반 MLOps 인프라는 포괄적인 보안 및 거버넌스 메커니즘(Security and Governance Mechanism)을 통합해야 한다. 신원 및 접근 관리(Identity and Access Management), 암호화(Encryption), 사설 네트워킹(Private Networking), 비밀정보 관리(Secrets Management), 감사 로깅(Audit Logging)은 민감한 데이터셋과 독점 모델 산출물(Proprietary Model Artifact)을 보호한다. 조직은 최소 권한 접근 정책(Least-privilege Access Policy)을 적용하고 개발, 테스트 및 운영 환경 사이에 명확한 경계를 설정하여 비인가 접근(Unauthorized Access)과 운영 위험(Operational Risk)을 감소시켜야 한다.

비용 관리(Cost Management)는 클라우드 환경에서 기계학습 워크로드를 운영할 때 고려해야 하는 또 다른 핵심 요소이다. GPU 인스턴스(GPU Instance), 영구 저장소(Persistent Storage), 관리형 추론 엔드포인트(Managed Inference Endpoint), 네트워크 데이터 전송(Network Data Transfer)은 상당한 운영 비용(Operational Expenses)을 발생시킬 수 있다. 자원 활용률 모니터링(Resource Utilization Monitoring), 자동 확장(Automatic Scaling), 워크로드 스케줄링, 적절한 인스턴스 선택(Instance Selection)은 비용 지출을 통제하는 데 기여한다. 비용 최적화(Cost Optimization)는 재무적 효율성과 성능 및 서비스 신뢰성 사이의 균형을 확보해야 한다.

클라우드 플랫폼은 코드형 인프라(Infrastructure as Code, IaC), 지속적 통합(Continuous Integration)과 지속적 전달 또는 배포(Continuous Delivery or Deployment, CI/CD), 관리형 워크플로 오케스트레이션(Managed Workflow Orchestration)을 통해 인프라 자동화(Infrastructure Automation)도 지원한다. 자동화된 인프라 프로비저닝(Automated Infrastructure Provisioning)과 표준화된 배포 파이프라인(Standardized Deployment Pipeline)은 구성 오류(Configuration Error)를 감소시키면서 재현성(Reproducibility)을 향상시킨다. 모니터링 서비스는 자원 소비량(Resource Consumption), 시스템 가용성(System Availability), 애플리케이션 지연시간(Application Latency), 운영 장애(Operational Failure)에 대한 가시성(Visibility)을 제공한다.

멀티클라우드(Multi-cloud) 및 하이브리드 클라우드(Hybrid-cloud) 아키텍처는 서로 다른 클라우드 공급자(Cloud Provider)에 워크로드를 분산하거나 클라우드 서비스와 온프레미스 컴퓨팅 환경(On-premise Computing Environment)을 결합함으로써 인프라 유연성(Infrastructure Flexibility)을 확장한다. 이러한 아키텍처는 특정 공급자에 대한 의존성을 감소시키고 데이터 주권(Data Sovereignty) 요구사항을 충족할 수 있다. 그러나 네트워킹, 신원 관리(Identity Management), 데이터 동기화(Data Synchronization), 관측 가능성(Observability), 운영 유지관리(Operational Maintenance) 측면에서 추가적인 복잡성을 발생시킨다.

궁극적으로 AWS, GCP, Azure는 확장 가능하고 안전하며 자동화된 MLOps 환경을 구축하기 위한 광범위한 기능을 제공한다. 성공적인 구현은 단순히 클라우드 공급자를 선택하는 것이 아니라 기계학습 수명주기 요구사항(Machine Learning Lifecycle Requirements)에 부합하는 통합 아키텍처(Integrated Architecture)를 설계하는 데 달려 있다. 효과적인 클라우드 인프라는 연산 효율성(Computational Efficiency), 데이터 접근성(Data Accessibility), 배포 신뢰성(Deployment Reliability), 보안 거버넌스(Security Governance), 지속 가능한 운영 비용(Sustainable Operational Costs)을 종합적으로 결합한다.

## 06.02 On Premise vs Cloud

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

온프레미스 인프라(On-premise Infrastructure)와 클라우드 인프라(Cloud Infrastructure)는 기계학습 운영(Machine Learning Operations)을 구현하기 위한 두 가지 근본적인 접근 방식이다. 온프레미스 인프라는 조직의 자체 시설 내에서 컴퓨팅 자원(Computing Resources)을 배포하고 관리하는 방식인 반면, 클라우드 인프라는 외부 서비스 공급자(External Service Provider)가 원격으로 제공하는 자원을 활용하는 방식이다. 두 접근 방식 모두 기계학습 수명주기(Machine Learning Lifecycle)를 지원하지만, 자원 소유권(Resource Ownership), 운영 책임(Operational Responsibility), 확장성(Scalability), 비용 구조(Cost Structure)에서 상당한 차이를 보인다.

온프레미스 인프라는 조직에 물리적 서버(Physical Server), 저장 장치(Storage Device), 네트워킹 장비(Networking Equipment), 연산 가속기(Computing Accelerator)에 대한 직접적인 제어권을 제공한다. 하드웨어 구성(Hardware Configuration)은 GPU 용량(GPU Capacity), 메모리 대역폭(Memory Bandwidth), 저장 성능(Storage Performance)을 포함한 특정 기계학습 요구사항에 따라 맞춤화할 수 있다. 이러한 접근 방식은 특수 하드웨어 통합(Specialized Hardware Integration), 예측 가능한 성능(Predictable Performance), 독립적인 운영 환경(Independent Operational Environment)이 요구되는 응용 분야에서 특히 유용하다.

클라우드 인프라는 서비스 기반 제공 모델(Service-based Delivery Model)을 통해 컴퓨팅 자원을 제공하며, 조직이 필요에 따라 가상 머신(Virtual Machine), 관리형 데이터베이스(Managed Database), 저장 시스템(Storage System), AI 가속기(AI Accelerator)에 접근할 수 있도록 한다. AWS, GCP, Microsoft Azure와 같은 플랫폼은 모델 개발(Model Development), 학습(Training), 배포(Deployment), 모니터링(Monitoring)을 지원하는 광범위한 서비스를 제공한다. 조직은 기반 물리적 인프라(Physical Infrastructure)를 직접 관리하지 않고도 이러한 기능을 활용할 수 있다.

온프레미스 인프라와 클라우드 인프라의 재무 구조(Financial Structure)는 상당한 차이를 보인다. 온프레미스 환경은 일반적으로 하드웨어 구매(Hardware Acquisition), 시설 구축(Facility Construction), 네트워킹 장비(Networking Equipment), 초기 시스템 구성(Initial System Configuration)을 위한 상당한 자본적 지출(Capital Expenditure, CAPEX)을 요구한다. 클라우드 환경은 주로 운영비용(Operational Expenditure, OPEX) 모델을 따르며, 조직은 자원 사용량(Resource Consumption), 서비스 구독(Service Subscription), 저장 용량(Storage Capacity), 네트워크 사용량(Network Usage)에 따라 비용을 지불한다.

확장성(Scalability)은 두 인프라 모델을 구분하는 주요 요소이다. 클라우드 플랫폼은 동적 자원 프로비저닝(Dynamic Resource Provisioning)을 지원하여 학습 워크로드(Training Workload)와 추론 수요(Inference Demand)에 따라 컴퓨팅 용량을 증가시키거나 감소시킬 수 있다. 온프레미스 인프라는 설치된 하드웨어 용량에 의해 제한되므로 수요가 가용 자원을 초과하면 추가적인 구매 및 설치가 필요하다. 그러나 전용 인프라(Dedicated Infrastructure)는 안정적이고 예측 가능한 워크로드를 효율적으로 지원할 수 있다.

성능 요구사항(Performance Requirements) 역시 인프라 선택에 영향을 미친다. 온프레미스 환경은 예측 가능한 연산 성능(Computational Performance), 전용 네트워크 대역폭(Dedicated Network Bandwidth), 로컬로 연결된 시스템 사이의 감소된 통신 지연시간(Communication Latency)을 제공할 수 있다. 클라우드 플랫폼은 고급 연산 가속기(Advanced Computing Accelerator)와 분산 학습 환경(Distributed Training Environment)에 대한 접근을 제공하지만, 성능은 자원 구성(Resource Configuration), 네트워크 연결성(Network Connectivity), 통신 오버헤드(Communication Overhead)의 영향을 받을 수 있다.

데이터 보안(Data Security)과 개인정보 보호(Privacy)는 인프라 모델을 선택할 때 고려해야 하는 핵심 요소이다. 온프레미스 인프라는 조직이 민감한 데이터셋(Sensitive Dataset), 독점 모델 매개변수(Proprietary Model Parameters), 내부 통신 네트워크(Internal Communication Network)에 대한 직접적인 제어권을 유지할 수 있도록 한다. 클라우드 플랫폼은 암호화(Encryption), 신원 관리(Identity Management), 네트워크 격리(Network Isolation)를 포함한 정교한 보안 메커니즘을 제공하지만, 조직은 공동 보안 책임 모델(Shared Security Model)에 따른 자신의 책임을 이해하고 이행해야 한다.

규제 준수(Regulatory Compliance) 및 데이터 주권(Data Sovereignty) 요구사항은 민감 정보의 지리적 위치(Geographical Location), 접근성(Accessibility), 처리 방식(Processing Method)을 제한할 수 있다. 의료(Healthcare), 금융(Finance), 국방(Defense), 산업 제조(Industrial Manufacturing)와 같은 산업에서는 특정 워크로드에 대해 로컬에서 통제되는 환경을 요구할 수 있다. 클라우드 공급자는 지역별 인프라(Regional Infrastructure)와 규제 준수 지향 서비스(Compliance-oriented Service)를 제공하지만, 해당 구현이 적용 가능한 규제 의무(Regulatory Obligations)를 충족하도록 보장하는 책임은 여전히 조직에 있다.

운영 유지관리 책임(Operational Maintenance Responsibility)은 인프라 모델에 따라 상당한 차이를 보인다. 온프레미스 환경에서는 내부 운영팀이 하드웨어 유지관리(Hardware Maintenance), 운영체제 업데이트(Operating System Update), 네트워크 구성(Network Configuration), 보안 패치(Security Patch), 재해 복구 메커니즘(Disaster Recovery Mechanism)을 관리해야 한다. 클라우드 플랫폼은 일부 인프라 관리 책임을 서비스 공급자에게 이전함으로써 엔지니어링 팀(Engineering Team)이 기계학습 개발 및 운영 워크플로(Operational Workflow)에 더욱 집중할 수 있도록 지원한다.

가용성(Availability)과 재해 복구(Disaster Recovery)는 두 인프라 아키텍처 모두에 통합되어야 한다. 클라우드 플랫폼은 지리적으로 분산된 배포(Geographically Distributed Deployment), 자동화된 백업(Automated Backup), 자원 이중화(Resource Redundancy), 서비스 복구(Service Recovery) 기능을 제공한다. 온프레미스 환경에서는 조직이 이중화 서버(Redundant Server), 백업 저장소(Backup Storage), 대체 전원 공급장치(Alternative Power Supply), 복구 시설(Recovery Facility)을 통해 동등한 메커니즘을 구축해야 한다. 적절한 아키텍처 설계(Architectural Design)와 운영 절차(Operational Procedure) 없이는 어느 인프라 모델도 신뢰성을 보장할 수 없다.

하이브리드 인프라(Hybrid Infrastructure)는 다양한 기계학습 요구사항을 수용하기 위해 온프레미스 및 클라우드 컴퓨팅 환경을 결합한다. 조직은 높은 연산량을 요구하는 모델 학습에 클라우드 기반 GPU 클러스터(Cloud-based GPU Cluster)를 활용하면서 추론 서비스(Inference Service)는 로컬 시설 내에 배포할 수 있다. 이러한 접근 방식은 운영 연속성(Operational Continuity), 제한된 연결성(Restricted Connectivity), 저지연 의사결정(Low-latency Decision-making)이 중요한 산업 자동화(Industrial Automation), 로보틱스(Robotics), 엣지 AI(Edge AI) 응용 분야에서 특히 중요하다.

인프라 이식성(Infrastructure Portability)은 컨테이너화(Containerization), 표준화된 애플리케이션 인터페이스(Standardized Application Interface), 자동화된 배포 메커니즘(Automated Deployment Mechanism)을 통해 향상될 수 있다. Docker, Kubernetes, 코드형 인프라(Infrastructure as Code, IaC)는 기계학습 워크로드가 서로 다른 인프라 환경에서 구성 차이를 최소화하면서 운영될 수 있도록 지원한다. 그러나 독점 클라우드 서비스(Proprietary Cloud Service), 특수 하드웨어(Specialized Hardware), 플랫폼별 네트워크 구성(Platform-specific Networking Configuration)에 대한 의존성은 마이그레이션 복잡성(Migration Complexity)과 공급자 종속(Vendor Lock-in)을 초래할 수 있다.

인프라 선택에는 하드웨어 감가상각(Hardware Depreciation), 전력 소비(Electricity Consumption), 냉각 요구사항(Cooling Requirements), 유지관리 인력(Maintenance Personnel), 소프트웨어 라이선스(Software Licensing), 클라우드 서비스 요금(Cloud Service Charges), 데이터 전송 비용(Data Transfer Expenses)을 포괄하는 총소유비용(Total Cost of Ownership, TCO) 분석이 포함되어야 한다. 온프레미스 인프라는 지속적이고 자원 활용률이 높은 워크로드에서 경제적 이점을 제공할 수 있는 반면, 클라우드 인프라는 실험적이거나 일시적이며 변동성이 높은 워크로드에서 더 높은 재무적 유연성(Financial Flexibility)을 제공할 수 있다.

궁극적으로 온프레미스 인프라와 클라우드 인프라 사이의 선택은 응용 분야의 요구사항(Application Requirements), 조직 역량(Organizational Capabilities), 보안 정책(Security Policy), 연산 수요(Computational Demand), 장기적인 운영 목표(Long-term Operational Objectives)를 반영해야 한다. 어느 한 접근 방식도 모든 상황에서 우월하지 않으며, 하이브리드 아키텍처(Hybrid Architecture)는 유연성(Flexibility)과 제어권(Control) 사이에서 적절한 균형을 제공할 수 있다. 효과적인 MLOps 인프라 설계는 자원 할당(Resource Allocation), 운영 신뢰성(Operational Reliability), 확장성(Scalability), 거버넌스(Governance), 경제적 지속 가능성(Economic Sustainability)을 전체 기계학습 수명주기와 일치시키는 것이다.

## 06.03 GPU and Compute Management [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

GPU 및 컴퓨팅 관리(GPU and Compute Management)는 MLOps 인프라의 핵심 구성요소로서, 전체 기계학습 수명주기(Machine Learning Lifecycle)에 걸쳐 컴퓨팅 자원(Computational Resources)의 할당, 스케줄링, 모니터링 및 최적화를 담당한다. 효과적인 컴퓨팅 관리(Compute Management)는 운영 안정성(Operational Stability), 자원 효율성(Resource Efficiency), 지속 가능한 인프라 비용(Sustainable Infrastructure Costs)을 유지하면서 학습, 평가 및 추론 워크로드에 적절한 연산 용량(Processing Capacity)이 제공되도록 보장한다.

그래픽처리장치(Graphics Processing Unit, GPU)는 병렬 처리 아키텍처(Parallel Processing Architecture)를 통해 대규모 행렬 연산(Matrix Operations)과 텐서 연산(Tensor Computations)을 지원하므로 현대 기계학습에서 특히 중요하다. 범용 처리(General-purpose Processing)와 복잡한 순차 연산(Sequential Operations)에 최적화된 중앙처리장치(Central Processing Unit, CPU)와 달리, GPU는 심층학습 학습(Deep Learning Training), 배치 추론(Batch Inference), 기타 높은 수준의 병렬화가 가능한 워크로드(Parallelizable Workload)에 높은 연산 처리량(Computational Throughput)을 제공한다.

컴퓨팅 자원 요구사항(Computational Resource Requirements)은 기계학습 워크플로(Machine Learning Workflow)의 각 단계에 따라 상당한 차이를 보인다. 데이터 전처리(Data Preprocessing)는 주로 CPU 성능, 시스템 메모리(System Memory), 저장소 처리량(Storage Throughput)에 의존하는 반면, 심층 신경망 학습(Deep Neural Network Training)은 상당한 GPU 연산 용량과 가속기 메모리(Accelerator Memory)를 요구한다. 운영 추론 워크로드(Production Inference Workload)는 추가적으로 응답 지연시간(Response Latency), 처리량(Throughput), 가용성(Availability), 에너지 소비(Energy Consumption)에 대한 응용 분야별 요구사항을 충족해야 한다.

GPU 메모리 관리(GPU Memory Management)는 안정적이고 효율적인 기계학습 실행을 유지하는 데 필수적이다. 모델 매개변수(Model Parameters), 기울기(Gradients), 최적화기 상태(Optimizer States), 중간 활성화 값(Intermediate Activations), 입력 배치(Input Batches)는 학습 과정에서 가속기 메모리를 소비한다. 혼합 정밀도 학습(Mixed-precision Training), 기울기 누적(Gradient Accumulation), 활성화 체크포인팅(Activation Checkpointing), 메모리 효율적 모델 아키텍처(Memory-efficient Model Architecture)와 같은 기술은 메모리 요구량을 감소시키고 가용 하드웨어 제약조건 내에서 더 큰 모델을 실행할 수 있도록 지원한다.

자원 스케줄링(Resource Scheduling)은 컴퓨팅 워크로드를 가용 CPU, GPU 및 기타 가속기에 할당하는 방식을 결정한다. 스케줄링 메커니즘(Scheduling Mechanism)은 워크로드 우선순위(Workload Priority), 하드웨어 호환성(Hardware Compatibility), 메모리 요구사항(Memory Requirements), 실행 시간(Execution Duration), 자원 가용성(Resource Availability)을 고려해야 한다. Kubernetes 및 Slurm과 같은 플랫폼은 자동화된 워크로드 스케줄링(Automated Workload Scheduling)을 지원하여 여러 사용자와 애플리케이션이 컴퓨팅 인프라를 공유하면서 자원 경합(Resource Contention)을 감소시킬 수 있도록 한다.

GPU 가상화(GPU Virtualization) 및 분할 기술(Partitioning Technology)은 통제된 자원 할당 정책(Resource Allocation Policy)에 따라 물리적 가속기가 여러 워크로드를 지원할 수 있도록 한다. NVIDIA 다중 인스턴스 GPU(Multi-Instance GPU, MIG)와 같은 기술은 지원되는 GPU를 전용 연산 및 메모리 자원을 갖춘 격리된 하드웨어 인스턴스(Isolated Hardware Instance)로 분할한다. GPU 시분할(GPU Time-slicing)을 포함한 다른 공유 메커니즘(Sharing Mechanism)은 자원 활용률(Utilization)을 향상시키지만, 자원 격리(Resource Isolation) 및 성능 예측 가능성(Performance Predictability) 측면에서는 서로 다른 수준의 특성을 제공한다.

분산 컴퓨팅(Distributed Computing)은 기계학습 워크로드가 여러 GPU 또는 컴퓨팅 노드(Computing Node)에 걸쳐 실행될 수 있도록 한다. 데이터 병렬화(Data Parallelism)는 복제된 모델(Replicated Model) 사이에 학습 샘플(Training Sample)을 분산하는 반면, 모델 병렬화(Model Parallelism)는 모델 구성요소를 여러 가속기에 걸쳐 분할한다. 텐서 병렬화(Tensor Parallelism)와 파이프라인 병렬화(Pipeline Parallelism)는 대규모 모델을 실행하기 위한 추가적인 메커니즘을 제공하지만, 그 효과는 통신 대역폭(Communication Bandwidth), 동기화 오버헤드(Synchronization Overhead), 워크로드 특성(Workload Characteristics)에 따라 달라진다.

고성능 네트워킹(High-performance Networking)과 하드웨어 상호연결(Hardware Interconnect)은 분산 GPU 워크로드에서 매우 중요하다. NVLink, PCI Express(PCIe), InfiniBand와 같은 기술은 가속기, 호스트 프로세서(Host Processor), 컴퓨팅 노드 사이의 통신을 지원한다. 불충분한 통신 대역폭(Communication Bandwidth)이나 과도한 동기화 지연시간(Synchronization Latency)은 분산 학습 효율성(Distributed Training Efficiency)을 제한하여 GPU를 추가하더라도 연산 성능(Computational Performance)이 비례적으로 향상되지 못하게 할 수 있다.

컴퓨팅 모니터링(Compute Monitoring)은 GPU 활용률(GPU Utilization), 메모리 사용량(Memory Consumption), 연산 장치 온도(Processing Temperature), 전력 사용량(Power Usage), 워크로드 실행 상태(Workload Execution Status)에 대한 지속적인 가시성(Visibility)을 제공한다. NVIDIA 시스템 관리 인터페이스(NVIDIA System Management Interface, nvidia-smi), NVIDIA 데이터센터 GPU 관리자(NVIDIA Data Center GPU Manager, DCGM), Prometheus 기반 모니터링 시스템은 자원 관측(Resource Observation)을 지원한다. 이러한 측정값은 연산 병목현상(Computational Bottleneck), 하드웨어 장애(Hardware Failure), 유휴 자원(Idle Resources), 비효율적인 워크로드 구성을 식별하는 데 기여한다.

동적 자원 할당(Dynamic Resource Allocation)과 자동 확장(Automatic Scaling)은 컴퓨팅 인프라가 변화하는 워크로드 수요에 적응할 수 있도록 한다. 클라우드 플랫폼은 학습 요구량이 증가하거나 추론 트래픽(Inference Traffic)이 가용 용량을 초과할 때 추가적인 GPU 인스턴스(GPU Instance)를 프로비저닝할 수 있다. 온프레미스 환경은 기존 컴퓨팅 노드 사이에서 워크로드를 재분배할 수 있으며, 자원 할당량(Resource Quota)과 수용 제어 메커니즘(Admission Control Mechanism)은 과도한 자원 소비를 방지하고 운영 공정성(Operational Fairness)을 유지한다.

컴퓨팅 관리는 워크로드 신뢰성(Workload Reliability)과 장애 허용성(Fault Tolerance)도 고려해야 한다. 장시간 실행되는 학습 프로세스(Long-running Training Process)는 하드웨어 장애(Hardware Failure), 메모리 고갈(Memory Exhaustion), 네트워크 중단(Network Interruption), 예상하지 못한 실행 오류(Execution Error)를 경험할 수 있다. 주기적 체크포인팅(Periodic Checkpointing), 자동화된 작업 재시도(Automated Job Retry), 상태 모니터링(Health Monitoring), 복구 메커니즘(Recovery Mechanism)은 중단된 워크로드가 저장된 상태에서 다시 실행될 수 있도록 하여 연산 자원의 낭비를 감소시키고 대규모 기계학습 운영의 신뢰성을 향상시킨다.

재현 가능한 컴퓨팅 환경(Reproducible Computing Environment)은 일관된 하드웨어 구성(Hardware Configuration), 가속기 드라이버(Accelerator Driver), 런타임 라이브러리(Runtime Library), 기계학습 프레임워크 버전(Machine Learning Framework Version)을 요구한다. 컨테이너화 기술(Containerization Technology)은 애플리케이션이 소프트웨어 의존성(Software Dependencies)을 패키징할 수 있도록 하며, GPU 지원 컨테이너 런타임(GPU-enabled Container Runtime)은 가속기 자원에 대한 통제된 접근을 제공한다. 실험 결과와 함께 하드웨어 사양(Hardware Specifications) 및 소프트웨어 구성(Software Configuration)을 기록하는 것은 체계적인 디버깅(Debugging), 성능 비교(Performance Comparison), 재현성(Reproducibility)을 지원한다.

연산 비용 최적화(Computational Cost Optimization)는 자원 활용률(Resource Utilization), 하드웨어 적합성(Hardware Suitability), 실행 시간(Execution Time), 인프라 가격(Infrastructure Pricing)에 대한 지속적인 평가를 요구한다. 고성능 GPU는 학습 소요시간(Training Duration)을 단축할 수 있지만 시간당 운영 비용(Hourly Operating Cost)을 증가시킬 수 있으며, 소규모 가속기는 경량 추론 워크로드(Lightweight Inference Workload)에서 더 높은 비용 효율성(Cost Efficiency)을 제공할 수 있다. 적절한 배치 크기(Batch Size), 워크로드 통합(Workload Consolidation), 자원 스케줄링, 가속기 선택(Accelerator Selection)은 불필요한 연산 비용을 감소시키는 데 기여한다.

에너지 효율성(Energy Efficiency)과 열 관리(Thermal Management)는 GPU 집약적 인프라(GPU-intensive Infrastructure)에서 점점 더 중요한 고려사항이 되고 있다. 대규모 컴퓨팅 환경(Large-scale Computing Environment)은 상당한 전력을 소비하며, 적절한 냉각 시스템(Cooling System)을 통해 관리해야 하는 열을 발생시킨다. 전력 소비량(Power Consumption)을 모니터링하고, 안전한 작동 온도(Safe Operating Temperature)를 유지하며, 컴퓨팅 워크로드를 최적화하는 것은 하드웨어 신뢰성(Hardware Reliability)과 운영 연속성(Operational Continuity)을 보호하면서 인프라의 지속 가능성(Infrastructure Sustainability)을 향상시킬 수 있다.

궁극적으로 효과적인 GPU 및 컴퓨팅 관리는 하드웨어 선택(Hardware Selection), 자원 스케줄링(Resource Scheduling), 메모리 최적화(Memory Optimization), 분산 컴퓨팅(Distributed Computing), 모니터링(Monitoring), 장애 허용성(Fault Tolerance), 비용 통제(Cost Control)를 결합하는 통합적 접근 방식(Integrated Approach)을 요구한다. 컴퓨팅 인프라는 이론적 최대 연산 용량(Maximum Theoretical Processing Capacity)이 아니라 실제 기계학습 요구사항에 따라 설계되어야 한다. 이러한 접근 방식은 MLOps 환경을 위한 신뢰할 수 있고 확장 가능하며 경제적으로 지속 가능한 기반을 구축한다.

## 06.04 Storage and Data Management

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

저장소 및 데이터 관리(Storage and Data Management)는 MLOps 인프라의 필수 구성요소로서, 전체 기계학습 수명주기(Machine Learning Lifecycle)에 걸쳐 정보의 획득, 구성, 보존 및 접근성을 지원한다. 기계학습 시스템은 원시 데이터셋(Raw Dataset), 전처리된 특징(Processed Features), 모델 매개변수(Model Parameters), 학습 체크포인트(Training Checkpoint), 실험 결과(Experimental Results), 운영 로그(Operational Logs)를 포함한 다양한 데이터 자산(Data Assets)에 의존한다. 이러한 자산의 효과적인 관리는 신뢰할 수 있고 재현 가능한 운영(Reproducible Operations)을 보장한다.

저장소 요구사항(Storage Requirements)은 기계학습 워크플로(Machine Learning Workflow)의 다양한 단계에 따라 달라진다. 데이터 수집(Data Ingestion)은 지속적으로 축적되는 정보를 위한 확장 가능한 저장 용량(Scalable Capacity)을 요구하는 반면, 학습 워크로드(Training Workload)는 대규모 데이터셋에 대한 고처리량 접근(High-throughput Access)을 요구한다. 모델 배포(Model Deployment)는 검증된 모델 산출물(Validated Model Artifact)의 안정적인 검색을 요구하며, 모니터링 시스템은 성능 분석(Performance Analysis), 디버깅(Debugging), 감사(Auditing)를 위해 지속적으로 접근할 수 있어야 하는 운영 기록(Operational Records)을 생성한다.

객체 저장소(Object Storage)는 이미지, 비디오, 문서, 센서 기록(Sensor Recordings), 모델 산출물(Model Artifact)을 포함한 대량의 비정형 데이터(Unstructured Data)를 관리하기 위한 확장 가능한 아키텍처를 제공한다. Amazon S3, Google Cloud Storage, Azure Blob Storage와 같은 서비스는 정보를 식별자(Identifier) 및 메타데이터(Metadata)와 연결된 객체(Object)로 구성한다. 객체 저장소는 내구성(Durability)과 비용 효율성(Cost Efficiency)을 갖춘 데이터 보존(Data Preservation)이 요구되는 분산 기계학습 환경(Distributed Machine Learning Environment)에 특히 적합하다.

블록 저장소(Block Storage)는 운영체제(Operating System)가 블록 장치(Block Device)로 접근할 수 있는 저장 볼륨(Storage Volume)을 제공하며, 저지연 접근(Low-latency Access)과 예측 가능한 입출력 성능(Input/Output Performance)이 요구되는 애플리케이션을 지원한다. 이는 일반적으로 가상 머신 디스크(Virtual Machine Disk), 데이터베이스(Database), 임시 학습 환경(Temporary Training Environment)에 사용된다. 파일 저장소(File Storage)는 계층적 디렉터리 구조(Hierarchical Directory Structure)와 공유 접근 메커니즘(Shared Access Mechanism)을 제공하여 여러 컴퓨팅 노드와 애플리케이션이 익숙한 파일 시스템 인터페이스(File System Interface)를 통해 공통 데이터셋에 접근할 수 있도록 한다.

데이터 레이크(Data Lake)는 대량의 정형 데이터(Structured Data), 반정형 데이터(Semi-structured Data), 비정형 데이터(Unstructured Data)를 원본 형식(Native Format) 또는 표준화된 형식(Standardized Format)으로 저장하기 위한 중앙집중형 저장소(Centralized Repository)를 제공한다. 데이터 웨어하우스(Data Warehouse)는 분석 질의(Analytical Query)에 최적화된 체계적인 정보 관리에 중점을 두며, 데이터 레이크하우스(Data Lakehouse) 아키텍처는 두 접근 방식의 특성을 결합한다. 이러한 아키텍처는 데이터 엔지니어링(Data Engineering), 분석 처리(Analytical Processing), 모델 개발 환경(Model Development Environment)을 연결하여 기계학습 워크플로를 지원한다.

데이터 구성(Data Organization)과 메타데이터 관리(Metadata Management)는 대규모 기계학습 프로젝트 전반에서 접근성(Accessibility)과 일관성(Consistency)을 유지하는 데 필수적이다. 메타데이터는 데이터셋의 출처(Dataset Origin), 스키마(Schema), 생성 타임스탬프(Creation Timestamp), 처리 이력(Processing History), 소유권(Ownership), 사용 제한사항(Usage Restrictions)을 설명한다. 데이터 카탈로그(Data Catalog)는 엔지니어링 팀이 가용 정보를 탐색하고 평가할 수 있도록 하여 불필요한 데이터 중복(Data Duplication)을 감소시키면서 협업(Collaboration), 추적성(Traceability), 데이터 거버넌스(Data Governance)를 향상시킨다.

데이터셋 버전 관리(Dataset Versioning)는 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset)의 변경사항을 추적하기 위한 통제된 메커니즘을 구축한다. 각 데이터셋 버전은 식별 가능한 참조 정보(Identifiable Reference), 처리 구성(Processing Configuration), 관련 메타데이터(Relevant Metadata)와 연결되어야 한다. 데이터 버전 관리 도구(Data Version Control, DVC) 및 버전 인식 저장 시스템(Version-aware Storage System)은 지속적으로 변경되는 데이터셋에 의존하지 않고 실험에서 특정 데이터 상태(Data State)를 참조할 수 있도록 하여 재현성(Reproducibility)을 지원한다.

특징 저장소(Feature Storage)는 기계학습 모델에서 사용되는 변환된 데이터(Transformed Data)의 일관된 관리와 검색을 지원한다. 특징 저장 시스템(Feature Store)은 재사용 가능한 특징(Reusable Features)을 구성하고, 과거 특징 값(Historical Feature Values)을 유지하며, 학습 및 추론 환경에 특징을 공급하기 위한 메커니즘을 제공한다. 오프라인 특징 저장소(Offline Feature Storage)와 온라인 특징 저장소(Online Feature Storage)는 학습-서빙 불일치(Training-serving Skew)를 감소시키고 신뢰할 수 있는 운영 예측(Production Prediction)을 보장하기 위해 논리적 일관성을 유지해야 한다.

모델 산출물 관리(Model Artifact Management)는 기존 데이터셋을 넘어 저장소의 관리 책임을 확장한다. 학습된 모델 가중치(Trained Model Weights), 구성 파일(Configuration File), 토크나이저 정의(Tokenizer Definition), 전처리 구성요소(Preprocessing Component), 평가 보고서(Evaluation Report), 의존성 정보(Dependency Information)는 체계적으로 보존되어야 한다. 산출물 저장소(Artifact Repository)와 모델 레지스트리(Model Registry)의 통합은 원래 학습 환경과의 명확한 연관성을 유지하면서 검증된 모델 버전의 검색, 배포, 감사 및 복원을 가능하게 한다.

저장소 성능(Storage Performance)은 기계학습 인프라의 연산 효율성(Computational Efficiency)에 직접적인 영향을 미친다. 느린 데이터 검색(Data Retrieval), 불충분한 입출력 처리량(Input/Output Throughput), 과도한 네트워크 지연시간(Network Latency)은 GPU 가속기가 학습 배치(Training Batch)를 기다리는 동안 유휴 상태(Idle State)에 머무르게 할 수 있다. 데이터 캐싱(Data Caching), 병렬 로딩(Parallel Loading), 사전 인출(Prefetching), 효율적인 직렬화 형식(Serialization Format), 적절한 데이터셋 분할(Dataset Partitioning)은 저장소 성능을 향상시키고 지속적인 연산 워크로드를 유지하는 데 기여한다.

데이터 보안 메커니즘(Data Security Mechanism)은 정보의 저장, 전송 및 운영상 활용 전반에 걸쳐 정보를 보호해야 한다. 저장 데이터 암호화(Encryption at Rest), 전송 데이터 암호화(Encryption in Transit), 신원 및 접근 관리(Identity and Access Management), 역할 기반 권한(Role-based Permissions), 감사 로깅(Audit Logging)은 비인가 접근 위험(Unauthorized Access Risk)을 감소시킨다. 민감 정보(Sensitive Information)는 보안 요구사항에 따라 분리되어야 하며, 보존 및 삭제 정책(Retention and Deletion Policy)은 조직의 거버넌스 표준(Governance Standards)과 적용 가능한 규제 의무(Regulatory Obligations)를 반영해야 한다.

데이터 내구성(Data Durability)과 재해 복구(Disaster Recovery)는 가치 있는 기계학습 자산(Machine Learning Assets)을 보존하는 데 매우 중요하다. 저장소 복제(Storage Replication), 자동화된 백업(Automated Backup), 무결성 검증(Integrity Verification), 지리적으로 분산된 복구 메커니즘(Geographically Distributed Recovery Mechanism)은 영구적인 데이터 손실(Permanent Data Loss)의 위험을 감소시킨다. 복구 절차(Recovery Procedure)는 데이터셋, 모델 산출물, 운영 구성이 허용 가능한 복구 시간 목표(Recovery Time Objective, RTO)와 복구 시점 목표(Recovery Point Objective, RPO) 내에서 복원될 수 있도록 정기적으로 테스트되어야 한다.

저장소 수명주기 관리(Storage Lifecycle Management)는 조직이 데이터 접근성(Data Accessibility), 보존 요구사항(Retention Requirements), 인프라 비용(Infrastructure Costs) 사이의 균형을 확보할 수 있도록 한다. 빈번하게 접근하는 학습 데이터셋은 고성능 저장소(High-performance Storage)를 요구할 수 있는 반면, 과거 실험 결과(Historical Experiments)와 비활성 모델 산출물(Inactive Model Artifact)은 저비용 아카이브 계층(Lower-cost Archival Tier)으로 이전할 수 있다. 자동화된 보존 정책(Automated Retention Policy)과 통제된 삭제 메커니즘(Controlled Deletion Mechanism)은 재현성 및 규제 준수(Compliance)에 필요한 정보를 보존하면서 통제되지 않는 저장소 용량 증가를 방지하는 데 기여한다.

궁극적으로 효과적인 저장소 및 데이터 관리는 확장 가능한 저장 기술(Scalable Storage Technology), 메타데이터 관리(Metadata Management), 데이터셋 버전 관리(Dataset Versioning), 특징 관리(Feature Management), 산출물 보존(Artifact Preservation), 보안(Security), 수명주기 자동화(Lifecycle Automation)를 결합하는 통합 아키텍처(Integrated Architecture)를 요구한다. 저장 인프라(Storage Infrastructure)는 실제 워크로드 특성(Workload Characteristics)과 조직의 요구사항(Organizational Requirements)에 따라 설계되어야 한다. 이러한 접근 방식은 전체 MLOps 수명주기를 위한 신뢰할 수 있고 추적 가능하며 경제적으로 지속 가능한 데이터 기반(Data Foundation)을 구축한다.

## 06.05 Networking and Security

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

네트워킹 및 보안(Networking and Security)은 MLOps 인프라의 필수 구성요소로서, 신뢰할 수 있는 통신을 가능하게 하고 컴퓨팅 자원(Computational Resources), 데이터셋(Datasets), 모델 산출물(Model Artifacts), 운영 서비스(Operational Services)를 보호한다. 기계학습 환경은 모델 수명주기(Model Lifecycle) 전반에 걸쳐 정보를 교환하는 수많은 상호연결 구성요소로 이루어진다. 효과적인 네트워크 아키텍처(Network Architecture)와 보안 메커니즘(Security Mechanism)은 이러한 상호작용이 효율적이고 통제 가능하며 복원력을 유지하도록 보장한다.

네트워크 아키텍처(Network Architecture)는 컴퓨팅 노드(Computing Node), 저장 시스템(Storage System), 학습 환경(Training Environment), 배포 플랫폼(Deployment Platform), 모니터링 서비스(Monitoring Service)가 서로 통신하는 방식을 결정한다. 클라우드 환경에서는 가상 사설 클라우드(Virtual Private Cloud, VPC), 서브넷(Subnet), 라우팅 테이블(Routing Table), 네트워크 게이트웨이(Network Gateway)가 논리적 분리(Logical Separation)와 연결성(Connectivity)을 제공한다. 온프레미스 환경(On-premise Environment)은 물리적 네트워킹 장비(Physical Networking Equipment), 가상 네트워크(Virtual Network), 소프트웨어 정의 네트워킹(Software-defined Networking) 기술을 통해 유사한 기능을 구현한다.

네트워크 분할(Network Segmentation)은 워크로드 특성(Workload Characteristics), 운영 책임(Operational Responsibilities), 보안 요구사항(Security Requirements)에 따라 격리된 통신 영역(Isolated Communication Zone)을 구축한다. 개발, 학습, 테스트 및 운영 환경은 비인가 상호작용(Unauthorized Interaction)을 방지하고 보안 사고(Security Incident)의 확산을 제한하기 위해 분리되어야 한다. 방화벽(Firewall), 보안 그룹(Security Group), 네트워크 접근 제어 목록(Network Access Control List), 컨테이너 네트워크 정책(Container Network Policy)은 인프라 구성요소 사이의 통신을 제어한다.

네트워크 성능(Network Performance)은 분산 기계학습 워크로드(Distributed Machine Learning Workload)의 효율성에 직접적인 영향을 미친다. 대규모 모델 학습(Large-scale Model Training)은 연산 노드 사이에서 기울기(Gradients), 모델 매개변수(Model Parameters), 중간 연산 결과(Intermediate Computational Results)를 빈번하게 교환해야 한다. 불충분한 네트워크 대역폭(Network Bandwidth), 과도한 지연시간(Latency), 패킷 손실(Packet Loss)은 가속기 활용률(Accelerator Utilization)과 분산 학습 효율성(Distributed Training Efficiency)을 감소시킬 수 있다. 고성능 상호연결(High-performance Interconnect)과 최적화된 통신 프로토콜(Communication Protocol)은 이러한 제약을 완화하는 데 기여한다.

보안 연결성(Secure Connectivity)은 기계학습 워크플로(Machine Learning Workflow)가 클라우드 플랫폼(Cloud Platform), 온프레미스 시설(On-premise Facility), 엣지 컴퓨팅 환경(Edge Computing Environment)에 걸쳐 운영될 때 특히 중요하다. 가상 사설 네트워크(Virtual Private Network, VPN), 전용 네트워크 연결(Dedicated Network Connection), 암호화된 통신 채널(Encrypted Communication Channel)은 지리적으로 분산된 시스템 사이에서 통제된 정보 교환을 가능하게 한다. 하이브리드 인프라(Hybrid Infrastructure)는 운영 연속성(Operational Continuity)을 저해하지 않으면서 네트워크 중단(Network Interruption)과 연결성 제한(Connectivity Limitation)에도 대응할 수 있어야 한다.

신원 및 접근 관리(Identity and Access Management, IAM)는 컴퓨팅 자원, 데이터셋, 모델 레지스트리(Model Registry), 배포 서비스(Deployment Service)에 대한 접근을 제어하기 위한 메커니즘을 구축한다. 역할 기반 접근 제어(Role-Based Access Control, RBAC)는 운영 책임에 따라 권한(Permission)을 할당하며, 최소 권한 원칙(Principle of Least Privilege)은 필요한 자원에 대해서만 접근을 허용한다. 사용자(Human User), 자동화된 파이프라인(Automated Pipeline), 기계 신원(Machine Identity)에는 개별적으로 정의되고 적절한 범위로 제한된 권한이 부여되어야 한다.

데이터 암호화(Data Encryption)는 기계학습 수명주기 전반에서 정보를 저장하고 전송하는 동안 민감 정보(Sensitive Information)를 보호한다. 전송 계층 보안(Transport Layer Security, TLS)은 인프라 구성요소 사이의 암호화된 통신을 제공하며, 저장소 암호화(Storage Encryption)는 영구 저장된 데이터셋과 모델 산출물을 보호한다. 암호화 키(Encryption Key)는 조직의 보안 정책(Security Policy)에 따라 안전한 생성(Generation), 저장(Storage), 순환(Rotation), 폐기(Revocation), 복구(Recovery)를 지원하는 통제된 메커니즘을 통해 관리되어야 한다.

제로 트러스트 아키텍처(Zero Trust Architecture)는 네트워크상의 위치만으로 신뢰를 부여하지 않는 보안 접근 방식을 제공한다. 접근 요청(Access Request)은 검증된 신원(Verified Identity), 자원 접근 권한(Resource Permission), 장치 상태(Device Condition), 적용 가능한 보안 정책을 기반으로 평가된다. MLOps 환경에서 이러한 접근 방식은 학습 파이프라인(Training Pipeline), 배포 서비스, 저장 시스템, 외부 애플리케이션 사이의 암묵적 신뢰(Implicit Trust)를 감소시키면서 인프라 내부에서의 비인가 측면 이동(Unauthorized Lateral Movement)을 제한한다.

애플리케이션 프로그래밍 인터페이스 보안(Application Programming Interface Security, API Security)은 모델 추론 엔드포인트(Model Inference Endpoint)와 운영 관리 서비스(Operational Management Service)를 보호하는 데 매우 중요하다. 인증(Authentication), 인가(Authorization), 입력 검증(Input Validation), 요청 빈도 제한(Rate Limiting), 요청 모니터링(Request Monitoring)은 비인가 접근과 서비스 악용(Service Abuse)을 방지하는 데 기여한다. API 게이트웨이(API Gateway)와 부하 분산기(Load Balancer)는 통신 정책(Communication Policy)을 적용하고, 수신 요청(Incoming Request)을 분산하며, 운영 기계학습 서비스에 대한 안정적인 접근을 유지하기 위한 중앙집중형 메커니즘을 제공한다.

컨테이너 및 오케스트레이션 보안(Container and Orchestration Security)은 공유 컴퓨팅 환경(Shared Computational Environment)에서 운영되는 기계학습 워크로드를 보호한다. 컨테이너 이미지(Container Image)는 신뢰할 수 있는 저장소(Trusted Repository)에서 제공되어야 하며, 배포 이전에 취약점 검사(Vulnerability Scanning)를 수행해야 한다. Kubernetes 보안 정책(Kubernetes Security Policy), 제한된 실행 권한(Restricted Execution Privilege), 워크로드 격리(Workload Isolation), 통제된 네트워크 통신(Controlled Network Communication)은 침해된 컨테이너(Compromised Container)와 기반 인프라에 대한 비인가 접근으로 발생하는 위험을 감소시킨다.

보안 모니터링(Security Monitoring)은 네트워크 활동(Network Activity), 인증 이벤트(Authentication Event), 자원 접근 패턴(Resource Access Pattern), 잠재적 보안 사고(Potential Security Incident)에 대한 지속적인 가시성(Visibility)을 제공한다. 중앙집중형 로깅(Centralized Logging), 침입 탐지 시스템(Intrusion Detection System, IDS), 보안 정보 및 이벤트 관리(Security Information and Event Management, SIEM) 플랫폼은 체계적인 위협 식별(Threat Identification)과 조사(Investigation)를 지원한다. 자동화된 경보(Automated Alert)와 사고 대응 절차(Incident Response Procedure)는 운영팀이 비정상적인 행동(Abnormal Behavior)을 탐지하고 새롭게 발생하는 보안 위험에 대응할 수 있도록 한다.

기계학습 인프라는 데이터셋, 모델 산출물, 자동화된 파이프라인을 대상으로 하는 위협에 대한 보호도 요구한다. 데이터 오염 공격(Data Poisoning), 모델 변조(Model Tampering), 비인가 모델 추출(Unauthorized Model Extraction), 소프트웨어 공급망 침해(Software Supply Chain Compromise)는 시스템 무결성(System Integrity)을 저해할 수 있다. 산출물 서명(Artifact Signing), 체크섬 검증(Checksum Verification), 의존성 검사(Dependency Scanning), 통제된 데이터 출처 관리(Controlled Data Provenance), 배포 승인 메커니즘(Deployment Approval Mechanism)은 신뢰할 수 있는 기계학습 워크플로를 구축하는 데 기여한다.

네트워크 복원력(Network Resilience)과 보안(Security)은 인프라 신뢰성 계획(Infrastructure Reliability Planning)에 통합되어야 한다. 이중화된 네트워크 연결(Redundant Network Connection), 자동화된 장애 전환(Automated Failover), 분산 부하 균형(Distributed Load Balancing), 서비스 거부 공격 방어(Denial-of-Service Protection)는 인프라 장애 또는 악의적인 활동이 발생하는 동안 서비스 가용성(Service Availability)을 유지하는 데 기여한다. 정기적인 보안 평가(Security Assessment), 취약점 관리(Vulnerability Management), 재해 복구 테스트(Disaster Recovery Testing), 구성 검토(Configuration Review)는 운영 복원력(Operational Resilience)의 지속적인 향상을 지원한다.

궁극적으로 효과적인 네트워킹 및 보안 관리(Networking and Security Management)는 네트워크 아키텍처(Network Architecture), 통신 성능(Communication Performance), 신원 관리(Identity Management), 암호화(Encryption), 워크로드 격리(Workload Isolation), 위협 탐지(Threat Detection), 보안 거버넌스(Security Governance)를 결합하는 통합적 접근 방식(Integrated Approach)을 요구한다. 보안은 독립적인 운영 활동으로 구현되는 것이 아니라 전체 기계학습 수명주기에 내재화되어야 한다. 이러한 접근 방식은 실제 운영 MLOps 환경(Production MLOps Environment)을 위한 신뢰할 수 있고 확장 가능하며 높은 신뢰성을 갖춘 기반을 구축한다.

## 06.06 CI CD for ML [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

기계학습을 위한 지속적 통합 및 지속적 제공 또는 배포(Continuous Integration and Continuous Delivery or Deployment, CI/CD)는 기계학습 시스템의 통합(Integration), 검증(Validation), 패키징(Packaging), 배포(Deployment)를 자동화하기 위한 체계적인 접근 방식이다. 기존 소프트웨어 개발(Conventional Software Development)과 달리 기계학습 운영(Machine Learning Operations)은 소스 코드(Source Code)뿐만 아니라 데이터셋(Dataset), 모델 매개변수(Model Parameters), 학습 구성(Training Configuration), 실험 결과(Experimental Results)도 관리해야 한다. CI/CD는 이러한 상호연결된 구성요소를 조율하기 위한 구조화된 기반을 제공한다.

지속적 통합(Continuous Integration, CI)은 변경사항을 공유 소스 코드 저장소(Shared Source Code Repository)에 통합하면서 정확성(Correctness)과 호환성(Compatibility)을 자동으로 검증하는 데 중점을 둔다. 기계학습 프로젝트에서 통합 파이프라인(Integration Pipeline)은 전처리 함수(Preprocessing Function), 특징 공학 구성요소(Feature Engineering Component), 학습 스크립트(Training Script), 모델 아키텍처(Model Architecture), 추론 인터페이스(Inference Interface)를 검증해야 한다. 자동화된 검증(Automated Validation)은 엔지니어링 팀이 구현 오류(Implementation Error)를 조기에 탐지하고 일관된 개발 표준(Development Standards)을 유지할 수 있도록 한다.

기계학습 테스트(Machine Learning Testing)는 기존 소프트웨어의 단위 테스트(Unit Testing)와 통합 테스트(Integration Testing)를 넘어 확장된다. 데이터 검증(Data Validation)은 데이터셋 스키마(Dataset Schema), 결측값(Missing Values), 통계적 분포(Statistical Distribution), 특징 일관성(Feature Consistency)을 검사해야 한다. 모델 검증(Model Validation)은 예측 성능(Predictive Performance), 강건성(Robustness), 운영 요구사항(Operational Requirements)과의 호환성을 평가해야 한다. 이러한 추가적인 테스트 메커니즘은 기술적으로 정상 작동하지만 통계적으로 신뢰할 수 없는 모델이 배포 파이프라인(Deployment Pipeline)의 다음 단계로 진행되는 것을 방지한다.

지속적 제공(Continuous Delivery)은 검증된 기계학습 구성요소를 운영 환경에 배포할 수 있도록 준비하는 자동화된 프로세스를 구축한다. 학습 결과물(Training Outputs), 모델 산출물(Model Artifacts), 구성 파일(Configuration Files), 의존성 정의(Dependency Definitions), 컨테이너 이미지(Container Images)는 체계적으로 패키징되어 통제된 저장소(Controlled Repository)에 저장된다. 배포 후보(Deployment Candidate)는 적절한 승인 이후 릴리스(Release)할 수 있는 상태로 유지되며, 이를 통해 조직은 모든 변경사항을 운영 환경에 자동으로 적용하지 않고도 운영 준비 상태(Operational Readiness)를 유지할 수 있다.

지속적 배포(Continuous Deployment)는 사전에 정의된 승인 기준(Predefined Acceptance Criteria)이 충족되면 검증된 변경사항을 운영 환경에 자동으로 릴리스함으로써 지속적 제공을 확장한다. 기계학습 배포 파이프라인은 새로운 모델 버전(Model Version)을 활성화하기 전에 소프트웨어 정확성(Software Correctness)과 모델 성능(Model Performance)을 모두 평가해야 한다. 자동화된 배포(Automated Deployment)는 적절한 모니터링(Monitoring), 거버넌스(Governance), 복구 메커니즘(Recovery Mechanism)이 구축되어 있다는 전제하에 빈번한 모델 업데이트(Model Update)가 요구되는 환경에서 특히 유용하다.

지속적 학습(Continuous Training, CT)은 관련 조건이 감지되었을 때 모델 재학습(Model Retraining)을 자동화함으로써 CI/CD를 보완한다. 재학습은 새롭게 확보된 데이터셋(Newly Available Dataset), 예약 실행(Scheduled Execution), 데이터 분포 변화(Data Distribution Change), 예측 성능 저하(Predictive Performance Degradation)에 의해 시작될 수 있다. 지속적 학습 파이프라인(Continuous Training Pipeline)은 자동으로 생성된 모델의 추적성(Traceability)과 재현성(Reproducibility)을 유지하기 위해 데이터셋 참조 정보(Dataset References), 학습 구성, 평가 결과(Evaluation Results), 모델 계보(Model Lineage)를 보존해야 한다.

버전 관리(Version Control)는 기계학습 파이프라인 전반에서 변경사항을 관리하기 위한 기반을 제공한다. Git 저장소(Git Repository)는 일반적으로 소스 코드, 파이프라인 정의(Pipeline Definitions), 구성 파일, 인프라 명세(Infrastructure Specifications)를 관리하며, 전용 저장 시스템(Dedicated Storage System)은 대규모 데이터셋과 모델 산출물을 관리한다. 이러한 버전 관리 메커니즘(Versioning Mechanism)을 조율함으로써 각 배포 후보를 특정 코드, 데이터, 모델 매개변수 및 실행 환경(Execution Environment)의 조합과 연결할 수 있다.

자동화된 빌드 파이프라인(Automated Build Pipeline)은 기계학습 소스 코드와 의존성(Dependencies)을 실행 및 배포 가능한 구성요소로 변환한다. Docker와 같은 컨테이너화 기술(Containerization Technology)은 학습 및 추론 애플리케이션(Inference Application)을 필요한 런타임 환경(Runtime Environment)과 함께 패키징할 수 있도록 한다. 빌드 프로세스(Build Process)는 개발 환경과 운영 환경 사이의 일관성을 보장하기 위해 의존성 검증(Dependency Verification), 취약점 검사(Vulnerability Scanning), 구성 검증(Configuration Validation), 산출물 식별(Artifact Identification)을 포함해야 한다.

모델 평가 게이트(Model Evaluation Gate)는 기계학습 CI/CD 파이프라인 내부에 통제된 의사결정 지점(Controlled Decision Point)을 구축한다. 후보 모델(Candidate Model)은 예측 정확도(Predictive Accuracy), 정밀도(Precision), 재현율(Recall), 추론 지연시간(Inference Latency), 자원 소비량(Resource Consumption), 기타 응용 분야별 요구사항을 포함하는 사전 정의된 승인 기준을 충족해야 한다. 대표성 있는 데이터셋(Representative Dataset)과 기존 운영 모델(Production Model)을 기반으로 수행되는 평가는 성능 퇴행(Performance Regression)을 방지하고 근거 기반 배포 의사결정(Evidence-based Deployment Decision)을 지원한다.

모델 레지스트리(Model Registry)와 산출물 저장소(Artifact Repository)는 검증된 배포 후보를 관리하기 위한 중앙집중형 메커니즘(Centralized Mechanism)을 제공한다. 등록된 각 모델 버전에는 학습 데이터셋(Training Dataset), 소스 코드 개정 정보(Source Code Revision), 평가 지표(Evaluation Metrics), 런타임 의존성(Runtime Dependencies), 승인 상태(Approval Status)에 대한 참조 정보가 포함되어야 한다. CI/CD 파이프라인과 모델 레지스트리의 통합은 전체 배포 수명주기(Deployment Lifecycle)에 걸쳐 추적성, 거버넌스 및 재현성을 유지하면서 자동화된 모델 승격(Automated Model Promotion)을 가능하게 한다.

배포 전략(Deployment Strategy)은 새로운 기계학습 모델을 운영 환경에 도입할 때 발생하는 운영 위험(Operational Risk)을 감소시킨다. 카나리 배포(Canary Deployment)는 새로운 모델을 제한된 비율의 운영 트래픽(Production Traffic)에 점진적으로 노출하는 반면, 블루-그린 배포(Blue-Green Deployment)는 기존 버전과 후보 버전을 위한 별도의 환경을 유지한다. 섀도 배포(Shadow Deployment)는 후보 모델의 예측 결과를 사용자에게 노출하지 않고 실제 운영 입력(Production Input)을 활용하여 후보 모델을 평가함으로써 운영 활성화(Operational Activation) 이전에 성능 비교(Performance Comparison)를 지원한다.

롤백 메커니즘(Rollback Mechanism)은 새롭게 배포된 모델이 예상하지 못한 동작(Unexpected Behavior)을 나타낼 때 서비스 신뢰성(Service Reliability)을 유지하는 데 필수적이다. CI/CD 파이프라인은 이전에 검증된 모델 버전, 컨테이너 이미지, 구성 파일, 배포 명세(Deployment Specifications)를 보존해야 한다. 자동화되거나 수동으로 승인된 롤백 절차(Rollback Procedure)는 운영 중단(Operational Disruption)을 최소화하면서 운영 환경이 성능 저하(Performance Degradation), 호환성 장애(Compatibility Failure), 인프라 문제(Infrastructure Problem)로부터 복구될 수 있도록 한다.

보안(Security)과 거버넌스(Governance)는 기계학습 CI/CD 워크플로(Workflow) 전반에 통합되어야 한다. 파이프라인 실행 환경(Pipeline Execution Environment)은 제한된 권한(Restricted Permissions), 안전하게 관리되는 자격 증명(Securely Managed Credentials), 신뢰할 수 있는 의존성(Trusted Dependencies), 운영 인프라(Production Infrastructure)에 대한 통제된 접근(Controlled Access)을 활용해야 한다. 산출물 서명(Artifact Signing), 감사 로깅(Audit Logging), 승인 메커니즘(Approval Mechanism), 자동화된 보안 평가(Automated Security Assessment)는 배포 프로세스의 무결성(Integrity)을 보호하고 운영 기계학습 시스템에 대한 비인가 변경(Unauthorized Modification)을 방지하는 데 기여한다.

CI/CD 구현은 일반적으로 GitHub Actions, GitLab CI/CD, Jenkins, 클라우드 네이티브 자동화 서비스(Cloud-native Automation Service)와 같은 플랫폼을 활용한다. 이러한 플랫폼은 저장소 변경사항(Repository Changes), 예약된 이벤트(Scheduled Events), 외부 트리거(External Trigger)에 대응하여 사전에 정의된 워크플로(Predefined Workflow)를 실행한다. 기계학습 오케스트레이션 프레임워크(Machine Learning Orchestration Framework), 컨테이너 레지스트리(Container Registry), 모델 레지스트리, Kubernetes 환경과의 통합은 학습, 평가, 패키징 및 배포 활동 전반에 걸쳐 자동화된 조율(Automated Coordination)을 가능하게 한다.

궁극적으로 효과적인 기계학습 CI/CD는 지속적 통합(Continuous Integration), 자동화된 테스트(Automated Testing), 지속적 학습(Continuous Training), 산출물 관리(Artifact Management), 통제된 배포(Controlled Deployment), 모니터링(Monitoring), 복구 메커니즘(Recovery Mechanism)을 결합하는 통합적 접근 방식(Integrated Approach)을 요구한다. 자동화(Automation)는 예측 신뢰성(Predictive Reliability), 보안, 운영 거버넌스(Operational Governance)를 저해하지 않으면서 모델 제공(Model Delivery)을 가속화해야 한다. 이러한 접근 방식은 실험적 기계학습 개발(Experimental Machine Learning Development)을 반복 가능하고 확장 가능하며 지속 가능한 운영 엔지니어링 프로세스(Production Engineering Process)로 전환한다.

## 06.07 Secrets and Config Management [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

비밀 정보 및 구성 관리(Secrets and Configuration Management)는 MLOps 인프라의 필수 구성요소로서, 기계학습 애플리케이션(Machine Learning Application)이 서로 다른 환경에서 안전하고 일관되며 재현 가능한 방식으로 운영되도록 보장한다. 기계학습 시스템은 수많은 구성 매개변수(Configuration Parameters), 인증 자격 증명(Authentication Credentials), 서비스 엔드포인트(Service Endpoints), 인프라 설정(Infrastructure Settings)에 의존한다. 효과적인 관리는 민감 정보(Sensitive Information)와 운영 구성(Operational Configuration)을 애플리케이션 소스 코드(Application Source Code)로부터 분리한다.

비밀 정보(Secrets)는 보호된 자원(Protected Resources)에 접근하고 인프라 구성요소 사이에서 신뢰할 수 있는 통신(Trusted Communication)을 구축하는 데 필요한 민감 정보를 의미한다. 대표적인 예로는 데이터베이스 비밀번호(Database Password), API 키(API Key), 인증 토큰(Authentication Token), 암호화 키(Encryption Key), 서비스 계정 자격 증명(Service Account Credentials)이 있다. 이러한 비밀 정보의 비인가 노출(Unauthorized Exposure)은 데이터셋, 모델 산출물(Model Artifacts), 컴퓨팅 자원(Computational Resources), 운영 서비스(Production Services)를 침해하여 심각한 운영 및 보안 위험(Operational and Security Risks)을 초래할 수 있다.

구성 관리(Configuration Management)는 애플리케이션 동작(Application Behavior)과 인프라 운영(Infrastructure Operation)을 결정하는 매개변수를 구성하고 제어하는 데 중점을 둔다. 기계학습 구성(Machine Learning Configuration)에는 모델 아키텍처(Model Architecture), 학습률(Learning Rate), 배치 크기(Batch Size), 데이터셋 위치(Dataset Location), 자원 요구사항(Resource Requirements), 추론 임계값(Inference Threshold), 배포 설정(Deployment Settings)이 포함될 수 있다. 이러한 매개변수의 외부화(Externalization)는 기반 구현을 수정하지 않고도 애플리케이션이 여러 환경에서 운영될 수 있도록 한다.

비밀 정보와 일반 구성 매개변수를 분리하는 것은 근본적인 보안 원칙(Security Principle)이다. 비민감 구성(Non-sensitive Configuration)은 일반적으로 버전 관리 저장소(Version-controlled Repository)에서 유지할 수 있는 반면, 기밀 자격 증명(Confidential Credentials)은 전용 비밀 정보 관리 시스템(Dedicated Secrets Management System)에 저장되어야 한다. 민감 정보를 소스 코드, 학습 스크립트(Training Script), 컨테이너 이미지(Container Image), 구성 파일(Configuration File)에 직접 삽입하는 하드코딩(Hardcoding)은 정보 노출 위험(Exposure Risk)을 증가시키고 자격 증명 교체(Credential Rotation)와 보안 유지관리(Security Maintenance)를 복잡하게 만든다.

전용 비밀 정보 관리 플랫폼(Dedicated Secrets Management Platform)은 민감 정보를 안전하게 저장(Storage), 검색(Retrieval), 배포(Distribution), 교체(Rotation)하기 위한 중앙집중형 메커니즘(Centralized Mechanism)을 제공한다. HashiCorp Vault, AWS Secrets Manager, Google Cloud Secret Manager, Azure Key Vault와 같은 도구는 기밀 자원(Confidential Resources)에 대한 통제된 접근(Controlled Access)을 지원한다. 이러한 플랫폼은 신원 관리 시스템(Identity Management System), 암호화 메커니즘(Encryption Mechanism), 감사 로깅(Audit Logging) 기능과 통합되어 일관된 보안 거버넌스(Security Governance)를 구축한다.

환경 변수(Environment Variable)는 실행 과정에서 기계학습 애플리케이션에 구성 매개변수와 자격 증명을 제공하기 위해 일반적으로 사용되는 메커니즘이다. 이러한 접근 방식은 런타임 설정(Runtime Settings)을 애플리케이션 소스 코드로부터 분리하고 서로 다른 환경 사이에서 이식 가능한 배포(Portable Deployment)를 지원한다. 그러나 민감한 환경 변수는 프로세스 검사(Process Inspection), 진단 출력(Diagnostic Output), 애플리케이션 로그(Application Logs), 부적절하게 구성된 실행 환경(Execution Environment)을 통해 노출될 수 있으므로 신중하게 보호되어야 한다.

컨테이너화된 기계학습 환경(Containerized Machine Learning Environment)은 실행 중인 워크로드에 구성 정보와 비밀 정보를 주입(Injection)하기 위한 구조화된 메커니즘을 요구한다. Kubernetes의 구성 맵(ConfigMap)은 비민감 구성 정보를 관리하며, Kubernetes 비밀 정보(Secret)는 기밀 값을 배포하기 위한 메커니즘을 제공한다. Kubernetes Secrets는 저장 계층(Storage Layer)에서 기본적으로 암호화되지 않으므로 적절한 암호화 설정(Encryption Settings), 접근 제한(Access Restrictions), 외부 비밀 정보 관리 시스템(External Secrets Management System)과의 통합이 필요하다.

구성 버전 관리(Configuration Versioning)는 학습 실험(Training Experiment), 모델 평가(Model Evaluation), 운영 배포(Production Deployment)와 관련된 정확한 매개변수를 보존함으로써 재현성(Reproducibility)을 지원한다. YAML, JSON, TOML과 같은 구조화된 구성 형식(Structured Configuration Format)은 애플리케이션 설정을 일관되게 표현할 수 있도록 한다. Hydra 및 OmegaConf와 같은 구성 관리 프레임워크(Configuration Management Framework)는 계층적 구성(Hierarchical Organization), 매개변수 조합(Parameter Composition), 환경별 설정 재정의(Environment-specific Override), 체계적인 실험 구성 관리(Experimental Configuration Management)를 지원한다.

환경별 구성 관리(Environment-specific Configuration Management)는 기계학습 애플리케이션이 개발(Development), 테스트(Testing), 스테이징(Staging), 운영(Production) 환경에 걸쳐 일관되게 작동할 수 있도록 한다. 각 환경은 서로 다른 자원 할당(Resource Allocation), 서비스 엔드포인트(Service Endpoint), 저장소 위치(Storage Location), 보안 정책(Security Policy), 모니터링 설정(Monitoring Settings)을 요구할 수 있다. 통제된 환경별 설정 재정의와 함께 공통 구성 정의(Shared Configuration Definition)를 유지하는 것은 운영 환경 사이의 의도하지 않은 상호작용을 방지하면서 불필요한 중복(Duplication)을 감소시킨다.

비밀 정보 교체(Secret Rotation)는 인증 자격 증명(Authentication Credentials), 접근 토큰(Access Token), 암호화 키(Encryption Key)를 주기적으로 교체함으로써 보안 위험(Security Risk)을 감소시킨다. 자동화된 교체 메커니즘(Automated Rotation Mechanism)은 의존 관계에 있는 애플리케이션과 인프라 서비스 사이에서 자격 증명 업데이트(Credential Update)를 조율함으로써 운영 중단(Operational Disruption)을 최소화할 수 있다. 단기 유효 자격 증명(Short-lived Credentials)과 워크로드 신원 메커니즘(Workload Identity Mechanism)은 장기간 유지되는 비밀 정보(Persistent Secrets)에 대한 의존성을 더욱 감소시켜 자격 증명 노출과 비인가 접근(Unauthorized Access)의 잠재적 영향을 제한한다.

접근 제어 정책(Access Control Policy)은 어떤 사용자, 애플리케이션, 자동화된 파이프라인(Automated Pipeline)이 비밀 정보와 구성 정보를 검색하거나 수정할 수 있는지를 결정한다. 최소 권한 원칙(Principle of Least Privilege)은 각 신원(Identity)에 할당된 책임을 수행하는 데 필요한 권한만 부여하도록 보장한다. 역할 기반 접근 제어(Role-based Access Control, RBAC), 워크로드 인증(Workload Authentication), 자원 수준 인가(Resource-level Authorization), 환경별 접근 권한(Environment-specific Permission)은 명확한 운영 책임성(Operational Accountability)을 유지하면서 비인가 접근을 방지하는 데 기여한다.

CI/CD 파이프라인과의 통합(Integration with CI/CD Pipelines)은 자동화된 기계학습 워크플로(Machine Learning Workflow) 전반에서 비밀 정보와 구성 정보가 안전하게 관리될 수 있도록 한다. 빌드(Build), 학습(Training), 평가(Evaluation), 배포(Deployment) 프로세스는 인가된 비밀 정보 관리 시스템으로부터 필요한 자격 증명을 동적으로 검색(Dynamic Retrieval)해야 한다. 민감한 값(Sensitive Values)은 파이프라인 로그(Pipeline Logs), 생성된 산출물(Generated Artifacts), 컨테이너 이미지에서 제외되어야 하며, 구성 변경사항(Configuration Changes)은 자동화된 검증(Automated Validation)과 적절한 승인 절차(Approval Procedure)를 거쳐야 한다.

구성 검증(Configuration Validation)과 구성 드리프트 탐지(Configuration Drift Detection)는 운영 일관성(Operational Consistency)을 유지하는 데 필수적이다. 구성 스키마(Configuration Schema), 유형 검사(Type Checking), 매개변수 제약조건(Parameter Constraints), 자동화된 테스트(Automated Testing)는 배포 이전에 유효하지 않거나 호환되지 않는 설정을 식별하는 데 기여한다. 구성 드리프트(Configuration Drift)는 실제 인프라 또는 애플리케이션 설정이 승인된 구성 정의(Approved Configuration Definition)로부터 벗어날 때 발생한다. 코드형 인프라(Infrastructure as Code, IaC)와 선언적 배포 메커니즘(Declarative Deployment Mechanism)은 이러한 불일치의 지속적인 탐지(Continuous Detection)와 통제된 수정(Controlled Correction)을 지원한다.

감사 로깅(Audit Logging), 모니터링(Monitoring), 복구 메커니즘(Recovery Mechanism)은 비밀 정보 및 구성 관리의 신뢰성(Reliability)과 보안(Security)을 강화한다. 조직은 기밀 값을 노출하지 않으면서 자격 증명 접근 이벤트(Credential Access Event), 구성 수정(Configuration Modification), 권한 변경(Permission Change), 교체 활동(Rotation Activity)을 기록해야 한다. 안전한 백업 절차(Secure Backup Procedure), 버전 이력(Version History), 검증된 복구 메커니즘(Tested Recovery Mechanism)은 기밀성(Confidentiality)과 운영 연속성(Operational Continuity)을 유지하면서 핵심 구성 정보(Critical Configuration)를 복원할 수 있도록 한다.

궁극적으로 효과적인 비밀 정보 및 구성 관리는 안전한 자격 증명 저장(Secure Credential Storage), 외부화된 구성(Externalized Configuration), 버전 관리(Version Control), 접근 관리(Access Management), 자동화된 교체(Automated Rotation), 검증(Validation), 지속적 감사(Continuous Auditing)를 결합하는 통합적 접근 방식(Integrated Approach)을 요구한다. 민감 정보는 전체 기계학습 수명주기(Machine Learning Lifecycle)에 걸쳐 보호되어야 하며, 운영 구성은 일관성과 재현성을 유지해야 한다. 이러한 관리 방식은 운영 MLOps 인프라(Production MLOps Infrastructure)를 위한 안전하고 확장 가능하며 유지관리 가능한 기반을 구축한다.
