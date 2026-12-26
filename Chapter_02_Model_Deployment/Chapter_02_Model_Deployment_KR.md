**Volume 14. MLOps and Deployment**

# 02. Model Deployment

## 02.00 Model Deployment Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 배포(Model Deployment)는 학습과 평가를 완료한 머신러닝 모델(Machine Learning Model)을 실제 운영 환경에 통합하여 예측을 생성하고, 유입되는 데이터를 분석하며, 실질적인 의사결정을 지원할 수 있도록 하는 과정이다. 모델 학습(Model Training)이 과거 데이터로부터 패턴을 학습하는 데 중점을 둔다면, 모델 배포는 학습된 기능을 애플리케이션(Application), 서비스(Service) 및 사용자(User)가 활용할 수 있도록 제공하는 역할을 한다. 이는 실험적인 개발 단계에서 실제 운영 단계로 전환하는 중요한 과정이다. 성공적인 배포를 위해서는 실제 애플리케이션 환경에서 모델이 안정적이고 효율적이며 안전하고 일관되게 작동하도록 보장해야 한다.

모델 배포의 주요 목적은 학습이 완료된 모델을 운영 시스템에서 사용할 수 있는 구성 요소로 전환하는 것이다. 개발 과정에서 우수한 평가 결과를 달성한 모델이라고 해서 반드시 운영 환경(Production Environment)에 적합한 것은 아니다. 해당 모델은 데이터 소스(Data Source), 전처리 구성 요소(Preprocessing Component), 애플리케이션 인터페이스(Application Interface), 컴퓨팅 인프라(Computing Infrastructure) 및 모니터링 시스템(Monitoring System)과 통합되어야 한다. 따라서 모델 배포는 단순히 모델 파일을 서버로 전송하는 것 이상의 작업을 포함한다. 전체 추론 과정(Inference Process)이 일관되게 작동하고 애플리케이션의 요구사항을 충족할 수 있는 환경을 준비해야 한다.

배포 생명주기(Deployment Lifecycle)는 적절한 학습과 평가를 완료한 모델을 선택하고 준비하는 단계에서 시작된다. 개발자는 예측 성능(Predictive Performance), 일반화 능력(Generalization Ability), 계산 요구사항(Computational Requirements), 안정성(Stability) 및 대상 애플리케이션과의 호환성(Compatibility)을 검토해야 한다. 모델은 운영 환경에 적용하기 전에 사전에 정의된 품질 기준(Quality Criteria)을 충족해야 한다. 선택된 모델을 개발 과정과 연결하여 추적할 수 있도록 평가 결과, 모델 구성, 학습 정보 및 관련 실험 기록을 보존해야 한다.

모델 아티팩트(Model Artifacts)는 학습된 모델을 기존 개발 환경 외부에서 운영하는 데 필요한 파일과 구성을 의미한다. 이러한 아티팩트에는 일반적으로 모델 가중치(Model Weights), 아키텍처 정의(Architecture Definitions), 전처리 매개변수(Preprocessing Parameters), 특성 명세(Feature Specifications), 구성 파일(Configuration Files) 및 평가 결과(Evaluation Results)가 포함된다. 배포 패키지(Deployment Package)에는 일관된 추론을 수행하는 데 필요한 모든 구성 요소가 포함되어야 한다. 이러한 요소를 함께 보존하면 호환성 문제의 위험을 줄이고 운영 시스템이 개발 과정에서 확립된 것과 동일한 모델 동작을 유지하도록 보장할 수 있다.

모델 직렬화(Model Serialization)는 학습된 모델을 저장하고 개발 환경과 운영 환경 사이에서 전송할 수 있도록 하는 메커니즘을 제공한다. 전통적인 머신러닝 모델(Classical Machine Learning Model)은 joblib 또는 pickle과 같은 라이브러리를 사용하여 직렬화할 수 있으며, 딥러닝 모델(Deep Learning Model)은 프레임워크별 체크포인트 형식(Checkpoint Format)을 사용할 수 있다. ONNX와 같은 표준화된 교환 형식(Standardized Exchange Format)은 서로 다른 추론 프레임워크(Inference Framework) 간의 모델 이식성(Model Portability)을 지원할 수 있다. 배포하기 전에 개발자는 아티팩트의 무결성(Artifact Integrity), 소프트웨어 호환성(Software Compatibility), 모델 로딩 동작(Model Loading Behavior) 및 직렬화 절차의 보안성을 확인해야 한다.

전처리 일관성(Preprocessing Consistency)은 모델의 예측이 입력 데이터에 적용되는 변환 과정에 의존하기 때문에 매우 중요하다. 운영 환경에서 수집되는 데이터는 학습 과정에서 사용한 것과 동일한 특성 추출(Feature Extraction), 결측값 처리(Missing Value Handling), 범주형 데이터 인코딩(Categorical Encoding), 스케일링(Scaling) 및 차원 축소(Dimensionality Reduction) 절차를 거쳐야 한다. 이러한 변환 과정이 달라지면 모델은 통계적 특성이나 특성 구조가 서로 다른 입력을 받을 수 있다. 이러한 불일치는 예측 정확도를 낮추고 신뢰할 수 없는 운영 결과를 초래할 수 있다. 따라서 전처리 구성 요소는 모델과 함께 패키징하고 버전을 관리해야 한다.

배포 아키텍처(Deployment Architecture)는 대상 애플리케이션의 운영 요구사항에 따라 선택해야 한다. 일부 애플리케이션은 대량의 과거 데이터를 주기적으로 처리하는 반면, 다른 애플리케이션은 지속적으로 유입되는 데이터에 대해 즉각적인 응답을 요구한다. 컴퓨팅 용량(Computational Capacity), 데이터 규모(Data Volume), 응답 시간(Response Time), 가용성(Availability), 네트워크 연결성(Network Connectivity) 및 인프라 비용(Infrastructure Cost)은 모두 아키텍처 결정에 영향을 미친다. 적절한 배포 전략은 이러한 요구사항 사이의 균형을 유지하면서 향후 모델 업데이트와 시스템 확장을 위한 충분한 유연성을 확보해야 한다.

배치 추론(Batch Inference)은 일정한 간격으로 축적된 데이터를 처리하는 애플리케이션에 적합하다. 대규모 데이터셋을 수집하고 사전에 정의된 작업을 통해 처리하여 예측(Predictions), 분류(Classifications), 추천(Recommendations) 또는 분석 결과(Analytical Results)를 생성할 수 있다. 이 접근 방식은 고객 세분화(Customer Segmentation), 거래 분석(Transaction Analysis), 수요 예측(Demand Forecasting) 및 정기적인 위험 평가(Periodic Risk Assessment)에 일반적으로 사용된다. 배치 처리는 개별 관측값마다 즉각적인 응답을 요구하지 않기 때문에 컴퓨팅 자원을 효율적으로 활용할 수 있다. 그러나 처리 주기 사이에는 결과가 오래된 정보가 될 수 있다는 한계가 있다.

실시간 추론(Real-time Inference)은 새로운 데이터가 이용 가능해진 직후 예측이나 의사결정이 필요한 애플리케이션을 위해 설계된다. 유입되는 관측값은 지속적으로 처리되며, 모델은 정해진 응답 시간 내에 결과를 반환한다. 산업 모니터링(Industrial Monitoring), 사기 탐지(Fraud Detection), 자율 시스템(Autonomous Systems) 및 대화형 추천 서비스(Interactive Recommendation Services)는 실시간 추론이 필요한 애플리케이션의 사례이다. 이러한 시스템은 변화하는 작업 부하에서도 안정적인 성능을 유지하기 위해 지연 시간(Latency), 처리량(Throughput), 동시성(Concurrency), 하드웨어 활용률(Hardware Utilization) 및 장애 처리(Failure Handling)를 고려해야 한다.

애플리케이션 프로그래밍 인터페이스(Application Programming Interface, API)는 배포된 모델을 외부 애플리케이션 및 서비스와 통합하기 위한 표준화된 메커니즘을 제공한다. 모델은 구조화된 입력을 수신하고 예측 결과를 반환하는 네트워크 접근 가능 엔드포인트(Network-accessible Endpoint)를 통해 제공될 수 있다. REST API는 HTTP 메서드와 JSON과 같은 표준 데이터 형식을 기반으로 익숙한 통신 방식을 제공하기 때문에 널리 사용된다. API 기반 배포는 모델 추론을 애플리케이션 로직(Application Logic)으로부터 분리하여 서로 다른 시스템이 일관된 인터페이스를 통해 동일한 모델에 접근할 수 있도록 한다.

FastAPI 및 Flask와 같은 프레임워크(Framework)는 Python을 사용하여 모델 서빙 API(Model-serving API)를 구현하는 데 활용할 수 있다. 이러한 프레임워크는 요청 처리(Request Handling), 입력 검증(Input Validation), 응답 형식 지정(Response Formatting) 및 오류 관리(Error Management)를 지원한다. 배포 서비스는 요청을 모델에 전달하기 전에 입력 데이터 유형, 필수 필드, 수치 범위 및 특성 차원을 확인해야 한다. 구조화된 응답과 의미 있는 오류 메시지는 클라이언트 애플리케이션(Client Application)이 결과를 올바르게 해석하는 데 도움을 준다. 요청 로깅(Request Logging)은 운영상의 디버깅과 성능 분석을 위한 정보도 제공한다.

API 보안(API Security)은 모델 추론 서비스가 네트워크를 통해 접근 가능한 경우 반드시 고려해야 하는 중요한 요소이다. 인증(Authentication) 메커니즘은 사용자 또는 애플리케이션의 신원을 확인하며, 권한 부여(Authorization)는 해당 사용자가 접근하거나 수행할 수 있는 리소스와 작업을 결정한다. 암호화(Encryption)는 클라이언트와 서비스 사이에서 전송되는 정보를 보호하고, 요청 제한(Rate Limiting)은 과도하거나 악의적인 요청을 방지하는 데 도움을 준다. 민감한 입력 데이터와 예측 결과는 적용 가능한 개인정보 보호 요구사항(Privacy Requirements)에 따라 처리해야 한다. 보안 제어(Security Controls)는 서비스가 운영된 이후에 추가하는 것이 아니라 배포 아키텍처에 처음부터 통합해야 한다.

컨테이너화(Containerization)는 애플리케이션 코드, 학습된 모델, 종속성(Dependencies) 및 실행 환경 구성(Runtime Configurations)을 일관된 실행 환경으로 패키징하여 배포 이식성(Deployment Portability)을 향상시킨다. Docker는 개발 시스템, 로컬 서버 및 클라우드 인프라에서 실행할 수 있는 컨테이너를 생성하는 데 널리 사용된다. 컨테이너는 환경 간의 차이를 줄이고 모델 서빙 애플리케이션(Model-serving Application)의 배포 과정을 단순화한다. 또한 표준화된 배포 절차를 지원하여 머신러닝 서비스를 테스트하고 출시하며 유지관리하기 쉽게 만든다.

컨테이너 이미지(Container Image)는 크기, 보안, 종속성 관리 및 재현성을 고려하여 구축해야 한다. 불필요한 패키지와 개발 도구는 이미지 크기를 증가시키고 추가적인 보안 위험을 초래할 수 있다. 개발자는 관리되는 종속성 버전과 적절한 기본 이미지를 사용해야 하며, 이미지 계층(Image Layer)에 민감한 인증 정보(Sensitive Credentials)가 포함되지 않도록 해야 한다. 이미지 태그(Image Tag)와 변경 불가능한 다이제스트(Immutable Digest)는 운영 환경에서 사용되는 정확한 컨테이너 버전을 식별하는 데 도움을 준다. 이를 통해 배포 문제를 조사하고 필요한 경우 이전 애플리케이션 버전을 복원하기가 쉬워진다.

Kubernetes는 여러 컴퓨팅 노드(Computing Node)에 걸쳐 머신러닝 애플리케이션을 관리하기 위한 컨테이너 오케스트레이션(Container Orchestration) 기능을 제공한다. 컨테이너 스케줄링(Container Scheduling), 서비스 디스커버리(Service Discovery), 리소스 할당(Resource Allocation), 확장(Scaling) 및 애플리케이션 복구(Application Recovery)를 자동화할 수 있다. 모델 서빙 작업 부하가 증가하면 Kubernetes는 여러 애플리케이션 인스턴스(Application Instance)에 요청을 분산하고 리소스 사용률에 따라 실행 중인 컨테이너 수를 조정할 수 있다. 상태 확인(Health Check)과 재시작 메커니즘(Restart Mechanism)은 개별 컨테이너 또는 노드에서 장애가 발생하더라도 서비스 가용성을 유지하는 데 도움을 준다.

확장성(Scaling)은 운영 환경의 모델 서빙 시스템에서 중요한 요구사항이다. 제한된 테스트 작업 부하에서는 우수한 성능을 보이는 배포 시스템이라도 요청량이 증가하면 지연이나 장애를 경험할 수 있다. 수평 확장(Horizontal Scaling)은 추가적인 애플리케이션 인스턴스를 생성하는 방식이며, 수직 확장(Vertical Scaling)은 기존 인스턴스에 할당되는 컴퓨팅 자원을 증가시키는 방식이다. 적절한 확장 전략은 모델 복잡도, 요청 패턴, 하드웨어 가용성 및 인프라 비용에 따라 달라진다. 부하 테스트(Load Testing)는 운영 환경에 적용하기 전에 용량 한계를 파악하고 적절한 확장 구성을 결정하는 데 도움을 준다.

서버리스 배포(Serverless Deployment)는 지속적인 서버 인프라를 직접 관리하지 않고 머신러닝 추론 서비스를 운영할 수 있는 또 다른 접근 방식이다. 클라우드 플랫폼(Cloud Platform)은 유입되는 요청이나 사전에 정의된 이벤트에 반응하여 애플리케이션 함수를 실행한다. 작업 부하 요구사항에 따라 리소스를 자동으로 할당할 수 있으므로 인프라 관리 부담을 줄일 수 있다. 서버리스 아키텍처(Serverless Architecture)는 불규칙하거나 이벤트 중심적인 작업 부하에 유용하지만, 콜드 스타트 지연(Cold-start Latency), 실행 제한(Execution Limits), 메모리 제한(Memory Restrictions) 및 플랫폼별 종속성을 고려해야 한다.

엣지 배포(Edge Deployment)는 중앙 집중식 클라우드 인프라에 전적으로 의존하는 대신 데이터가 생성되는 위치와 가까운 곳에서 머신러닝 모델을 실행하는 방식이다. 이 접근 방식은 산업 자동화(Industrial Automation), 자율 로봇(Autonomous Robotics), 스마트 카메라(Smart Cameras) 및 분산 센서 시스템(Distributed Sensor Systems)에서 특히 유용하다. 로컬 추론(Local Inference)은 통신 지연을 줄이고 네트워크 대역폭 사용량을 감소시키며 지속적인 인터넷 연결에 대한 의존도를 낮출 수 있다. 엣지 배포는 메모리, 처리 용량, 에너지 소비 및 저장 공간과 관련된 하드웨어 제약 조건 내에서 작동해야 한다.

리소스가 제한된 장치에 모델을 배포할 때는 모델 최적화(Model Optimization)가 필요한 경우가 많다. 양자화(Quantization), 가지치기(Pruning), 지식 증류(Knowledge Distillation) 및 효율적인 아키텍처 설계(Efficient Architecture Design)와 같은 기법은 모델 크기와 계산 요구사항을 줄일 수 있다. 양자화는 모델 매개변수를 더 낮은 수치 정밀도로 표현하는 방식이며, 가지치기는 모델 동작에 상대적으로 적은 영향을 미치는 특정 매개변수나 연결을 제거하는 방식이다. 이러한 방법은 추론 효율성을 향상시킬 수 있지만, 배포하기 전에 정확도와 운영 안정성에 미치는 영향을 평가해야 한다.

모델 서빙(Model Serving)은 제어된 추론 인터페이스를 통해 학습된 모델을 애플리케이션에서 사용할 수 있도록 제공하는 과정이다. 모델 서빙 시스템은 모델 로딩, 유입 요청, 전처리, 추론 실행 및 결과 전달을 관리한다. 또한 요청 배칭(Request Batching), 동시성 관리(Concurrency Management), 모델 캐싱(Model Caching) 및 하드웨어 가속(Hardware Acceleration)을 지원할 수 있다. 서빙 인프라(Serving Infrastructure)를 모델 개발 과정과 분리하면 조직은 일관된 애플리케이션 인터페이스를 유지하면서 모델을 독립적으로 업데이트할 수 있다.

배포 전략(Deployment Strategy)은 새로운 모델 버전을 도입할 때 발생할 수 있는 위험에 따라 달라질 수 있다. 직접 교체(Direct Replacement) 전략은 배포가 완료된 후 새로운 모델을 모든 사용자에게 제공하는 방식이다. 반면 점진적인 접근 방식(Gradual Approach)은 운영 트래픽의 제한된 부분에만 변경 사항을 먼저 적용한다. 카나리 배포(Canary Deployment)와 블루-그린 배포(Blue-green Deployment)는 새로운 버전을 전체적으로 적용하기 전에 평가할 수 있도록 하여 운영 위험을 줄일 수 있다. 이러한 전략은 예상하지 못한 동작을 발견하고 필요한 경우 이전 버전을 복원하기 쉽게 만든다.

모델 버전 관리(Model Versioning)는 배포 생명주기 전반에 걸친 변경 사항을 관리하는 데 필수적이다. 운영 환경에 배포되는 각 모델에는 학습 데이터, 소스 코드, 구성, 아티팩트 및 평가 결과와 연결된 식별 가능한 버전이 있어야 한다. 버전 정보는 개발자가 특정 예측을 생성한 모델을 확인하고 서로 다른 릴리스의 동작을 비교하는 데 도움을 준다. 새로운 버전이 예상하지 못한 결과를 생성하는 경우 롤백 메커니즘(Rollback Mechanism)을 통해 문제를 조사하는 동안 시스템을 이전에 검증된 모델로 되돌릴 수 있다.

운영 모니터링(Production Monitoring)은 배포된 머신러닝 시스템의 신뢰성을 유지하는 데 필요하다. 모니터링은 인프라 동작과 모델 관련 성능을 모두 확인해야 한다. 중요한 운영 측정 항목에는 추론 지연 시간(Inference Latency), 처리량(Processing Throughput), 메모리 소비량(Memory Consumption), CPU 및 GPU 사용률(CPU and GPU Utilization), 요청 실패율(Request Failure Rate) 및 서비스 가용성(Service Availability)이 포함된다. 모델별 측정 항목에는 예측 분포(Prediction Distribution), 신뢰도 값(Confidence Value), 분류 빈도(Classification Frequency), 이상 점수(Anomaly Score) 및 출력 패턴의 변화가 포함될 수 있다. 지속적인 관찰은 문제가 사용자나 비즈니스 운영에 심각한 영향을 미치기 전에 이를 식별하는 데 도움을 준다.

데이터 드리프트(Data Drift)는 운영 환경에 유입되는 관측값의 통계적 특성이 학습에 사용된 데이터와 비교하여 변화하는 현상을 의미한다. 고객 행동, 환경 조건, 센서 특성 또는 운영 프로세스의 변화는 시간이 지남에 따라 특성 분포(Feature Distribution)를 변화시킬 수 있다. 이러한 변화는 기존에 학습된 패턴의 유효성을 낮추고 모델 성능에 부정적인 영향을 미칠 수 있다. 드리프트 탐지 메커니즘(Drift Detection Mechanism)은 유입되는 데이터와 과거의 기준 분포(Historical Reference Distribution)를 비교하고 추가 조사가 필요한 잠재적인 변화를 식별한다.

개념 드리프트(Concept Drift)는 모델이 예측해야 하는 입력 특성과 목표 결과(Target Outcome) 사이의 근본적인 관계가 변화하는 현상을 의미한다. 입력 데이터의 분포가 비교적 안정적으로 유지되더라도 특정 특성의 의미나 예측적 중요성은 달라질 수 있다. 예를 들어 외부 환경의 변화로 인해 고객 구매 패턴이나 장비 고장과 관련된 관계가 변화할 수 있다. 개념 드리프트를 탐지하려면 일반적으로 입력 분포 측정에만 의존하기보다는 예측 성능과 새롭게 확보되는 실제 결과 정보를 함께 검토해야 한다.

모델 유지관리(Model Maintenance) 및 재학습(Retraining) 절차는 변화하는 데이터 특성과 애플리케이션 요구사항에 대응할 수 있도록 수립해야 한다. 새롭게 수집된 관측값은 정기적인 재학습(Periodic Retraining), 증분 학습(Incremental Learning) 또는 전체적인 모델 재개발(Complete Model Redevelopment)에 활용할 수 있다. 업데이트된 모델은 기존 운영 버전을 교체하기 전에 적절한 검증과 독립적인 평가를 거쳐야 한다. 버전 관리, 배포 이력 및 롤백 기능은 변화하는 환경에 시스템이 적응할 수 있도록 지원하면서 운영 연속성(Operational Continuity)을 유지하는 데 도움을 준다.

보안(Security), 개인정보 보호(Privacy) 및 거버넌스(Governance)는 모델 배포 생명주기 전반에 통합되어야 한다. 학습된 모델, 운영 데이터셋 및 추론 서비스에 대한 접근은 인증, 권한 부여 및 암호화를 통해 보호해야 한다. 조직은 모델 문서(Model Documentation), 배포 기록(Deployment Records), 감사 로그(Audit Logs) 및 적절한 인간의 감독(Human Oversight)을 유지해야 한다. 이러한 관행은 책임성(Accountability), 규제 준수(Regulatory Compliance) 및 책임 있는 의사결정(Responsible Decision-making)을 지원하며, 특히 모델 출력이 금융, 산업, 의료 또는 기타 고영향 분야의 운영에 영향을 미치는 경우 더욱 중요하다.

신뢰할 수 있는 배포 아키텍처는 장애와 운영 복구(Operational Recovery)에도 대응할 수 있어야 한다. 인프라 중단, 네트워크 문제, 손상된 아티팩트, 리소스 고갈 및 예상하지 못한 입력 데이터는 추론 서비스가 정상적으로 작동하지 못하게 만들 수 있다. 오류 처리(Error Handling), 상태 확인, 자동 복구(Automated Recovery), 백업 절차(Backup Procedure) 및 사고 로깅(Incident Logging)은 이러한 장애의 영향을 줄이는 데 도움을 준다. 개발자는 모델이 유효한 결과를 생성할 수 없는 경우 서비스가 어떻게 대응할지 정의하고, 중요한 애플리케이션에 적절한 대체 메커니즘(Fallback Mechanism)이 마련되어 있는지 확인해야 한다.

성능 최적화(Performance Optimization)는 모델 계산 자체만이 아니라 전체 추론 파이프라인(Inference Pipeline)을 고려해야 한다. 데이터 전송(Data Transfer), 입력 검증, 전처리, 모델 로딩, 후처리(Postprocessing) 및 네트워크 통신(Network Communication)은 모두 응답 시간에 영향을 미칠 수 있다. 각 단계의 프로파일링(Profiling)은 병목 현상(Bottleneck)을 식별하고 최적화 작업이 가장 효과적인 영역을 결정하는 데 도움을 준다. 요청 배칭, 비동기 처리(Asynchronous Processing), 캐싱(Caching), 하드웨어 가속 및 효율적인 데이터 직렬화(Data Serialization)와 같은 기법은 전체 서빙 성능을 향상시킬 수 있다.

배포와 MLOps(Machine Learning Operations)의 통합은 모델 개발, 출시, 운영 및 개선을 연결하는 지속적인 프로세스를 구축한다. 학습 파이프라인(Training Pipeline)은 버전이 관리되는 모델을 생성하고, 실험 추적(Experiment Tracking)은 개발 기록을 보존하며, 배포 워크플로(Deployment Workflow)는 검증된 모델을 운영 애플리케이션에서 사용할 수 있도록 제공한다. 이후 모니터링 시스템은 추가적인 평가와 재학습에 활용할 수 있는 운영 정보를 수집한다. 이러한 통합은 수작업 개입을 줄이고 머신러닝 시스템의 전체 운영 생명주기를 일관된 방식으로 관리할 수 있는 기반을 마련한다.

궁극적으로 모델 배포는 학습된 머신러닝 모델을 실제 애플리케이션을 지원할 수 있는 실용적인 기능으로 전환한다. 성공적인 배포를 위해서는 모델 아티팩트, 전처리 일관성, 서빙 인터페이스, 인프라, 보안, 확장성, 모니터링 및 유지관리를 통합적으로 관리해야 한다. 배치 추론, 실시간 서비스, API 기반 통합, 컨테이너화, Kubernetes, 서버리스 컴퓨팅(Serverless Computing) 및 엣지 배포는 다양한 운영 요구사항을 충족하기 위한 여러 가지 접근 방식을 제공한다. 적절한 배포 전략을 지속적인 검증 및 통제된 모델 업데이트와 결합하면 조직은 실제 환경의 변화 속에서도 유용성을 유지하는 신뢰성 있고 확장 가능하며 유지관리하기 쉬운 머신러닝 시스템을 구축할 수 있다.

## 02.01 Deployment Strategies

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

배포 전략(Deployment Strategies)은 학습된 머신러닝 모델(Machine Learning Model)을 운영 환경(Production Environment)에 도입하고, 사용자에게 제공하며, 시간이 지남에 따라 업데이트하는 방법을 정의한다. 적절한 배포 전략을 선택하는 것은 시스템 신뢰성(System Reliability), 애플리케이션 가용성(Application Availability), 예측 성능(Prediction Performance), 운영 비용(Operational Cost) 및 모델 변경과 관련된 위험에 영향을 미친다. 따라서 배포 전략은 모델의 기술적 특성뿐만 아니라 비즈니스 요구사항(Business Requirements), 인프라 역량(Infrastructure Capabilities), 사용자 기대치(User Expectations) 및 잘못된 예측이 초래할 수 있는 결과까지 고려해야 한다. 궁극적인 목표는 기존 서비스를 중단하지 않으면서 모델의 기능을 안전하고 통제된 방식으로 제공하는 것이다.

운영 배포 전략(Production Deployment Strategy)은 새로운 모델 버전이 기존 모델을 대체하거나, 기존 모델과 함께 작동하거나, 기존 모델을 보완하는 방식을 결정한다. 애플리케이션마다 서비스 중단 허용 범위(Downtime Tolerance), 예측 지연 시간(Prediction Latency), 계산 요구사항(Computational Requirements) 및 운영 위험(Operational Risks)이 다르기 때문에 서로 다른 접근 방식이 필요하다. 예를 들어 내부 분석 애플리케이션(Internal Analytical Application)은 예정된 유지관리 시간을 허용할 수 있지만, 금융 거래 시스템(Financial Transaction System)은 중단 없는 가용성을 요구할 수 있다. 이러한 차이를 이해하면 개발팀은 적절한 배포 방식을 선택하고 모델 서비스의 검증, 출시, 모니터링 및 복구 절차를 수립할 수 있다.

가장 단순한 배포 접근 방식은 직접 배포(Direct Deployment)로, 새롭게 검증된 모델이 이전에 배포된 버전을 대체한다. 배포 과정이 완료되면 별도의 운영 환경에서 이전 버전을 유지하지 않고 모든 유입 요청을 새로운 모델이 처리한다. 이 방식은 비교적 구현이 간단하며, 보다 복잡한 배포 방식보다 적은 인프라 자원을 필요로 한다. 그러나 예상하지 못한 모델 동작이 발생하면 모든 사용자에게 즉시 영향을 미칠 수 있으므로 운영 위험이 존재한다. 따라서 직접 배포는 모델이 충분한 테스트를 거쳤으며, 애플리케이션이 일시적인 서비스 중단이나 신속한 롤백(Rollback)을 허용할 수 있는 경우에 더욱 적합하다.

롤링 배포(Rolling Deployment)는 기존 애플리케이션 인스턴스(Application Instance)를 단계적으로 교체하여 새로운 모델 버전을 점진적으로 도입하는 전략이다. 모든 실행 인스턴스를 동시에 업데이트하는 대신 배포 시스템이 제한된 수의 인스턴스를 먼저 업데이트하고, 나머지 인스턴스는 계속해서 요청을 처리한다. 이러한 접근 방식은 모델 업데이트 과정에서 서비스 가용성을 유지하고 전체 서비스의 중단 필요성을 줄이는 데 도움을 준다. 그러나 전환이 진행되는 동안 서로 다른 모델 버전이 동시에 작동할 수 있다. 개발자는 이러한 버전들이 공유 애플리케이션 인터페이스(Shared Application Interface), 데이터 형식(Data Format) 및 하위 서비스(Downstream Service)와 호환되는지 확인해야 한다.

블루-그린 배포(Blue-green Deployment)는 일반적으로 블루(Blue)와 그린(Green)이라고 부르는 두 개의 독립적인 운영 환경을 유지하는 전략이다. 한 환경은 현재 운영 작업 부하(Production Workload)를 처리하고, 다른 환경은 새로운 모델 버전과 관련 애플리케이션 구성 요소를 준비하는 데 사용된다. 새로운 환경은 유입 트래픽을 전환하기 전에 독립적으로 테스트할 수 있다. 업데이트된 모델이 정상적으로 작동하면 트래픽을 새로운 환경으로 이전한다. 예상하지 못한 문제가 발생하면 이전 환경으로 트래픽을 다시 전환할 수 있다. 이 방식은 비교적 빠른 롤백 메커니즘을 제공하지만 추가적인 인프라 자원이 필요하다.

카나리 배포(Canary Deployment)는 새로운 모델 버전을 전체 사용자에게 제공하기 전에 운영 트래픽의 일부에만 적용하는 전략이다. 기존 모델은 대부분의 요청을 계속 처리하고, 새로운 모델은 제한된 비율의 유입 요청만 처리한다. 개발자는 예측 품질(Prediction Quality), 응답 지연 시간(Response Latency), 오류율(Error Rate), 리소스 사용률(Resource Utilization) 및 애플리케이션 동작을 모니터링하여 새로운 버전이 예상대로 작동하는지 판단한다. 결과가 사전에 정의된 승인 기준(Acceptance Criteria)을 충족하면 새로운 모델에 할당되는 트래픽 비율을 점진적으로 높일 수 있다. 반대로 문제가 발견되면 트래픽을 기존 버전으로 다시 전환할 수 있다.

카나리 배포는 모델의 동작이 개발 및 테스트 환경과 실제 운영 환경에서 상당히 달라질 수 있는 경우에 특히 유용하다. 실제 운영 데이터에는 통제된 실험에서는 재현하기 어려운 예상하지 못한 패턴, 특이한 입력 조합 및 운영 조건이 포함될 수 있다. 새로운 모델을 제한된 양의 실제 트래픽에 노출하면 많은 사용자에게 영향을 미치기 전에 문제를 식별할 수 있다. 그러나 이 전략을 효과적으로 활용하려면 신뢰할 수 있는 모니터링, 트래픽 관리 및 명확한 평가 기준이 필요하다. 이러한 기능이 없다면 단순히 점진적으로 모델을 노출하는 것만으로는 안전한 배포를 보장할 수 없다.

섀도 배포(Shadow Deployment)는 새로운 모델이 실제 애플리케이션의 의사결정에 영향을 미치지 않도록 하면서 평가하는 또 다른 방법을 제공한다. 이 방식에서는 운영 요청을 새로운 모델에 복사하여 전달하지만, 기존 모델이 계속해서 공식적인 응답을 생성한다. 이후 두 모델의 예측 결과를 비교하여 출력 차이, 지연 시간, 리소스 소비량 및 운영 동작을 분석할 수 있다. 새로운 모델은 사용자에게 제공되는 의사결정을 통제하지 않고 병렬로 작동하므로, 검증되지 않은 모델을 중요한 업무 흐름에 도입할 때 발생하는 위험을 줄일 수 있다.

섀도 배포는 잘못된 예측이 재정적, 운영적 또는 안전상의 중대한 결과를 초래할 수 있는 애플리케이션에서 특히 유용하다. 기존의 의사결정 프로세스를 유지하면서 새로운 모델이 실제 운영 작업 부하에서 어떻게 작동하는지 관찰할 수 있기 때문이다. 예를 들어 사기 탐지 시스템(Fraud Detection System)은 기존 모델이 추가 조사가 필요한 거래를 계속 결정하는 동안, 새로운 탐지 모델을 사용하여 실시간 거래 데이터를 평가할 수 있다. 이렇게 얻은 비교 결과는 새로운 모델이 더 광범위한 운영 환경에 배포될 준비가 되었는지 판단하는 근거를 제공한다.

A/B 테스트(A/B Testing)는 서로 다른 사용자 그룹이나 요청에 두 개 이상의 모델 버전을 적용하여 비교하는 배포 및 평가 전략이다. 한 그룹에는 기존 모델의 예측 결과를 제공하고, 다른 그룹에는 업데이트된 모델의 예측 결과를 제공한다. 이후 사전에 정의된 기술적 및 비즈니스 측정 지표(Business Metrics)를 사용하여 결과를 비교할 수 있다. 이러한 측정 항목에는 예측 정확도(Prediction Accuracy), 전환율(Conversion Rate), 고객 참여도(Customer Engagement), 추천 효과(Recommendation Effectiveness), 응답 시간(Response Time) 및 사용자 만족도(User Satisfaction)가 포함될 수 있다. A/B 테스트는 실제 애플리케이션 사용 환경에서 모델 개선이 측정 가능한 이점을 제공하는지 판단하는 데 도움을 준다.

순수한 기술적 성능 평가와 달리 A/B 테스트는 모델 예측이 실제 애플리케이션에 미치는 영향까지 고려한다. 오프라인 정확도(Offline Accuracy)가 향상된 추천 모델이라고 해서 반드시 고객 참여도나 비즈니스 성과가 개선되는 것은 아니다. 마찬가지로 분류 모델(Classification Model)이 전체 평가 점수를 향상시키더라도 특정 사용자 그룹에 대해서는 유용성이 감소할 수 있다. 실험적 비교는 이러한 차이를 파악하는 데 도움을 준다. 그러나 A/B 테스트를 수행하려면 적절한 실험 설계(Experimental Design), 충분한 표본 크기(Sample Size), 통제된 트래픽 할당(Traffic Allocation) 및 결과에 영향을 미칠 수 있는 외부 요인에 대한 고려가 필요하다.

트래픽 분할(Traffic Splitting)은 여러 점진적 배포 전략에서 사용되는 기본적인 메커니즘이다. 이 기능은 유입 요청을 서로 다른 모델 버전에 어떻게 분배할 것인지 결정한다. 트래픽은 고정된 비율, 사용자 그룹, 지리적 지역, 요청 특성 또는 기타 사전에 정의된 조건에 따라 분할할 수 있다. 예를 들어 새로운 모델이 초기에는 소량의 요청만 처리하고 기존 모델이 나머지 트래픽을 처리하도록 구성할 수 있다. 이후 관찰된 성능과 사전에 정의된 출시 조건에 따라 할당 비율을 조정할 수 있다. 평가 결과를 정확하게 해석하려면 일관된 요청 라우팅(Request Routing)이 중요하다.

모델 배포 전략은 모델 버전과 해당 모델을 사용하는 애플리케이션 간의 호환성도 고려해야 한다. 서로 다른 버전은 입력 특성(Input Feature), 전처리 절차(Preprocessing Procedure), 출력 구조(Output Structure) 또는 예측 형식(Prediction Format)이 다를 수 있다. 업데이트된 모델이 호환되지 않는 변경 사항을 도입하면 모델 자체가 정상적으로 작동하더라도 기존 애플리케이션에 장애가 발생할 수 있다. 따라서 개발자는 안정적인 인터페이스를 구축하고 가능한 경우 하위 호환성(Backward Compatibility)을 유지해야 한다. 모델 버전 관리(Model Versioning)와 명시적인 인터페이스 정의(Interface Definition)는 점진적인 전환 과정에서도 애플리케이션 구성 요소가 정상적으로 작동하도록 지원한다.

배포 검증(Deployment Validation)은 모델이 운영 환경에 도입되기 전과 이후에 모두 수행해야 한다. 배포 전 검증(Pre-deployment Validation)은 모델이 예측 성능, 데이터 호환성(Data Compatibility), 보안(Security), 계산 효율성(Computational Efficiency) 및 운영 안정성(Operational Stability)에 관한 사전 정의된 요구사항을 충족하는지 확인한다. 배포 후 검증(Post-deployment Validation)은 실제 운영 조건에서 모델이 이러한 요구사항을 계속 충족하는지 평가한다. 이러한 구분은 중요하다. 통제된 환경에서 우수한 성능을 보인 모델이라도 실제 배포 이후에는 서로 다른 데이터 분포, 요청 패턴 및 인프라 제약에 직면할 수 있기 때문이다.

자동화 테스트(Automated Testing)와 지속적 통합(Continuous Integration, CI)은 일관된 배포 절차를 지원한다. 자동화된 파이프라인(Automated Pipeline)은 모델 아티팩트(Model Artifact)를 검증하고, 단위 테스트(Unit Test)를 실행하며, 입력 및 출력 스키마(Input and Output Schema)를 확인하고, 예측 성능을 평가하며, 애플리케이션 호환성을 검사할 수 있다. 지속적 통합은 소스 코드, 종속성(Dependencies), 구성 또는 모델 관련 구성 요소의 변경으로 발생하는 문제를 식별하는 데 도움을 준다. 이후 지속적 배포(Continuous Deployment, CD)는 검증된 업데이트를 사전에 정의된 워크플로(Workflow)에 따라 출시할 수 있다. 이러한 메커니즘은 반복적인 수작업을 줄이고 조직이 여러 모델과 환경에서 일관된 출시 기준을 유지하도록 지원한다.

인프라 요구사항(Infrastructure Requirements) 역시 배포 전략의 선택에 영향을 미친다. 블루-그린 배포와 섀도 배포는 여러 모델 환경이 동시에 작동할 수 있으므로 추가적인 컴퓨팅 자원이 필요할 수 있다. 카나리 배포에는 트래픽 라우팅과 모니터링 기능이 필요하며, 롤링 배포에는 애플리케이션 인스턴스 간의 조정이 필요하다. 여러 모델을 병렬로 실행하는 데 따른 계산 비용은 GPU 자원이 필요한 대규모 모델에서 특히 클 수 있다. 따라서 조직은 배포 안정성과 인프라 용량, 리소스 활용률(Resource Utilization) 및 운영 비용 사이에서 적절한 균형을 유지해야 한다.

모델 롤백(Model Rollback)은 신뢰할 수 있는 배포 전략의 필수 구성 요소이다. 광범위한 테스트를 수행한 이후에도 새롭게 배포된 모델은 예상하지 못한 예측을 생성하거나, 성능 저하를 경험하거나, 호환성 문제를 일으킬 수 있다. 롤백 절차를 통해 운영 시스템을 이전에 검증된 모델 버전으로 되돌릴 수 있다. 효과적인 롤백을 위해서는 이전 모델 아티팩트, 구성, 전처리 구성 요소 및 배포 정보를 보존해야 한다. 또한 이전 버전이 현재 애플리케이션 및 데이터 인터페이스와 호환되는지도 확인해야 한다.

롤백 결정은 사전에 정의된 운영 및 모델 성능 조건을 기반으로 이루어져야 한다. 예측 오류, 추론 지연 시간(Inference Latency), 애플리케이션 장애 또는 예상하지 못한 출력 분포(Output Distribution)가 크게 증가하면 배포를 되돌려야 한다는 신호일 수 있다. 자동화된 모니터링은 이러한 조건을 감지하고 필요한 경우 사전에 정의된 복구 절차를 실행할 수 있다. 그러나 일시적인 변동이나 특이한 작업 부하가 잘못된 신호를 발생시킬 수 있으므로 자동 롤백은 신중하게 설계해야 한다. 중요한 애플리케이션에서는 배포를 되돌리기 전에 추가적인 사람의 검토(Human Review)가 필요할 수 있다.

배포 전략은 모델 모니터링(Model Monitoring)과 밀접하게 연결되어 있다. 모델이 출시된 이후에도 지속적으로 동작을 평가해야 하기 때문이다. 인프라 모니터링(Infrastructure Monitoring)은 리소스 사용률, 서비스 가용성, 요청 처리량(Request Throughput) 및 응답 지연 시간을 확인한다. 모델 모니터링은 예측 분포(Prediction Distribution), 신뢰도 값(Confidence Value), 출력 안정성(Output Stability) 및 예측 성능의 변화를 분석한다. 데이터 드리프트(Data Drift)와 개념 드리프트(Concept Drift) 역시 배포된 모델의 효과에 영향을 미칠 수 있다. 이러한 측정 결과는 모델을 운영 환경에 계속 유지할지, 추가로 최적화할지, 아니면 업데이트된 버전으로 교체할지 판단하는 근거를 제공한다.

배포 전략의 선택은 대상 애플리케이션의 운영상 중요성과 위험 수준을 반영해야 한다. 중요도가 낮은 애플리케이션은 일시적인 문제의 예상 영향이 제한적인 경우 직접 배포 또는 롤링 배포를 사용할 수 있다. 높은 가용성이 필요한 애플리케이션은 블루-그린 배포 또는 신중하게 관리되는 롤링 업데이트(Rolling Update)를 활용할 수 있다. 모델 동작의 불확실성이 높은 시스템은 더 광범위한 변경을 적용하기 전에 운영 환경의 데이터를 수집하기 위해 카나리 배포 또는 섀도 배포를 사용할 수 있다. 가장 적절한 접근 방식은 운영 위험, 사용 가능한 인프라, 검증 요구사항 및 여러 모델 버전을 유지하는 데 필요한 비용 사이의 관계에 따라 결정된다.

MLOps(Machine Learning Operations) 환경에서 배포 전략은 실험 추적(Experiment Tracking), 모델 레지스트리(Model Registry), 자동화된 검증, 모니터링 및 지속적 학습 워크플로(Continuous Learning Workflow)와 통합되어야 한다. 모델 레지스트리는 식별 가능한 모델 버전과 관련 메타데이터(Metadata)를 관리하며, 실험 추적은 학습 구성과 평가 결과에 대한 기록을 보존한다. 자동화된 배포 파이프라인은 이러한 기록을 활용하여 승인된 모델을 식별하고 운영 애플리케이션에 배포한다. 이후 모니터링 시스템은 후속 모델 평가, 재학습 및 통제된 교체에 활용할 수 있는 운영 정보를 수집한다.

배포 프로세스는 모델 생명주기(Model Lifecycle) 전반에 걸쳐 재현성(Reproducibility)과 추적 가능성(Traceability)도 유지해야 한다. 각 출시 버전은 특정 모델 아티팩트, 소스 코드 버전, 종속성 구성, 전처리 정의 및 배포 구성과 연결되어야 한다. 이러한 기록을 유지하면 예상하지 못한 동작을 조사하고 특정 운영 결과를 생성한 정확한 구성 요소를 식별할 수 있다. 재현성은 조직이 모델의 개발, 검증, 승인 및 운영 시스템 도입 과정을 입증해야 하는 규제 대상 애플리케이션(Regulated Application)이나 고영향 애플리케이션(High-impact Application)에서 특히 중요하다.

보안(Security)과 거버넌스(Governance) 요구사항은 배포 전략 설계에 통합되어야 한다. 모델 아티팩트, 운영 데이터, 추론 엔드포인트(Inference Endpoint) 및 배포 인증 정보(Deployment Credentials)는 적절한 접근 제어(Access Control)와 암호화(Encryption)를 통해 보호해야 한다. 배포 파이프라인은 민감한 정보의 노출을 방지하고 중요한 변경 사항에 대한 감사 기록(Audit Record)을 유지해야 한다. 또한 조직은 승인 책임을 명확히 정의하고 중요한 비즈니스 또는 인간의 의사결정에 영향을 미치는 모델을 검토하기 위한 절차를 수립해야 한다. 이러한 통제는 배포 프로세스가 안전하고 책임 있으며 조직의 정책에 부합하도록 유지하는 데 도움을 준다.

궁극적으로 배포 전략은 머신러닝 모델을 운영 환경에 도입하는 과정에서 기술적 복잡성과 운영 위험을 관리하기 위한 체계적인 방법을 제공한다. 직접 배포(Direct Deployment), 롤링 배포(Rolling Deployment), 블루-그린 배포(Blue-green Deployment), 카나리 배포(Canary Deployment), 섀도 배포(Shadow Deployment) 및 A/B 테스트(A/B Testing)는 서로 다른 수준의 환경 분리, 점진적 노출 및 평가 기능을 제공한다. 이러한 전략의 효과는 적절한 검증, 트래픽 관리, 모니터링, 버전 관리 및 롤백 절차에 따라 달라진다. 조직은 애플리케이션 요구사항에 적합한 전략을 선택하고 이를 자동화된 MLOps 워크플로와 통합함으로써 모델 개선 사항을 더욱 안전하게 출시하고, 서비스 신뢰성을 유지하며, 실제 환경의 변화에 맞춰 머신러닝 시스템을 지속적으로 개선할 수 있다.

## 02.02 REST API Deployment [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

배치 추론(Batch Inference)은 학습이 완료된 머신러닝 모델(Trained Machine Learning Model)이 개별 관측값에 대해 즉각적으로 예측을 생성하는 대신, 일정한 간격으로 누적된 데이터 집합을 처리하는 머신러닝 배포 방식(Machine Learning Deployment Approach)이다. 개별 요청에 지속적으로 응답하는 대신, 데이터베이스(Database), 파일(File), 데이터 웨어하우스(Data Warehouse) 또는 기타 데이터 소스(Data Source)에서 레코드(Record)를 수집하고, 사전에 정의된 처리 작업(Processing Job)을 통해 모델에 입력한다. 이러한 방식은 예측 결과가 주기적으로 필요하고 즉각적인 응답이 반드시 요구되지 않는 애플리케이션(Application)에 특히 적합하다.

배치 추론(Batch Inference)의 주요 목적은 체계적이고 반복 가능한 처리 작업(Processing Operation)을 통해 대량의 데이터에 대한 예측을 효율적으로 생성하는 것이다. 배치 작업(Batch Job)은 모든 관측값에 대해 개별적으로 모델과 상호작용할 필요 없이 수천 개 또는 수백만 개의 레코드를 처리할 수 있다. 데이터 수집(Data Collection)과 예측 생성(Prediction Generation)을 분리함으로써 조직은 적절한 운영 시간에 많은 컴퓨팅 자원(Computing Resource)이 필요한 작업을 예약할 수 있다. 또한 이러한 구성은 추론 작업(Inference Task)을 기존의 데이터 처리 및 비즈니스 워크플로(Business Workflow)와 쉽게 연계할 수 있도록 한다.

배치 추론(Batch Inference)은 일반적으로 과거 정보(Historical Information) 또는 주기적으로 수집되는 데이터를 분석하는 애플리케이션에 활용된다. 고객 세분화 시스템(Customer Segmentation System)은 누적된 구매 기록(Purchasing Record)을 처리하여 유사한 행동 특성을 가진 고객 그룹을 식별할 수 있다. 수요 예측 애플리케이션(Demand Forecasting Application)은 과거 판매 정보를 분석하여 향후 기간의 수요를 예측할 수 있으며, 금융 기관(Financial Institution)은 거래 기록(Transaction Record)이나 고객 데이터를 주기적으로 평가하여 잠재적인 위험을 추정할 수 있다. 산업 조직(Industrial Organization) 역시 수집된 센서 측정값(Sensor Measurement)을 배치 추론에 적용하여 비정상적인 운영 패턴을 식별하거나 장비 유지보수 요구 사항을 예측할 수 있다.

일반적인 배치 추론 프로세스(Batch Inference Process)는 지정된 저장 시스템(Storage System)에서 입력 데이터를 수집하는 것으로 시작된다. 수집된 레코드는 학습된 모델(Trained Model)이 요구하는 특징 구조(Feature Structure)에 맞도록 구성된다. 추론을 실행하기 전에 시스템은 데이터 검증(Data Validation)을 수행하여 누락된 필드(Missing Field), 유효하지 않은 값(Invalid Value), 중복 레코드(Duplicate Record), 호환되지 않는 데이터 유형(Data Type) 등을 식별한다. 이러한 검증 과정은 예상하지 못한 입력 조건이 예측 품질에 영향을 미치는 것을 방지하는 데 도움이 된다. 데이터 집합이 필요한 조건을 충족하면 모델 실행 단계(Model Execution Stage)에 사용할 수 있도록 준비된다.

데이터 전처리(Data Preprocessing)는 배치 추론에서 특히 중요하다. 실제 운영 환경의 관측 데이터(Production Observation)는 모델 학습(Model Training)에 사용된 것과 동일한 변환 절차(Transformation Procedure)를 따라야 하기 때문이다. 결측값 처리(Missing Value Handling), 범주형 인코딩(Categorical Encoding), 수치형 데이터 스케일링(Numerical Scaling), 특징 추출(Feature Extraction), 차원 축소(Dimensionality Reduction)와 같은 작업은 일관되게 적용되어야 한다. 전처리 매개변수(Preprocessing Parameter)나 특징 정의(Feature Definition)가 학습 단계에서 사용된 내용과 달라지면 모델은 입력 레코드를 잘못 해석하고 신뢰할 수 없는 예측 결과를 생성할 수 있다. 따라서 전처리 구성 요소(Preprocessing Component)는 학습된 모델과 함께 관리하고 버전 관리(Versioning)해야 한다.

전처리 이후 준비된 데이터 집합은 필요한 경우 관리하기 쉬운 크기의 배치(Batch)로 분할된다. 전체 데이터 집합을 한 번의 작업으로 처리하면 지나치게 많은 메모리(Memory)나 컴퓨팅 자원(Computing Resource)이 필요할 수 있다. 특히 레코드에 대규모 특징 벡터(Feature Vector)나 복잡한 입력 구조(Input Structure)가 포함된 경우 이러한 문제가 발생할 가능성이 높다. 데이터 집합을 더 작은 그룹으로 나누면 추론 프로세스가 메모리 사용량을 제어하고 예측 가능한 자원 활용 수준을 유지할 수 있다. 적절한 배치 크기(Batch Size)는 모델의 복잡성, 사용 가능한 하드웨어, 입력 차원(Input Dimension), 처리할 데이터의 양에 따라 결정된다.

모델 실행 단계(Model Execution Stage)에서는 각 배치가 학습된 모델에 전달되어 예측 결과를 생성한다. 애플리케이션의 목적에 따라 출력에는 수치 추정값(Numerical Estimate), 분류 레이블(Classification Label), 확률 점수(Probability Score), 추천 결과(Recommendation), 이상 점수(Anomaly Score) 또는 기타 예측 결과가 포함될 수 있다. 추론 프로세스는 일반적으로 추가적인 매개변수 최적화(Parameter Optimization)를 수행하지 않고 학습 과정에서 확정된 모델 매개변수(Model Parameter)를 사용한다. 이러한 분리는 실제 운영 시스템이 이전에 검증된 모델을 기반으로 모든 레코드에 대해 일관된 추론을 수행하도록 한다.

예측 결과(Prediction Result)는 일반적으로 데이터베이스(Database), 데이터 웨어하우스(Data Warehouse), 객체 스토리지(Object Storage) 또는 구조화된 출력 파일(Structured Output File)에 저장되어 후속 작업에 활용된다. 출력 레코드(Output Record)에는 각 예측 결과를 해당 입력 관측값과 연결할 수 있는 식별자(Identifier)가 유지되어야 한다. 또한 모델 버전(Model Version), 처리 시각(Processing Timestamp), 실행 식별자(Execution Identifier), 관련 신뢰도 정보(Confidence Information) 등의 메타데이터(Metadata)를 기록할 수 있다. 이러한 정보를 유지하면 추적 가능성(Traceability)이 향상되며, 후속 애플리케이션은 특정 예측 결과가 언제 어떤 방식으로 생성되었는지 확인할 수 있다.

스케줄링(Scheduling)은 배치 추론 시스템(Batch Inference System)의 핵심적인 특성이다. 처리 작업은 매시간, 매일, 매주, 매월 또는 특정 비즈니스 이벤트(Business Event)와 운영 요구 사항에 따라 실행되도록 예약할 수 있다. 예를 들어 소매 기업(Retail Organization)은 하루 동안의 판매 기록이 수집된 후 매일 저녁 수요 예측(Demand Forecasting)을 수행할 수 있으며, 금융 기관은 새롭게 누적된 계좌 정보를 활용하여 정기적인 위험 평가(Risk Assessment)를 수행할 수 있다. 스케줄링을 적용하면 지속적인 수동 개입 없이 추론 작업을 자동으로 일관되게 실행할 수 있다.

워크플로 오케스트레이션 도구(Workflow Orchestration Tool)는 데이터 추출(Data Extraction), 전처리(Preprocessing), 모델 실행(Model Execution), 출력 저장(Output Storage), 알림(Notification) 등 배치 추론의 여러 단계를 조정할 수 있다. 이러한 도구는 처리 작업 간의 종속성(Dependency)을 관리하고 후속 작업을 시작할 수 있는 시점을 결정한다. 전처리 작업이 실패하면 오케스트레이션 시스템(Orchestration System)은 불완전한 데이터를 사용하여 모델 실행 단계가 진행되는 것을 방지할 수 있다. 자동 스케줄링(Automated Scheduling), 실행 추적(Execution Tracking), 종속성 관리는 운영 일관성을 높이고 복잡한 추론 파이프라인(Inference Pipeline)을 더욱 쉽게 유지보수할 수 있도록 한다.

배치 추론(Batch Inference)은 컴퓨팅 효율성(Computational Efficiency)과 자원 관리(Resource Management) 측면에서 여러 장점을 제공한다. 예측 결과가 예약된 작업을 통해 생성되므로 충분한 컴퓨팅 자원을 확보할 수 있는 시간에 처리를 수행할 수 있다. 여러 레코드를 동일한 실행 환경(Execution Environment)에서 처리하면 개별 추론 요청을 반복적으로 시작하는 데 필요한 오버헤드(Overhead)를 줄일 수 있다. 또한 조직은 처리량이 많은 작업을 수행하는 동안 일시적으로 더 많은 컴퓨팅 자원을 할당하고 작업이 완료된 후 해당 자원을 해제할 수 있다. 이러한 유연성은 처리 요구 사항과 인프라 비용(Infrastructure Cost)의 균형을 유지하는 데 도움이 된다.

그러나 배치 추론(Batch Inference)은 데이터 수집(Data Collection) 시점과 예측 결과를 사용할 수 있는 시점 사이에 지연이 발생한다는 한계가 있다. 레코드가 사전에 정의된 간격으로 처리되기 때문에 새롭게 생성된 정보는 다음 예약 작업이 실행될 때까지 처리되지 않을 수 있다. 따라서 최신 정보를 기반으로 즉각적인 의사결정이 필요한 애플리케이션에는 배치 추론이 적합하지 않을 수 있다. 허용 가능한 처리 지연(Processing Delay)은 비즈니스 목표, 데이터 최신성 요구 사항(Data Freshness Requirement), 그리고 최신 정보가 반영되지 않은 예측 결과를 사용하는 데 따른 운영상의 영향에 따라 달라진다.

배치 추론(Batch Inference)과 실시간 추론(Real-Time Inference)의 차이는 주로 예측 결과가 생성되고 전달되는 시점과 관련이 있다. 배치 추론은 누적된 레코드를 예약된 작업을 통해 처리하는 반면, 실시간 추론은 데이터가 도착하는 즉시 개별 관측값이나 소규모 요청을 처리한다. 배치 처리는 일반적으로 대규모 데이터 집합의 효율적인 처리와 예측 가능한 자원 활용을 우선시한다. 실시간 처리는 응답 지연 시간(Response Latency), 지속적인 가용성(Continuous Availability), 요청 처리 능력(Request Handling)에 더 큰 비중을 둔다. 일부 조직은 두 가지 방식을 결합하여 주기적인 분석에는 배치 추론을 사용하고, 시간에 민감한 애플리케이션 기능에는 실시간 추론을 활용한다.

배치 추론 시스템(Batch Inference System)을 설계할 때는 데이터 양과 모델 복잡성이 증가할 가능성을 고려하여 확장성(Scalability)을 확보해야 한다. 소규모 데이터 집합에서는 충분한 성능을 보이는 처리 파이프라인도 레코드 수가 크게 증가하면 비효율적으로 작동할 수 있다. 수평적 확장(Horizontal Scaling)은 여러 작업자(Worker)나 컴퓨팅 노드(Computing Node)에 배치를 분산하여 처리하는 방식이며, 수직적 확장(Vertical Scaling)은 개별 시스템에 할당되는 메모리와 처리 능력을 증가시키는 방식이다. 분산 처리 프레임워크(Distributed Processing Framework)는 작업을 병렬 처리 태스크(Parallel Processing Task)로 분할하고 실행을 조정함으로써 대규모 추론을 추가적으로 지원할 수 있다.

성능 최적화(Performance Optimization)는 모델 연산 자체에만 집중하기보다 전체 배치 추론 파이프라인을 대상으로 수행해야 한다. 데이터 추출, 파일 읽기, 전처리, 메모리 할당, 모델 로딩, 예측 생성, 출력 기록은 모두 전체 실행 시간에 영향을 미칠 수 있다. 이러한 단계를 프로파일링(Profiling)하면 성능 병목 현상(Bottleneck)을 식별하고 개선이 필요한 영역을 결정할 수 있다. 효율적인 데이터 형식(Data Format), 병렬 처리(Parallel Processing), 요청 배치 처리(Request Batching), 모델 캐싱(Model Caching), 하드웨어 가속(Hardware Acceleration), 최적화된 데이터 전송(Data Transfer)과 같은 기법은 처리량(Throughput)을 향상시키고 처리 비용을 줄이는 데 도움이 된다.

신뢰성(Reliability)은 배치 추론의 또 다른 중요한 요구 사항이다. 배치 작업이 실패하면 전체 처리 기간에 필요한 예측 결과의 제공이 지연될 수 있기 때문이다. 일반적인 운영 문제에는 데이터 소스(Data Source) 사용 불가, 손상된 입력 파일(Corrupted Input File), 메모리 부족, 인프라 중단(Infrastructure Interruption), 호환되지 않는 모델 아티팩트(Model Artifact), 예상하지 못한 데이터 형식(Data Format) 등이 포함된다. 따라서 배치 추론 파이프라인에는 오류 처리(Error Handling), 실행 로깅(Execution Logging), 상태 점검(Health Check), 복구 절차(Recovery Procedure)를 포함해야 한다. 오류가 발생하면 시스템은 영향을 받은 처리 단계를 기록하고 문제 조사와 통제된 재실행을 지원하는 데 필요한 정보를 제공해야 한다.

멱등성(Idempotency)은 신뢰할 수 있는 배치 처리 시스템을 설계할 때 중요한 고려 사항이다. 멱등성을 가진 작업은 동일한 입력을 동등한 조건에서 반복적으로 처리하더라도 의도한 최종 상태가 동일하게 유지된다. 이러한 특성은 작업이 중단된 후 재시작될 때 중복 예측 레코드(Duplicate Prediction Record)가 생성되는 것을 방지하는 데 도움이 된다. 고유한 실행 식별자(Unique Execution Identifier), 안정적인 입력 참조(Input Reference), 통제된 출력 위치(Output Location), 적절한 데이터베이스 갱신 전략(Database Update Strategy)은 멱등성을 확보하는 데 활용될 수 있다. 또한 개발자는 일관되지 않은 결과가 발생하지 않도록 부분적으로 완료된 작업을 어떻게 처리할 것인지 정의해야 한다.

모델 버전 관리(Model Versioning)와 아티팩트 관리(Artifact Management)는 일관된 배치 추론 결과를 유지하는 데 필수적이다. 각 운영 실행 과정에서는 예측 결과를 생성하는 데 사용된 정확한 모델 버전과 전처리 구성을 식별할 수 있어야 한다. 모델 아티팩트, 특징 정의, 소프트웨어 종속성(Software Dependency), 실행 매개변수(Execution Parameter)를 보존하면 이전 처리 결과를 해석하거나 필요할 때 재현할 수 있다. 새롭게 배포된 모델이 예상하지 못한 출력을 생성하는 경우, 버전 정보를 활용하여 영향을 받은 작업을 식별하고 이전에 검증된 모델로 재처리해야 하는지 판단할 수 있다.

모니터링(Monitoring)은 배치 추론 파이프라인의 운영 상태와 효과에 관한 정보를 제공한다. 중요한 측정 항목에는 실행 시간(Execution Duration), 처리된 레코드 수(Processed Record Count), 처리량(Processing Throughput), 자원 소비량(Resource Consumption), 실패 빈도(Failure Frequency), 출력 결과의 가용성(Output Availability) 등이 포함된다. 데이터 품질 측정(Data Quality Measurement)은 결측값, 특징 분포(Feature Distribution), 레코드 수의 비정상적인 변화를 식별할 수 있다. 모델 관련 모니터링(Model-related Monitoring)은 예측 분포(Prediction Distribution), 분류 빈도(Classification Frequency), 신뢰도 점수(Confidence Score), 기타 출력 특성을 분석할 수 있다. 이러한 측정 결과는 개발자가 운영 문제를 식별하고 모델에 입력되는 데이터의 잠재적인 변화를 조사하는 데 도움이 된다.

배치 추론(Batch Inference)은 처리 대상 데이터 집합에 조직 또는 개인의 민감한 정보가 포함될 수 있으므로 적절한 보안(Security)과 거버넌스(Governance) 관리가 필요하다. 입력 데이터, 모델 아티팩트, 실행 환경, 예측 출력에 대한 접근은 정의된 권한에 따라 제한되어야 한다. 암호화(Encryption)는 데이터베이스에 저장되거나 처리 구성 요소 사이에서 전송되는 정보를 보호할 수 있다. 감사 로그(Audit Log)에는 모델 버전, 데이터 참조, 처리 시각, 접근 이벤트(Access Event) 등 관련 실행 활동이 기록되어야 한다. 이러한 관리 방식은 추적 가능성을 높이고 운영 추론 워크플로에서 책임 있는 데이터 관리를 지원한다.

배치 추론을 MLOps(Machine Learning Operations)와 통합하면 모델 개발(Model Development), 배포(Deployment), 예약 실행(Scheduled Execution), 모니터링(Monitoring), 유지보수(Maintenance)를 연결하는 반복 가능한 프로세스를 구축할 수 있다. 학습 파이프라인(Training Pipeline)은 검증된 모델 아티팩트를 생성하고, 배포 워크플로(Deployment Workflow)는 이러한 아티팩트를 통제된 추론 환경에서 사용할 수 있도록 한다. 이후 오케스트레이션 시스템(Orchestration System)은 버전이 관리되는 데이터 집합과 전처리 구성을 사용하여 예측 작업을 실행한다. 모니터링 결과는 운영 피드백(Operational Feedback)을 제공하며, 이를 통해 파이프라인 개선, 모델 평가, 향후 재학습 작업을 지원할 수 있다. 이러한 통합은 수작업을 줄이고 모델 수명주기(Model Lifecycle) 전반의 일관성을 향상시킨다.

궁극적으로 배치 추론(Batch Inference)은 학습된 머신러닝 모델을 누적된 데이터 집합에 적용하여 통제되고 확장 가능한 방식으로 처리할 수 있도록 하는 효과적인 접근 방식이다. 주요 장점은 대규모 데이터 처리의 효율성, 예측 가능한 작업 예약, 자원 활용의 유연성, 기존 데이터 워크플로와의 간편한 통합에 있다. 성공적인 구현을 위해서는 일관된 전처리, 적절한 배치 크기, 안정적인 오케스트레이션, 통제된 모델 버전 관리, 안전한 데이터 처리, 지속적인 모니터링이 필요하다. 이러한 요구 사항을 충족하면 조직은 주기적인 분석, 운영 계획, 수요 예측, 위험 평가 및 기타 데이터 기반 활동에 유용한 예측 결과를 생성하는 신뢰할 수 있고 확장 가능한 배치 추론 파이프라인을 구축할 수 있다.

## 02.03 Batch Inference [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

배치 추론(Batch Inference)은 개별 요청이 발생할 때마다 즉시 예측 결과를 생성하는 대신, 일정한 간격으로 수집된 대량의 입력 데이터를 머신러닝 모델(Machine Learning Model)이 처리하는 모델 배포(Model Deployment) 방식이다. 사용자의 요청에 실시간으로 응답하는 대신, 시스템은 데이터를 수집하고 배치(Batch) 단위로 구성한 다음 계획된 처리 작업으로 모델 예측을 실행한다. 이 접근 방식은 즉각적인 응답이 필요하지 않고 대량의 데이터를 효율적으로 분석해야 하는 환경에 특히 유용하다.

배치 추론의 주요 목적은 학습된 머신러닝 모델(Trained Machine Learning Model)을 누적된 데이터셋(Dataset)에 일관되고 확장 가능한 방식으로 적용하는 것이다. 많은 조직은 비즈니스 거래(Business Transactions), 애플리케이션 활동(Application Activities), 고객 상호작용(Customer Interactions), 운영 시스템(Operational Systems)을 통해 상당한 양의 정보를 생성한다. 모든 레코드(Record)를 개별적으로 처리하면 불필요한 컴퓨팅 오버헤드(Computational Overhead)가 발생할 수 있다. 배치 추론을 사용하면 이러한 레코드를 함께 처리할 수 있으므로 리소스 활용률(Resource Utilization)을 높이고 전체 예측 워크플로(Prediction Workflow)를 단순화할 수 있다.

일반적인 배치 추론 워크플로(Batch Inference Workflow)는 데이터베이스(Database), 데이터 웨어하우스(Data Warehouse), 클라우드 스토리지(Cloud Storage) 또는 기타 조직의 정보 시스템(Information System)에서 데이터를 수집하는 것으로 시작된다. 수집된 레코드는 학습된 모델이 요구하는 입력 특성(Input Features)을 포함하는 데이터셋으로 구성된다. 추론(Inference)을 시작하기 전에 시스템은 데이터의 가용성, 완전성, 예상 입력 구조와의 호환성을 확인한다. 이러한 초기 준비 과정은 유효하지 않은 레코드가 예측 품질에 영향을 주거나 처리 워크플로를 중단시키는 문제를 방지하는 데 도움이 된다.

데이터 전처리(Data Preprocessing)는 입력 데이터가 모델 학습(Model Training) 중에 사용된 것과 동일한 변환 규칙을 따라야 하므로 배치 추론의 중요한 구성 요소이다. 결측값 처리(Missing-Value Handling), 범주형 인코딩(Categorical Encoding), 수치형 스케일링(Numerical Scaling), 텍스트 변환(Text Transformation), 특성 생성(Feature Generation)과 같은 작업이 예측을 생성하기 전에 필요할 수 있다. 전처리 로직(Preprocessing Logic)이 학습과 추론 과정에서 서로 다르면 모델은 일관되지 않은 입력을 받게 되고 신뢰할 수 없는 결과를 생성할 수 있다. 따라서 가능한 경우 전처리 구성 요소를 재사용하고 버전 관리(Version Control)해야 한다.

전처리가 완료되면 준비된 데이터셋은 관리 가능한 배치로 분할되어 배포된 모델(Deployed Model)에 전달된다. 배치 크기(Batch Size)는 한 번의 실행 단위에서 처리되는 레코드의 수를 결정한다. 더 큰 배치는 반복적인 처리 오버헤드를 줄이고 사용 가능한 하드웨어를 더 효율적으로 활용함으로써 컴퓨팅 효율성을 높일 수 있다. 그러나 지나치게 큰 배치는 메모리를 과도하게 사용하거나 인프라의 처리 한계를 초과할 수 있다. 적절한 배치 크기를 선택하려면 데이터셋의 규모, 모델 복잡도, 사용 가능한 메모리, 처리 시간 요구사항을 고려해야 한다.

모델 실행(Model Execution) 과정에서 추론 시스템은 적절한 학습 모델(Trained Model)을 로드하고 준비된 입력 레코드에 적용한다. 모델 아키텍처(Model Architecture)와 배포 환경에 따라 추론은 CPU, GPU 또는 분산 컴퓨팅 리소스(Distributed Computing Resources)에서 실행될 수 있다. 각 입력 레코드는 모델이 정의한 예측값(Prediction), 분류 결과(Classification), 점수(Score), 확률(Probability) 또는 기타 출력값을 받는다. 시스템은 결과를 해석하고 후속 애플리케이션(Downstream Applications)에서 활용할 수 있도록 각 예측 결과가 원래 레코드와 정확하게 연결되도록 보장해야 한다.

생성된 예측 결과(Prediction Results)는 일반적으로 데이터베이스, 데이터 웨어하우스, 클라우드 스토리지 또는 지정된 다른 출력 저장소(Output Destination)에 저장된다. 예측 결과에는 원본 레코드 식별자(Record Identifier), 입력 참조 정보(Input Reference), 모델 출력값(Model Output), 처리 타임스탬프(Processing Timestamp), 모델 버전(Model Version)이 포함될 수 있다. 이러한 정보를 유지하면 각 예측이 어떤 방식으로 생성되었는지 추적하고 예상하지 못한 결과를 조사하기가 쉬워진다. 저장된 출력 데이터는 이후 비즈니스 보고서(Business Reporting), 추천 시스템(Recommendation Systems), 고객 분석(Customer Analysis), 위험 평가(Risk Assessment), 자동화된 의사결정 프로세스(Automated Decision-Making Processes)를 지원할 수 있다.

스케줄링(Scheduling)은 배치 추론의 또 다른 핵심 요소이다. 개별 요청을 기다리는 대신 조직은 추론 작업이 매시간, 매일 또는 매주와 같이 정기적인 간격으로 실행되도록 구성할 수 있다. 적절한 실행 일정은 새로운 데이터가 얼마나 자주 생성되는지, 그리고 예측 결과가 얼마나 빠르게 필요한지에 따라 달라진다. 예를 들어 소매업체(Retail Organization)는 누적된 판매 기록을 사용하여 매일 수요 예측(Demand Forecasting)을 수행할 수 있으며, 금융 기관(Financial Institution)은 잠재적인 위험을 식별하기 위해 거래 패턴(Transaction Patterns)을 주기적으로 평가할 수 있다.

워크플로 오케스트레이션 도구(Workflow Orchestration Tools)는 배치 추론의 여러 단계를 조정할 수 있다. 이러한 도구는 데이터 추출(Data Extraction), 전처리, 모델 로딩(Model Loading), 예측 실행(Prediction Execution), 결과 저장(Result Storage), 알림 작업(Notification Activities)을 서로 연결된 작업으로 관리한다. 또한 필요한 입력 데이터가 성공적으로 준비된 후에만 예측 작업이 시작되도록 작업 간 종속성(Dependencies)을 정의할 수 있다. 작업이 실패하면 오케스트레이션 시스템은 실패 상태를 기록하고 작업을 재시도하거나 관리자에게 알림을 보낼 수 있다. 이러한 조정 기능은 운영 신뢰성(Operational Reliability)을 향상시키고 수동 개입의 필요성을 줄여준다.

배치 추론은 컴퓨팅 효율성과 리소스 관리(Resource Management) 측면에서 여러 가지 장점을 제공한다. 다수의 레코드를 함께 처리하면 반복적인 초기화 비용(Initialization Costs)을 줄이고 사용 가능한 컴퓨팅 리소스를 더욱 효율적으로 활용할 수 있다. 조직은 시스템 수요가 낮은 시간대에 작업을 예약하여 인프라 비용(Infrastructure Costs)을 관리할 수도 있다. 예측 작업은 개별 사용자의 요청과 독립적으로 실행되므로 지속적으로 활성화된 예측 서비스를 요구하지 않으면서도 대규모 분석 워크로드(Analytical Workloads)를 지원할 수 있다.

그러나 배치 추론은 예측 지연 시간(Prediction Latency)과 관련된 한계도 가진다. 데이터가 누적된 후에야 처리가 시작되므로 새롭게 생성된 레코드에 대한 예측 결과가 즉시 제공되지 않을 수 있다. 비즈니스 상황이 빠르게 변하거나 최신 정보에 기반한 의사결정이 필요한 경우 예측 결과가 오래된 정보가 될 수도 있다. 대화형 사기 탐지(Interactive Fraud Detection)나 실시간 추천 서비스(Real-Time Recommendation Services)와 같이 즉각적인 응답이 필요한 애플리케이션에서는 배치 추론이 충분한 응답성을 제공하지 못할 수 있다. 이러한 상황에서는 실시간 추론(Real-Time Inference) 또는 스트리밍 추론(Streaming Inference)이 더 적합할 수 있다.

배치 추론과 실시간 추론의 차이는 주로 데이터 처리 방식과 예측 결과를 사용할 수 있게 되는 시점에 있다. 배치 추론은 누적된 레코드를 예약된 작업으로 처리하는 반면, 실시간 추론은 요청이 도착하는 즉시 개별 요청을 처리한다. 배치 처리는 일반적으로 주기적인 보고서 작성, 대규모 점수 산출(Scoring), 과거 데이터 분석(Historical Analysis), 예약된 비즈니스 운영(Business Operations)에 적합하다. 실시간 처리는 즉각적인 피드백이 필요한 경우에 더 적합하다. 일부 조직에서는 처리 효율성과 응답성을 균형 있게 확보하기 위해 두 가지 접근 방식을 함께 사용한다.

확장성(Scalability)은 배치 추론 환경을 설계할 때 중요한 고려사항이다. 입력 데이터의 양이 증가하면 단일 컴퓨팅 인스턴스(Computing Instance)만으로는 요구되는 시간 내에 처리를 완료하기 어려울 수 있다. 분산 처리 프레임워크(Distributed Processing Frameworks)는 데이터셋을 더 작은 파티션(Partition)으로 나누고 여러 워커(Worker)에서 추론 작업을 실행할 수 있다. 이러한 접근 방식은 필요에 따라 컴퓨팅 리소스를 추가함으로써 더 큰 워크로드를 처리할 수 있도록 지원한다. 예측 가능한 실행 시간을 유지하려면 효과적인 워크로드 분산(Workload Distribution), 데이터 파티셔닝(Data Partitioning), 리소스 할당(Resource Allocation)이 필수적이다.

성능 최적화(Performance Optimization)는 배치 추론의 효율성을 더욱 향상시킬 수 있다. 병렬 처리(Parallel Processing), 모델 최적화(Model Optimization), 효율적인 데이터 로딩(Data Loading), 캐싱(Caching), 적절한 배치 크기 설정과 같은 기술은 실행 시간과 리소스 소비를 줄일 수 있다. 일부 환경에서는 최적화된 모델 형식(Optimized Model Formats)이나 하드웨어별 실행 라이브러리(Hardware-Specific Execution Libraries)를 통해 추론 속도를 높일 수 있다. 그러나 최적화 과정에서 예측 정확도(Prediction Accuracy)나 수치적 일관성(Numerical Consistency)이 저하되어서는 안 된다. 따라서 성능 개선 효과는 실제 배포 환경을 대표하는 데이터셋과 조건을 사용한 통제된 테스트를 통해 평가해야 한다.

신뢰성과 오류 처리(Error Handling) 역시 중요하다. 배치 추론 작업은 한 번의 실행으로 수천 또는 수백만 개의 레코드를 처리할 수 있기 때문이다. 처리 중 오류가 발생하면 워크플로가 중단되거나 예측 결과가 불완전하게 생성될 수 있다. 시스템은 실행 상태를 기록하고 실패한 레코드를 식별하며, 성공하지 못한 작업을 재시도할 수 있는 메커니즘을 제공해야 한다. 체크포인트(Checkpoint)는 이미 완료된 처리 단계를 보존하므로 작업이 실패하더라도 항상 처음부터 다시 시작할 필요가 없다. 이러한 메커니즘은 처리 비용을 줄이고 운영 안정성(Operational Stability)을 향상시키는 데 도움이 된다.

멱등성(Idempotency)은 오류 발생 후 배치 추론 작업을 재시도할 때 특히 중요하다. 멱등성을 갖춘 워크플로는 동일한 배치가 두 번 이상 처리되더라도 의도하지 않은 중복 레코드를 생성하지 않고 일관된 결과를 제공한다. 이를 위해 고유 레코드 식별자(Unique Record Identifiers), 제어된 출력 업데이트(Controlled Output Updates), 실행 식별자(Execution Identifiers), 적절한 데이터베이스 작업(Database Operations)을 활용할 수 있다. 추론 파이프라인(Inference Pipeline)을 멱등성에 기반하여 설계하면 조직은 처리 중단 상황에서 안전하게 복구하고 신뢰할 수 있는 예측 데이터셋을 유지할 수 있다.

모델 버전 관리(Model Version Management)는 배치 추론이 승인되고 식별 가능한 모델 버전을 사용하도록 보장한다. 새로운 모델이 배포되면 동일한 입력 데이터를 사용하더라도 이전 버전에서 생성된 예측 결과와 다른 결과가 나올 수 있다. 모델 버전, 전처리 구성(Preprocessing Configurations), 관련 실행 매개변수(Execution Parameters)를 기록하면 이전 결과를 재현하고 모델 동작을 비교할 수 있다. 또한 조직은 새로운 모델을 실제 운영 데이터셋에 적용하기 전에 검증하여 예측 품질에 예상하지 못한 변화가 발생하는 것을 방지해야 한다.

모니터링(Monitoring)은 배치 추론 파이프라인의 성능과 운영 상태를 파악할 수 있도록 가시성을 제공한다. 주요 측정 항목에는 실행 소요 시간(Execution Duration), 처리된 레코드 수(Processed Record Counts), 예측 실패율(Prediction Failure Rates), 리소스 사용률(Resource Utilization), 데이터 품질 지표(Data Quality Indicators)가 포함된다. 모니터링은 예측값의 분포(Prediction Distributions)를 평가하고 데이터 드리프트(Data Drift) 또는 모델 성능 저하(Model Degradation)를 나타낼 수 있는 비정상적인 변화를 탐지할 수도 있다. 작업이 실패하거나 처리 시간이 예상 임계값(Threshold)을 초과하면 자동 알림(Automated Alerts)을 통해 담당 팀에 통보할 수 있다. 지속적인 모니터링은 운영 문제가 후속 애플리케이션에 심각한 영향을 미치기 전에 이를 식별하는 데 도움이 된다.

보안(Security)과 데이터 거버넌스(Data Governance)는 배치 추론의 전체 수명주기(Lifecycle)에서 고려해야 한다. 입력 데이터셋과 예측 출력에는 기밀 비즈니스 정보 또는 개인 데이터가 포함될 수 있다. 접근 제어(Access Controls)를 통해 승인된 사용자와 서비스만 데이터 및 모델 리소스에 접근할 수 있도록 제한해야 한다. 암호화(Encryption)는 저장 및 전송 중인 정보를 보호할 수 있으며, 감사 로그(Audit Logs)는 중요한 처리 활동을 기록할 수 있다. 조직은 적절한 데이터 보존 정책(Data Retention Policies)을 정의하고 추론 워크플로가 관련 개인정보 보호, 보안 및 규제 요구사항을 준수하도록 해야 한다.

배치 추론은 모델을 배포하는 작업이 단순히 예측 코드를 실행하는 것 이상을 포함하기 때문에 더 광범위한 MLOps 수명주기(MLOps Lifecycle)와 긴밀하게 통합된다. 실제 운영 환경의 파이프라인은 모델 학습(Model Training), 모델 등록(Model Registration), 데이터 준비(Data Preparation), 배포, 추론 실행, 모니터링, 유지보수(Maintenance)를 연결해야 한다. 자동화된 파이프라인(Automated Pipelines)은 승인된 모델 버전을 가져오고 예약된 예측 작업을 실행하며 출력 결과를 검증하고 운영 지표(Operational Metrics)를 기록할 수 있다. 이러한 통합은 배치 추론의 재현성(Reproducibility)과 관리 용이성을 높이는 동시에 개발, 테스트, 운영 환경 전반에서 일관된 모델 배포 방식을 지원한다.

실제 애플리케이션에서 배치 추론은 수요 예측(Demand Forecasting), 고객 세분화(Customer Segmentation), 추천 결과 생성(Recommendation Generation), 신용 위험 평가(Credit Risk Assessment), 문서 분류(Document Classification), 대규모 이미지 분석(Large-Scale Image Analysis)에 널리 사용된다. 이러한 애플리케이션은 일반적으로 즉각적인 응답을 요구하지 않으면서 주기적으로 처리할 수 있는 대규모 데이터셋을 다룬다. 예를 들어 전자상거래 플랫폼(E-Commerce Platform)은 누적된 고객 활동을 분석하여 향후 사용자 세션(User Sessions)에 활용할 상품 추천(Product Recommendations)을 생성할 수 있다. 마찬가지로 제조 조직(Manufacturing Organization)은 장비 센서 기록(Equipment Sensor Records)을 주기적으로 평가하여 잠재적인 유지보수 요구사항과 관련된 패턴을 식별할 수 있다.

궁극적으로 배치 추론은 누적된 대량의 데이터를 체계적으로 처리해야 하는 상황에서 머신러닝 모델을 배포하는 효과적인 방법을 제공한다. 주요 장점에는 효율적인 리소스 활용, 예약된 실행, 확장성, 자동화된 데이터 워크플로와의 통합이 포함된다. 그러나 성공적인 구현을 위해서는 데이터 품질, 전처리 일관성, 배치 크기, 모델 버전, 실행 신뢰성, 보안, 모니터링을 신중하게 관리해야 한다. 이러한 요소를 MLOps 아키텍처(MLOps Architecture)에 통합하면 조직은 신뢰할 수 있는 배치 추론 파이프라인을 운영하고 학습된 머신러닝 모델을 실용적이고 반복 가능한 예측 서비스(Prediction Services)로 전환할 수 있다.

## 02.04 Real Time Inference [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

실시간 추론(Real-Time Inference)은 새로운 데이터가 사용 가능해진 직후 머신러닝 모델(Machine Learning Model)이 예측 또는 의사결정 결과를 생성하도록 설계된 모델 배포(Model Deployment) 방식이다. 일정한 간격으로 누적된 데이터셋을 처리하는 배치 추론(Batch Inference)과 달리, 실시간 추론은 입력되는 관측값(Incoming Observations)을 지속적으로 처리하고 정해진 응답 시간(Response Time) 내에 결과를 반환한다. 이러한 접근 방식은 즉각적인 의사결정이 필요하거나 예측이 지연되면 운영 효율성이 저하될 수 있는 애플리케이션에 필수적이다. 이를 통해 학습된 머신러닝 모델은 대화형 서비스와 지속적으로 변화하는 운영 환경을 지원할 수 있다.

실시간 추론의 주요 목적은 학습된 머신러닝 모델을 운영 애플리케이션(Operational Applications)의 신속하게 반응하는 구성 요소로 제공하는 것이다. 새로운 정보가 도착하면 시스템은 입력을 수신하고, 필요한 전처리(Preprocessing)를 수행하며, 모델 예측(Model Prediction)을 실행한 다음 결과를 요청한 애플리케이션에 전달한다. 이러한 프로세스는 실제 운영 환경에서 일관되게 작동해야 한다. 따라서 성공적인 실시간 추론 시스템을 구축하려면 모델 실행(Model Execution), 데이터 통신(Data Communication), 컴퓨팅 리소스(Computing Resources), 응답 시간, 서비스 가용성(Service Availability)을 통합적으로 관리해야 한다.

실시간 추론은 사용자, 장치, 센서 또는 외부 시스템으로부터 지속적으로 정보를 수신하는 애플리케이션에서 일반적으로 사용된다. 산업 모니터링 시스템(Industrial Monitoring Systems)은 센서 측정값을 분석하여 비정상적인 작동 상태를 식별할 수 있으며, 사기 탐지 서비스(Fraud Detection Services)는 금융 거래가 발생하는 즉시 이를 평가할 수 있다. 자율 시스템(Autonomous Systems)은 환경 정보를 해석하고 즉각적인 제어 의사결정을 지원하기 위해 실시간 예측을 활용할 수 있다. 대화형 추천 서비스(Interactive Recommendation Services) 역시 사용자의 현재 활동을 분석하여 예약된 배치 처리 작업을 기다리지 않고 관련성 높은 추천을 제공할 수 있다.

실시간 추론 프로세스는 애플리케이션이나 데이터 소스가 입력 관측값을 배포된 모델 서빙 시스템(Model Serving System)에 제출하면서 시작된다. 입력 데이터에는 수치 측정값, 범주형 정보, 텍스트, 이미지 또는 기타 정형 및 비정형 데이터가 포함될 수 있다. 모델을 실행하기 전에 시스템은 요청에 필요한 정보가 포함되어 있는지, 예상된 입력 형식을 따르는지 확인해야 한다. 입력 검증(Input Validation)은 유효하지 않은 데이터가 추론 프로세스에 유입되는 것을 방지하고 예상하지 못한 실행 오류의 발생 가능성을 줄이는 데 도움이 된다.

전처리 일관성(Preprocessing Consistency)은 실시간 예측이 입력 관측값에 적용되는 변환에 의존하기 때문에 특히 중요하다. 운영 시스템은 모델 학습 과정에서 확립된 것과 동일한 특성 추출(Feature Extraction), 결측값 처리(Missing-Value Handling), 범주형 인코딩(Categorical Encoding), 수치형 스케일링(Numerical Scaling) 및 기타 변환을 수행해야 한다. 전처리 절차가 서로 다르면 모델은 호환되지 않는 특성 구조나 통계적 특성을 가진 입력을 받을 수 있다. 이러한 불일치는 학습된 모델 자체가 변경되지 않았더라도 예측 정확도를 저하시킬 수 있다. 따라서 전처리 구성 요소는 모델과 함께 패키징하고 버전 관리해야 한다.

입력 검증과 전처리가 완료되면 추론 서비스(Inference Service)는 준비된 데이터를 학습된 모델에 전달한다. 모델은 예측 작업을 수행하고 분류 결과(Classification), 확률(Probability), 수치 추정값(Numerical Estimate), 추천 결과(Recommendation) 또는 이상 점수(Anomaly Score)와 같은 출력을 생성한다. 이후 결과는 적절한 통신 인터페이스(Communication Interface)를 통해 형식에 맞게 구성되어 요청한 애플리케이션으로 반환된다. 전체 프로세스에서 불필요한 작업을 최소화해야 한다. 추가적인 처리 단계가 하나씩 늘어날 때마다 결과 전달에 필요한 시간이 증가할 수 있기 때문이다.

지연 시간(Latency)은 실시간 추론의 가장 중요한 성능 특성 중 하나이다. 추론 지연 시간(Inference Latency)은 요청을 처리하고 예측 결과를 반환하는 데 필요한 시간을 의미한다. 여기에는 모델이 실제로 수행하는 계산 시간뿐만 아니라 네트워크 통신(Network Communication), 요청 처리(Request Handling), 입력 검증, 전처리, 모델 로딩(Model Loading), 후처리(Postprocessing), 응답 전송(Response Transmission)에 소요되는 시간도 포함된다. 이러한 개별 단계를 측정하면 개발자는 병목 지점(Bottlenecks)을 식별하고 최적화가 필요한 영역을 결정할 수 있다.

처리량(Throughput)은 시스템이 일정한 시간 동안 처리할 수 있는 추론 요청의 수를 의미한다. 실시간 추론 서비스는 여러 애플리케이션이나 사용자가 동시에 요청을 제출할 때도 충분한 처리량을 유지해야 한다. 사용 가능한 인프라가 워크로드를 감당하지 못하면 높은 요청량으로 인해 리소스 소비가 증가하고 처리 지연이 발생할 수 있다. 개발자는 예상되는 트래픽 패턴(Traffic Patterns)을 평가하고 적절한 처리 용량 요구사항을 설정해야 한다. 부하 테스트(Load Testing)는 시스템이 정상적인 운영 상황과 최대 부하 조건에서도 허용 가능한 응답 시간을 유지할 수 있는지 확인하는 데 도움이 된다.

동시성 관리(Concurrency Management)는 실시간 추론 환경에서 또 다른 중요한 고려사항이다. 이전 요청이 완료되기 전에 여러 요청이 도착할 수 있으므로 서비스는 동시에 진행되는 처리 작업을 관리해야 한다. FastAPI와 Flask와 같은 애플리케이션 프레임워크(Application Frameworks)는 수신 요청을 처리하고 추론 작업을 구성하는 메커니즘을 제공할 수 있다. 비동기 처리(Asynchronous Processing)는 네트워크 통신이나 대기 시간이 필요한 작업을 수행할 때 서비스의 응답성을 향상시킬 수 있다. 그러나 리소스 고갈(Resource Exhaustion)과 요청 간 간섭을 방지하려면 동시성을 신중하게 설계해야 한다.

애플리케이션 프로그래밍 인터페이스(Application Programming Interfaces, API)는 실시간 추론 서비스를 외부 애플리케이션과 연결하기 위한 표준화된 메커니즘을 제공한다. REST API는 일반적으로 HTTP 메서드(HTTP Methods)와 JSON과 같은 구조화된 데이터 형식(Structured Data Formats)을 사용하여 클라이언트와 모델 서빙 시스템 사이에서 정보를 교환한다. 애플리케이션은 네트워크를 통해 접근할 수 있는 엔드포인트(Endpoint)에 입력 데이터를 제출하고, 서비스는 이에 해당하는 예측 결과를 반환한다. 이러한 분리 구조를 통해 서로 다른 애플리케이션은 모델의 내부 구현에 직접 통합되지 않고도 일관된 인터페이스를 통해 동일한 배포 모델에 접근할 수 있다.

FastAPI와 Flask와 같은 프레임워크는 Python 환경에서 모델 서빙 API를 구현하는 데 사용할 수 있다. 이러한 프레임워크는 요청 처리, 입력 검증, 응답 형식 구성, 오류 관리를 지원한다. 서빙 애플리케이션(Serving Application)은 모델 추론을 실행하기 전에 데이터 유형, 필수 필드, 수치 범위, 특성 차원(Feature Dimensions)을 확인해야 한다. 또한 클라이언트 애플리케이션이 결과를 올바르게 해석할 수 있도록 구조화된 응답과 의미 있는 오류 메시지를 제공해야 한다. 요청 로깅(Request Logging)은 서비스 동작에 관한 정보를 보존하고 운영 디버깅(Operational Debugging)과 성능 분석(Performance Analysis)을 지원할 수 있다.

모델 서빙 서비스가 외부 네트워크를 통해 접근 가능한 경우 보안(Security)은 아키텍처에 반드시 포함해야 하는 요소이다. 인증(Authentication)은 사용자나 애플리케이션의 신원을 확인하며, 인가(Authorization)는 해당 사용자가 접근할 수 있는 서비스와 리소스를 결정한다. 암호화(Encryption)는 클라이언트와 추론 엔드포인트 사이에서 전송되는 정보를 보호한다. 요청 제한(Rate Limiting)은 과도한 요청으로 인해 서비스가 과부하되는 것을 방지할 수 있으며, 입력 검증은 예상하지 못하거나 악의적인 데이터가 모델 실행에 영향을 미칠 위험을 줄인다. 민감한 입력 정보와 예측 결과는 관련 개인정보 보호 및 데이터 보호 요구사항에 따라 처리해야 한다.

모델 서빙(Model Serving)은 제어된 추론 인터페이스를 통해 학습된 모델을 애플리케이션에서 사용할 수 있도록 제공하는 프로세스이다. 모델 서빙 시스템은 모델 로딩, 수신 요청, 전처리, 추론 실행, 결과 전달을 관리한다. 운영 요구사항에 따라 요청 배치 처리(Request Batching), 동시성 관리, 모델 캐싱(Model Caching), 하드웨어 가속(Hardware Acceleration)을 지원할 수도 있다. 서빙 인프라를 모델 개발 환경과 분리하면 애플리케이션이 사용하는 인터페이스를 일관되게 유지하면서 조직이 학습된 모델을 독립적으로 업데이트할 수 있다.

인프라 선택(Infrastructure Selection)은 실시간 추론의 성능과 신뢰성에 직접적인 영향을 미친다. 모델은 컴퓨팅 요구사항에 따라 CPU, GPU 또는 특수 하드웨어 가속기(Specialized Hardware Accelerators)에서 실행될 수 있다. CPU는 비교적 작은 모델과 중간 수준의 요청량을 처리하는 데 충분할 수 있으며, GPU는 계산 집약적인 신경망 연산(Neural Network Operations)을 가속할 수 있다. 배포 환경은 로컬 서버(Local Servers), 클라우드 인프라(Cloud Infrastructure) 또는 엣지 컴퓨팅 장치(Edge Computing Devices)를 사용할 수 있다. 개발자는 인프라를 선택할 때 처리 용량, 메모리 가용성, 네트워크 연결성, 운영 비용, 애플리케이션의 응답 시간 요구사항을 고려해야 한다.

컨테이너화(Containerization)는 애플리케이션 코드, 학습된 모델, 소프트웨어 종속성(Software Dependencies), 런타임 구성(Runtime Configurations)을 일관된 실행 환경으로 패키징하여 배포 이식성(Deployment Portability)을 향상시킨다. Docker 컨테이너는 개발 시스템, 로컬 서버, 클라우드 인프라 전반에서 실행될 수 있으며 배포 환경 간의 차이를 줄여준다. 컨테이너 이미지는 관리되는 종속성 버전, 적절한 기본 이미지(Base Image), 안전한 구성 관리 방식을 고려하여 구축해야 한다. 이러한 접근 방식은 실시간 추론 서비스를 일관된 방식으로 테스트하고 배포하며 업데이트하고 유지보수하는 데 도움이 된다.

Kubernetes는 여러 컴퓨팅 노드(Computing Nodes)에 걸쳐 실시간 추론 애플리케이션을 관리하기 위한 컨테이너 오케스트레이션(Container Orchestration) 기능을 제공할 수 있다. Kubernetes는 컨테이너 스케줄링(Container Scheduling), 서비스 검색(Service Discovery), 리소스 할당(Resource Allocation), 확장, 애플리케이션 복구를 지원한다. 요청량이 증가하면 Kubernetes는 여러 서비스 인스턴스(Service Instances)에 수신 트래픽을 분산하고 리소스 요구사항에 따라 실행 중인 컨테이너의 수를 조정할 수 있다. 상태 점검(Health Checks)과 재시작 메커니즘(Restart Mechanisms)은 개별 컨테이너나 인프라 노드에서 장애가 발생하더라도 서비스 가용성을 유지하는 데 도움이 된다.

확장성(Scalability)은 실시간 추론 워크로드가 시간에 따라 크게 달라질 수 있기 때문에 필수적이다. 제한된 테스트 환경에서 원활하게 작동하는 서비스라도 동시에 요청하는 수가 증가하면 지연이나 장애를 경험할 수 있다. 수평 확장(Horizontal Scaling)은 추가적인 애플리케이션 인스턴스를 생성하여 수신 요청을 분산하며, 수직 확장(Vertical Scaling)은 기존 인스턴스에 할당된 컴퓨팅 리소스를 증가시킨다. 적절한 확장 전략은 모델 복잡도, 요청 빈도, 하드웨어 가용성, 인프라 비용에 따라 달라진다. 로드 밸런싱(Load Balancing)은 사용 가능한 여러 인스턴스에 요청을 분산하여 개별 서비스에 집중되는 처리 부담을 줄일 수 있다.

성능 최적화(Performance Optimization)는 모델 계산에만 집중하기보다는 전체 추론 파이프라인을 고려해야 한다. 요청 배치 처리, 비동기 처리, 캐싱, 효율적인 데이터 직렬화(Data Serialization), 하드웨어 가속과 같은 기술은 서빙 효율성을 향상시킬 수 있다. 양자화(Quantization), 가지치기(Pruning), 지식 증류(Knowledge Distillation)를 포함한 모델 최적화 방법은 계산 요구사항을 줄이고 응답 속도를 향상시킬 수 있다. 그러나 이러한 기술은 예측 정확도나 수치적 동작에 영향을 미칠 수 있다. 따라서 최적화된 모델을 운영 환경에 도입하기 전에 통제된 테스트를 통해 그 영향을 평가해야 한다.

실시간 추론 서비스는 지속적으로 요청을 처리하면서도 높은 가용성을 유지해야 하므로 신뢰성과 장애 처리(Failure Handling)가 매우 중요하다. 네트워크 중단, 유효하지 않은 입력 데이터, 모델 로딩 실패, 리소스 고갈, 인프라 문제로 인해 서비스가 유효한 예측 결과를 반환하지 못할 수 있다. 오류 처리 메커니즘(Error Handling Mechanisms)은 장애를 식별하고 전체 애플리케이션을 불필요하게 중단하지 않으면서 적절한 응답을 반환해야 한다. 상태 점검, 자동 복구(Automated Recovery), 장애 기록(Incident Logging), 백업 절차(Backup Procedures)는 운영 연속성(Operational Continuity)을 유지하는 데 도움이 된다. 중요한 애플리케이션은 추론 서비스를 일시적으로 사용할 수 없는 상황에 대비한 대체 메커니즘(Fallback Mechanisms)도 정의해야 한다.

모델 버전 관리(Model Versioning)와 제어된 배포(Controlled Deployment)는 일관된 실시간 예측 동작을 유지하는 데 중요하다. 운영 모델마다 학습 데이터, 전처리 구성, 소스 코드, 모델 아티팩트(Model Artifacts), 평가 결과와 연결된 식별 가능한 버전이 있어야 한다. 새로운 버전을 도입할 때 조직은 카나리 배포(Canary Deployment) 또는 블루-그린 배포(Blue-Green Deployment)를 사용하여 예상하지 못한 운영 문제의 위험을 줄일 수 있다. 이러한 전략은 새로운 모델이 모든 사용자에게 제공되기 전에 통제된 운영 환경에서 평가할 수 있도록 지원한다. 문제가 발생하면 롤백 메커니즘(Rollback Mechanisms)을 통해 이전에 검증된 버전을 복원할 수 있다.

운영 모니터링(Production Monitoring)은 실시간 추론 서비스의 성능과 가용성을 유지하는 데 필요하다. 중요한 운영 측정 항목에는 추론 지연 시간, 요청 처리량(Request Throughput), 메모리 소비량, CPU 및 GPU 사용률, 요청 실패, 서비스 가용성이 포함된다. 모델 관련 측정 항목에는 예측 분포(Prediction Distributions), 신뢰도 값(Confidence Values), 분류 빈도(Classification Frequencies), 이상 점수 등이 포함될 수 있다. 지속적인 모니터링은 성능 저하, 비정상적인 예측 동작, 인프라 문제를 식별하는 데 도움이 된다. 자동 알림(Automated Alerts)은 중요한 측정값이 사전에 정의된 임계값을 초과하거나 서비스 상태에 대한 조사가 필요한 경우 담당 팀에 통보할 수 있다.

데이터 드리프트(Data Drift)와 개념 드리프트(Concept Drift)는 실시간 추론 시스템의 효과를 점진적으로 저하시킬 수 있다. 데이터 드리프트는 수신되는 관측값의 통계적 특성이 원래 학습 데이터와 달라지는 현상을 의미한다. 개념 드리프트는 입력 특성과 예측 대상 결과 사이의 근본적인 관계가 변화하는 현상을 의미한다. 예를 들어 고객 행동, 환경 조건 또는 산업 운영 패턴은 시간이 지남에 따라 변화할 수 있다. 수신 데이터와 확보 가능한 예측 결과를 모니터링하면 이러한 변화를 식별하는 데 도움이 된다. 이후 새롭게 수집된 관측값은 모델 평가, 재학습(Retraining), 제어된 모델 교체(Controlled Model Replacement)에 활용할 수 있다.

실시간 추론은 배포 이후에도 예측 서비스를 지속적으로 관리해야 하므로 더 광범위한 MLOps 수명주기(MLOps Lifecycle)와 긴밀하게 연결된다. 학습 파이프라인(Training Pipelines)은 업데이트된 모델을 생성하고, 실험 추적(Experiment Tracking)은 개발 기록을 보존하며, 모델 레지스트리(Model Registry)는 승인된 모델 버전을 관리한다. 배포 워크플로(Deployment Workflows)는 검증된 모델을 추론 서비스에서 사용할 수 있도록 제공하며, 모니터링 시스템은 운영 동작에 관한 정보를 수집한다. 이러한 통합은 재현성(Reproducibility), 제어된 업데이트, 지속적인 개선을 지원한다. 또한 개발, 테스트, 운영 환경 전반에서 일관된 모델 동작을 유지하는 데 도움이 된다.

궁극적으로 실시간 추론은 신속한 예측과 즉각적인 운영 대응이 필요한 애플리케이션을 지원할 수 있도록 머신러닝 모델을 제공한다. 성공적인 구현을 위해서는 입력 검증, 전처리 일관성, 모델 서빙, 지연 시간, 처리량, 동시성, 인프라, 보안, 모니터링을 통합적으로 관리해야 한다. REST API, FastAPI, Flask, Docker, Kubernetes와 같은 기술은 신속하게 반응하는 추론 서비스를 구축하고 운영하기 위한 실용적인 메커니즘을 제공한다. 적절한 인프라를 성능 최적화, 장애 복구, 지속적인 모델 평가와 결합하면 조직은 변화하는 운영 환경에 효과적으로 대응하는 신뢰성 있고 확장 가능한 실시간 추론 시스템을 구축할 수 있다.

## 02.05 Containerization Docker [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

컨테이너화(Containerization)는 애플리케이션을 서로 다른 컴퓨팅 시스템에서 일관된 환경으로 실행할 수 있도록 지원하기 때문에 현대적인 머신러닝 배포(Machine Learning Deployment)에서 중요한 기술이다. 모델 개발 과정에서 애플리케이션은 특정 프로그래밍 언어, 라이브러리, 시스템 패키지, 환경 변수 및 하드웨어 구성에 의존하는 경우가 많다. 이러한 종속성(Dependencies)은 모델을 개발자의 컴퓨터에서 운영 서버로 이전할 때 호환성 문제를 발생시킬 수 있다. 컨테이너화는 애플리케이션과 실행에 필요한 구성 요소를 표준화된 단위로 패키징함으로써 이러한 문제를 해결한다.

Docker는 컨테이너화를 구현하기 위해 가장 널리 채택되는 플랫폼 중 하나이다. Docker를 사용하면 개발자는 애플리케이션 코드, 소프트웨어 종속성, 구성 파일 및 기타 필요한 리소스를 포함하는 컨테이너를 구축하고 배포하며 실행할 수 있다. Docker 컨테이너는 호스트 운영체제(Host Operating System)의 커널(Kernel)을 공유하면서 격리된 실행 환경(Isolated Execution Environment)을 제공한다. 이러한 아키텍처는 각 가상 환경마다 별도의 운영체제가 필요한 기존 가상 머신(Virtual Machine)보다 컨테이너를 일반적으로 더 가볍고 빠르게 시작할 수 있도록 한다.

머신러닝 시스템에서 컨테이너화는 학습된 모델 파일을 단순히 이전하는 것 이상의 작업이 필요하기 때문에 특히 유용하다. 추론 애플리케이션(Inference Application)은 특정 버전의 Python, PyTorch 또는 TensorFlow와 같은 머신러닝 프레임워크(Machine Learning Framework), 수치 계산 라이브러리(Numerical Computing Library), 전처리 구성 요소(Preprocessing Component) 및 추가적인 시스템 종속성을 필요로 할 수 있다. 이러한 구성 요소가 개발 환경과 운영 환경에서 서로 다르면 애플리케이션 오류나 일관되지 않은 동작이 발생할 수 있다. Docker는 배포 과정 전반에서 필요한 실행 환경을 유지하는 데 도움을 준다.

컨테이너 이미지(Container Image)는 Docker 컨테이너를 생성하고 실행하는 데 사용되는 기본 패키지이다. 컨테이너 이미지에는 실행에 필요한 파일 시스템(Filesystem), 애플리케이션 파일, 설치된 종속성 및 구성 지침이 포함된다. 이미지는 일반적으로 기본 이미지(Base Image)를 기반으로 구축되며, 여기에 추가적인 애플리케이션 구성 요소를 확장하여 포함한다. 예를 들어 Python 기반의 모델 서빙 애플리케이션(Model-Serving Application)은 공식 Python 이미지를 기반으로 FastAPI, NumPy 및 필요한 머신러닝 프레임워크를 설치할 수 있다. 완성된 이미지는 이후 서로 다른 배포 환경에서 재사용할 수 있다.

Dockerfile은 컨테이너 이미지를 구축하는 방법을 정의하는 표준화된 방식을 제공한다. Dockerfile에는 기본 이미지, 작업 디렉터리(Working Directory), 종속성 설치, 파일 복사, 환경 변수 및 애플리케이션 시작 명령을 지정하는 지침이 포함된다. 이러한 지침을 소스 파일로 관리하면 개발팀은 컨테이너 이미지를 일관되게 재현할 수 있으며, 버전 관리 시스템(Version Control System)을 통해 변경 사항을 검토할 수 있다. 이러한 접근 방식은 배포 구성을 이해하고 유지 관리하며 자동화하기 쉽게 만든다.

Docker 이미지를 생성하는 과정은 일반적으로 적절한 기본 이미지를 선택하는 것에서 시작된다. 선택한 이미지는 불필요한 소프트웨어 구성 요소를 포함하지 않으면서 필요한 실행 환경을 제공해야 한다. 개발자는 이후 작업 디렉터리를 정의하고 애플리케이션 파일을 이미지 내부로 복사한 다음, 패키지 관리 시스템(Package Management System)을 사용하여 종속성을 설치한다. 마지막으로 컨테이너가 실행될 때 애플리케이션을 시작하는 명령을 지정한다. 각 지침은 최종 이미지에 영향을 주며 애플리케이션의 작동 방식을 결정한다.

종속성 관리(Dependency Management)는 머신러닝 컨테이너를 구축할 때 반드시 고려해야 하는 중요한 요소이다. 라이브러리 버전이 서로 다르면 애플리케이션 동작, 수치 계산, 모델 직렬화 형식(Model Serialization Format) 또는 하드웨어 호환성에 변화가 발생할 수 있다. \`requirements.txt\`와 같은 종속성 파일은 애플리케이션에 필요한 Python 패키지를 지정할 수 있다. 패키지 버전을 통제하면 개발 환경과 운영 환경 사이에서 예상하지 못한 차이가 발생할 가능성을 줄일 수 있다. 보다 복잡한 프로젝트에서는 종속성 잠금 파일(Dependency Lock File)과 재현 가능한 패키지 설치 절차를 통해 추가적인 일관성을 확보할 수 있다.

컨테이너 이미지는 효율성도 고려하여 설계해야 한다. 이미지 크기가 크면 더 많은 저장 공간이 필요하고, 배포 과정에서 네트워크 대역폭(Network Bandwidth)을 추가로 소비하며, 배포 시작 시간이 증가할 수 있다. 머신러닝 프레임워크와 GPU 관련 라이브러리는 이미지 크기를 상당히 증가시킬 수 있다. 개발자는 경량 기본 이미지(Lightweight Base Image)를 선택하고, 임시 설치 파일을 제거하며, 운영 환경에서 필요하지 않은 개발 도구를 제외함으로써 불필요한 구성 요소를 줄일 수 있다. 멀티 스테이지 빌드(Multi-Stage Build)를 사용하면 빌드 시점의 종속성과 최종 실행 환경을 더욱 효과적으로 분리할 수 있다.

Docker 레이어(Docker Layer)는 이미지 구축을 관리하는 또 다른 중요한 메커니즘을 제공한다. Dockerfile의 각 지침은 이후 빌드 과정에서 재사용할 수 있는 파일 시스템 레이어를 생성할 수 있다. 특정 지침과 관련 종속성이 변경되지 않았다면 Docker는 해당 레이어를 다시 구축하는 대신 캐시된 레이어(Cached Layer)를 재사용할 수 있다. 따라서 Dockerfile 지침을 신중하게 구성하면 빌드 성능을 향상시킬 수 있다. 일반적으로 자주 변경되는 애플리케이션 파일은 상대적으로 안정적인 종속성 설치 단계 이후에 복사하여 빌드 캐싱(Build Caching)의 효율성을 극대화하는 것이 좋다.

Docker 컨테이너는 컨테이너 이미지가 실행 중인 인스턴스이다. 하나의 동일한 이미지로 여러 컨테이너를 생성할 수 있으므로 애플리케이션을 여러 개의 독립적인 인스턴스로 운영할 수 있다. 각 컨테이너는 자체적인 실행 환경, 프로세스 공간(Process Space) 및 설정 가능한 리소스 제한을 가진다. 컨테이너는 원본 이미지를 수정하지 않고도 시작하거나 중지하고, 다시 시작하거나 제거할 수 있다. 이미지와 실행 중인 컨테이너를 분리하는 이러한 구조는 반복 가능한 배포와 유연한 애플리케이션 관리를 지원한다.

컨테이너 네트워킹(Container Networking)은 서로 다른 컨테이너에서 실행되는 애플리케이션이 상호 통신할 수 있도록 한다. 머신러닝 배포 환경은 추론 API(Inference API), 데이터베이스(Database), 메시지 브로커(Message Broker) 및 모니터링 서비스(Monitoring Service)로 구성될 수 있다. Docker 네트워킹을 사용하면 이러한 구성 요소가 정의된 통신 채널을 통해 정보를 교환할 수 있다. 서비스는 컨테이너 이름이나 구성된 네트워크 주소를 통해 접근할 수 있으므로 모든 내부 구성 요소를 외부 네트워크에 직접 노출할 필요가 줄어든다. 적절한 네트워크 구성은 민감한 애플리케이션 서비스의 격리에도 도움이 된다.

컨테이너가 실행 수명주기(Container Lifecycle)가 종료된 이후에도 정보를 유지해야 한다면 영구 저장소(Persistent Storage)가 필요하다. 기본적으로 컨테이너의 쓰기 가능한 파일 시스템에 저장된 데이터는 컨테이너가 제거될 때 손실될 수 있다. Docker 볼륨(Docker Volume)은 컨테이너 자체와 독립적으로 정보를 저장하는 메커니즘을 제공한다. 머신러닝 애플리케이션에서는 볼륨을 모델 파일, 구성 데이터, 애플리케이션 로그, 캐시된 데이터셋 및 기타 영구적인 리소스를 저장하는 데 사용할 수 있다. 외부 저장소 구성은 데이터 무결성(Data Integrity)을 보호하고 접근 권한을 통제할 수 있도록 신중하게 설계해야 한다.

환경 변수(Environment Variable)는 소스 코드를 수정하지 않고 컨테이너화된 애플리케이션을 유연하게 구성할 수 있는 방법을 제공한다. 추론 서비스는 환경 변수를 사용하여 모델 위치, 애플리케이션 포트, 로깅 수준, 데이터베이스 연결 설정 또는 실행 모드를 정의할 수 있다. 이를 통해 동일한 컨테이너 이미지가 서로 다른 구성을 적용하여 개발, 테스트 및 운영 환경에서 실행될 수 있다. 그러나 비밀번호와 API 키와 같은 민감한 정보는 이미지 내부에 직접 포함하거나 안전하지 않은 구성 방식을 통해 노출해서는 안 된다.

Docker Compose는 여러 개의 상호 연결된 컨테이너로 구성된 애플리케이션을 간편하게 관리할 수 있도록 한다. Docker Compose를 사용하면 서비스, 네트워크, 볼륨 및 환경 구성을 하나의 YAML 파일에 정의할 수 있다. 예를 들어 모델 서빙 애플리케이션은 API 컨테이너, Redis 캐시 및 모니터링 구성 요소를 필요로 할 수 있다. Docker Compose는 이러한 서비스가 함께 구축되고 시작되며 서로 연결되고 관리되는 방식을 정의할 수 있다. 이러한 접근 방식은 로컬 개발, 통합 테스트(Integration Testing) 및 소규모 배포 환경에서 특히 유용하다.

컨테이너화는 개발, 테스트 및 운영에 사용되는 환경 간의 차이를 줄임으로써 재현성(Reproducibility)을 향상시킨다. 동일한 이미지가 호환되는 실행 조건에서 사용되면 애플리케이션은 일반적으로 동일하게 패키징된 종속성과 구성 구조를 사용한다. 이를 통해 오류를 조사하고 예상하지 못한 동작이 애플리케이션 코드, 모델 아티팩트(Model Artifact), 인프라 또는 외부 서비스에서 비롯되었는지 파악하기 쉬워진다. 소프트웨어 환경의 작은 차이도 수치 연산과 모델 실행에 영향을 줄 수 있기 때문에 재현성은 머신러닝에서 특히 중요하다.

모델 서빙 애플리케이션(Model-Serving Application)에서 Docker는 학습된 모델과 추론 인터페이스(Inference Interface), 전처리 로직(Preprocessing Logic)을 함께 패키징할 수 있다. FastAPI 또는 Flask로 구축된 애플리케이션은 컨테이너가 시작될 때 모델을 로드하고 네트워크를 통해 접근할 수 있는 엔드포인트(Endpoint)를 통해 예측 기능을 제공할 수 있다. 들어오는 요청은 검증 과정을 거친 후 적절한 전처리 절차에 따라 변환되고 모델에 전달된다. 이후 예측 결과는 구조화된 응답(Structured Response)을 통해 반환된다. 이러한 구성 요소를 함께 패키징하면 모델 실행과 애플리케이션 동작 사이의 일관성을 유지하는 데 도움이 된다.

모델 아티팩트(Model Artifact)는 컨테이너화된 환경에서 신중하게 관리해야 한다. 크기가 작은 모델은 컨테이너 이미지에 직접 포함하여 애플리케이션 시작 시 필요한 모든 파일을 로컬에서 사용할 수 있도록 할 수 있다. 그러나 대규모 모델은 이미지 크기를 증가시키고 이미지 배포의 효율성을 떨어뜨릴 수 있다. 이러한 경우 모델 파일을 외부 객체 저장소(Object Storage) 또는 모델 레지스트리(Model Registry)에 저장하고 배포 과정에서 가져올 수 있다. 적절한 방식을 선택할 때는 시작 시간, 네트워크 안정성, 접근 권한, 아티팩트 버전 관리 및 운영 요구 사항을 고려해야 한다.

GPU 지원은 계산 집약적인 모델(Computationally Intensive Model)을 사용하는 머신러닝 작업에서 중요한 고려 사항이다. 호스트 시스템과 컨테이너 런타임(Container Runtime)이 올바르게 구성되면 Docker 컨테이너는 호환되는 GPU 리소스에 접근할 수 있다. GPU를 사용하는 배포에는 일반적으로 호환되는 장치 드라이버(Device Driver), 런타임 구성 요소 및 프레임워크 버전이 필요하다. NVIDIA Container Toolkit은 지원되는 NVIDIA 시스템에서 Docker 컨테이너에 GPU 접근 기능을 제공하기 위해 널리 사용된다. 운영 환경에 배포하기 전에 호스트 드라이버, CUDA 라이브러리 및 머신러닝 프레임워크 간의 호환성을 반드시 확인해야 한다.

보안(Security)은 컨테이너화 과정 전반에 걸쳐 고려되어야 한다. 컨테이너 이미지에는 오래된 패키지, 불필요한 시스템 유틸리티 또는 취약한 종속성이 포함될 수 있으며, 이는 운영상의 위험을 증가시킨다. 개발자는 신뢰할 수 있는 기본 이미지를 사용하고 종속성을 정기적으로 업데이트하며 알려진 취약점에 대해 이미지를 검사해야 한다. 컨테이너를 루트가 아닌 사용자(Non-root User)로 실행하고 불필요한 권한을 제한하면 애플리케이션이 침해되었을 때 발생할 수 있는 잠재적 영향을 줄일 수 있다. 민감한 인증 정보는 Dockerfile이나 이미지 레이어에 직접 저장하지 말고 안전한 비밀 정보 관리 메커니즘(Secret Management Mechanism)을 통해 제공해야 한다.

컨테이너 이미지 레지스트리(Container Image Registry)는 Docker 이미지를 저장하고 배포하기 위한 중앙 집중식 위치를 제공한다. 공개 레지스트리(Public Registry)를 통해 개발자는 일반적으로 사용되는 기본 이미지와 소프트웨어 패키지에 접근할 수 있으며, 비공개 레지스트리(Private Registry)는 조직 내부 애플리케이션을 통제된 방식으로 배포할 수 있도록 지원한다. 레지스트리는 이미지를 한 번 구축한 후 개발, 테스트 및 운영 환경으로 승격할 수 있기 때문에 자동화된 배포 파이프라인에서 특히 유용하다. 접근 제어(Access Control), 이미지 검사(Image Scanning) 및 아티팩트 보존 정책(Artifact Retention Policy)은 저장된 이미지의 보안과 신뢰성을 유지하는 데 도움이 된다.

이미지 태그(Image Tagging)와 버전 관리는 특정 환경에 배포된 정확한 애플리케이션 버전을 식별하는 데 필요하다. \`model-api:1.2.0\`과 같은 태그는 특정 릴리스를 나타낼 수 있으며, 변경 불가능한 이미지 다이제스트(Immutable Image Digest)는 기본 이미지 콘텐츠를 더욱 정확하게 식별할 수 있는 참조를 제공한다. 추가적인 버전 관리 없이 일반적인 \`latest\` 태그를 사용하면 참조하는 이미지가 시간에 따라 변경될 수 있으므로 배포 동작을 재현하기 어려워질 수 있다. 명시적인 버전 참조는 안정적인 업데이트, 디버깅(Debugging) 및 롤백(Rollback) 절차를 지원한다.

지속적 통합 및 지속적 배포(Continuous Integration and Continuous Deployment, CI/CD) 파이프라인은 Docker 기반 모델 배포를 자동화할 수 있다. 개발자가 애플리케이션 코드나 종속성을 업데이트하면 자동화된 파이프라인은 테스트를 실행하고 컨테이너 이미지를 구축하며 취약점을 검사한 후 이미지 레지스트리에 게시할 수 있다. 이후 생성된 이미지는 통합 및 성능 평가를 위해 테스트 환경에 배포할 수 있다. 필요한 검증이 완료되면 동일한 검증 이미지를 운영 환경으로 승격할 수 있다. 이러한 방식은 수동 배포 작업을 줄이고 소프트웨어 릴리스 전반의 일관성을 향상시킨다.

머신러닝 애플리케이션이 여러 서버에서 실행되거나 다수의 컨테이너 인스턴스를 필요로 하는 경우 컨테이너 오케스트레이션(Container Orchestration)이 점점 더 중요해진다. Docker는 컨테이너를 구축하고 실행하기 위한 기본 기능을 제공하지만, 대규모 운영 환경에서는 스케줄링(Scheduling), 네트워킹, 확장 및 서비스 복구를 조정하기 위한 추가 시스템이 필요할 수 있다. Kubernetes는 이러한 목적으로 널리 사용된다. Kubernetes는 여러 컴퓨팅 노드에 걸쳐 컨테이너화된 워크로드(Containerized Workload)를 관리하며, 애플리케이션 가용성을 유지하고 워크로드를 분산하기 위한 메커니즘을 제공한다.

컨테이너화된 추론 서비스(Containerized Inference Service)의 확장은 변화하는 요청량에 애플리케이션이 대응할 수 있도록 지원한다. 수평 확장(Horizontal Scaling)은 실행 중인 컨테이너 인스턴스의 수를 늘리는 방식이며, 수직 확장(Vertical Scaling)은 기존 인스턴스에 추가적인 CPU 또는 메모리 리소스를 할당하는 방식이다. 컨테이너 오케스트레이션 플랫폼은 리소스 사용률(Resource Utilization)이나 애플리케이션별 지표를 기반으로 이러한 작업을 자동화할 수 있다. 적절한 확장 정책은 수요가 증가하는 기간에 응답 성능을 유지하면서 활동이 감소하는 기간에는 불필요한 인프라 소비를 방지하는 데 도움이 된다.

모니터링(Monitoring)은 컨테이너화된 머신러닝 애플리케이션의 신뢰성을 유지하는 데 필수적이다. 운영 모니터링에는 컨테이너 CPU 사용률, 메모리 소비량, 네트워크 활동, 재시작 빈도, 애플리케이션 오류, 추론 지연 시간(Inference Latency) 및 요청 처리량(Request Throughput)이 포함되어야 한다. 컨테이너 로그(Container Log)는 애플리케이션 실행과 장애에 관한 정보를 제공하며, 모니터링 시스템은 운영 분석을 지원하는 지표를 수집한다. 이러한 관찰 정보는 개발자가 리소스 병목 현상(Resource Bottleneck), 메모리 누수(Memory Leak), 종속성 문제 및 인프라 장애를 사용자에게 심각한 영향을 미치기 전에 식별할 수 있도록 도와준다.

컨테이너 상태 검사(Container Health Check)는 애플리케이션이 정상적으로 작동하는지 판단하는 메커니즘을 제공한다. 컨테이너 프로세스가 계속 실행 중이더라도 내부의 추론 서비스가 요청에 응답하지 못할 수 있다. 상태 검사는 정의된 명령이나 HTTP 엔드포인트를 통해 애플리케이션의 준비 상태와 운영 상태를 주기적으로 확인할 수 있다. 오케스트레이션 시스템은 이러한 검사 결과를 활용하여 컨테이너가 트래픽을 수신해야 하는지 또는 재시작해야 하는지를 결정할 수 있다. 시작 상태 검사(Startup Check), 준비 상태 검사(Readiness Check) 및 생존 상태 검사(Liveness Check)를 분리하면 모델 서빙 배포의 신뢰성을 향상시킬 수 있다.

컨테이너화는 통제된 모델 업데이트와 롤백 절차도 지원한다. 새로운 모델 버전이 출시되면 개발자는 업데이트된 모델 아티팩트와 호환되는 애플리케이션 구성 요소를 포함하는 새로운 컨테이너 이미지를 구축할 수 있다. 새로운 이미지는 기존 운영 버전을 교체하기 전에 테스트할 수 있다. 예상하지 못한 오류나 성능 저하가 발생하면 이전에 검증된 이미지로 배포를 되돌릴 수 있다. 이러한 접근 방식은 모델 업데이트와 소프트웨어 변경에 따른 운영 위험을 줄이는 데 도움이 된다.

컨테이너화는 여러 장점을 제공하지만 애플리케이션의 신뢰성이나 모든 시스템에서 동일한 실행 결과를 자동으로 보장하지는 않는다. 컨테이너는 여전히 호스트 운영체제의 기능, 사용 가능한 하드웨어, 네트워크 구성 및 외부 서비스에 의존한다. GPU 호환성, 저장소 성능, 리소스 할당 및 수치적 차이는 머신러닝 실행에 영향을 줄 수 있다. 따라서 개발자는 이미지 구축에 성공했다는 사실만으로 운영 준비가 완료되었다고 가정하지 말고 실제 배포 조건과 유사한 환경에서 컨테이너화된 애플리케이션을 검증해야 한다.

컨테이너화는 모델 개발과 표준화된 배포, 테스트, 모니터링 및 유지 관리 절차를 연결하기 때문에 더 넓은 MLOps 생명주기(MLOps Lifecycle)에서 중요한 구성 요소이다. Docker는 머신러닝 애플리케이션을 이식 가능한 실행 환경(Portable Execution Environment)으로 패키징하기 위한 실용적인 기반을 제공하며, 이미지 레지스트리와 자동화된 파이프라인은 통제된 배포와 릴리스 관리를 지원한다. 컨테이너 오케스트레이션, 보안 제어 및 운영 모니터링을 함께 활용하면 조직은 확장 가능하고 재현성이 높으며 유지 관리하기 쉬운 머신러닝 서비스를 구축할 수 있다.

## 02.06 Kubernetes Deployment [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

쿠버네티스(Kubernetes)는 컨테이너화된 애플리케이션을 배포하고, 확장하며, 관리하기 위한 컨테이너 오케스트레이션 플랫폼(Container Orchestration Platform)이다. 머신러닝 운영(Machine Learning Operations, MLOps) 환경에서 쿠버네티스는 머신러닝 모델을 안정적이고 일관된 방식으로 운영 환경에 배포할 수 있도록 지원한다. 머신러닝 애플리케이션은 일반적인 웹 애플리케이션과 달리 모델 파일, 데이터 처리 작업, 추론 서비스, GPU와 같은 특수 하드웨어를 필요로 할 수 있다. 쿠버네티스는 이러한 구성 요소를 하나의 통합된 인프라에서 관리할 수 있도록 한다.

쿠버네티스의 핵심 개념은 선언적 관리(Declarative Management)이다. 사용자는 애플리케이션이 어떤 상태로 실행되어야 하는지를 정의하고, 쿠버네티스는 실제 시스템의 상태가 해당 목표 상태와 일치하도록 지속적으로 조정한다. 예를 들어 사용자가 특정 머신러닝 추론 서비스의 복제본을 세 개 실행하도록 설정하면, 쿠버네티스는 세 개의 인스턴스가 유지되도록 관리한다. 실행 중인 인스턴스에 장애가 발생하면 새로운 인스턴스를 생성하여 원하는 상태를 복구한다. 이러한 방식은 서비스의 안정성과 자동 복구 능력을 높여 준다.

쿠버네티스 클러스터(Kubernetes Cluster)는 애플리케이션을 실행하고 관리하는 전체 컴퓨팅 환경이다. 클러스터는 컨트롤 플레인(Control Plane)과 워커 노드(Worker Node)로 구성된다. 컨트롤 플레인은 클러스터의 전체 상태를 관리하고 작업을 조정하며, 워커 노드는 실제 컨테이너와 애플리케이션을 실행한다. 이러한 구조를 통해 여러 서버의 컴퓨팅 자원을 하나의 통합된 시스템처럼 사용할 수 있다. 머신러닝 서비스는 클러스터에 분산 배치되어 다양한 컴퓨팅 자원을 활용할 수 있다.

컨트롤 플레인은 여러 핵심 구성 요소로 이루어진다. API 서버(API Server)는 쿠버네티스의 주요 통신 인터페이스로, 사용자의 요청과 클러스터 내부 구성 요소 간의 통신을 처리한다. 스케줄러(Scheduler)는 실행할 파드(Pod)를 적절한 워커 노드에 배치한다. 컨트롤러 관리자(Controller Manager)는 클러스터의 실제 상태가 사용자가 정의한 상태와 일치하도록 관리한다. etcd는 클러스터의 설정과 상태 정보를 저장하는 분산 키-값 저장소(Distributed Key-Value Store)이다. 이러한 구성 요소는 클러스터의 일관성과 운영 안정성을 유지하는 데 중요한 역할을 한다.

워커 노드에는 컨테이너를 실행하고 관리하는 구성 요소가 포함된다. kubelet은 각 노드에서 실행되는 에이전트로, 컨트롤 플레인의 지시에 따라 파드가 정상적으로 실행되도록 관리한다. 컨테이너 런타임(Container Runtime)은 컨테이너를 실제로 생성하고 실행하는 역할을 담당한다. kube-proxy는 서비스 네트워크와 관련된 통신을 처리하여 파드 간 또는 외부와의 연결을 지원한다. 이러한 구성 요소가 함께 작동하면서 쿠버네티스 클러스터는 여러 노드에 걸쳐 애플리케이션을 안정적으로 실행한다.

파드(Pod)는 쿠버네티스에서 배포할 수 있는 가장 작은 실행 단위이다. 하나 이상의 컨테이너가 파드에 포함될 수 있으며, 동일한 파드에 속한 컨테이너는 네트워크와 저장 공간을 공유할 수 있다. 일반적으로 머신러닝 추론 서비스는 하나의 파드에서 실행되며, 모델 서버와 관련된 보조 컨테이너가 함께 배치될 수도 있다. 파드는 특정 노드에서 실행되지만, 장애가 발생하거나 자원 배치가 변경되면 쿠버네티스가 새로운 파드를 생성하여 서비스를 복구할 수 있다.

디플로이먼트(Deployment)는 파드의 배포와 복제본 관리를 자동화하는 주요 리소스이다. 사용자는 실행할 컨테이너 이미지, 복제본 수, 업데이트 방식 등을 디플로이먼트에 정의한다. 쿠버네티스는 이러한 설정을 바탕으로 파드를 생성하고 유지한다. 예를 들어 머신러닝 모델을 제공하는 API 서버를 여러 개의 복제본으로 실행하면, 일부 파드에 장애가 발생하더라도 다른 파드가 요청을 계속 처리할 수 있다. 디플로이먼트는 애플리케이션의 업데이트와 확장 작업을 일관된 방식으로 수행하도록 지원한다.

레플리카셋(ReplicaSet)은 지정된 수의 파드가 항상 실행되도록 보장하는 리소스이다. 일반적으로 레플리카셋은 디플로이먼트에 의해 자동으로 관리되며, 사용자가 직접 관리하는 경우는 상대적으로 드물다. 디플로이먼트가 새로운 버전의 애플리케이션을 배포하면 새로운 레플리카셋을 생성하거나 기존 레플리카셋의 설정을 변경하여 파드 구성을 조정한다. 이를 통해 애플리케이션의 버전 관리와 복제본 유지가 체계적으로 이루어진다.

서비스(Service)는 파드에 안정적인 네트워크 접근 경로를 제공하는 리소스이다. 파드는 생성과 삭제 과정에서 IP 주소가 변경될 수 있으므로, 특정 파드의 주소를 직접 사용하는 방식은 안정적인 서비스 운영에 적합하지 않다. 서비스는 파드 집합을 하나의 논리적인 네트워크 대상으로 제공하며, 요청을 사용 가능한 파드로 전달한다. ClusterIP는 클러스터 내부에서만 접근할 수 있는 서비스를 제공하고, NodePort는 각 노드의 특정 포트를 통해 외부 접근을 허용한다. LoadBalancer는 외부 로드 밸런서와 연결하여 클러스터 외부에서 서비스에 접근할 수 있도록 한다.

인그레스(Ingress)는 HTTP 및 HTTPS 기반의 외부 요청을 클러스터 내부 서비스로 전달하는 기능을 제공한다. 인그레스 규칙을 사용하면 도메인 이름이나 URL 경로에 따라 서로 다른 서비스로 요청을 전달할 수 있다. 예를 들어 하나의 도메인에서 모델 추론 API, 관리 대시보드, 모니터링 서비스에 각각 접근하도록 구성할 수 있다. 인그레스 컨트롤러(Ingress Controller)는 이러한 규칙을 실제 네트워크 트래픽에 적용한다. 이를 통해 여러 머신러닝 서비스를 효율적으로 외부에 노출할 수 있다.

머신러닝 애플리케이션은 모델 파일, 설정값, 인증 정보와 같은 다양한 외부 데이터를 필요로 한다. 쿠버네티스는 ConfigMap과 Secret을 통해 이러한 정보를 컨테이너 이미지와 분리하여 관리할 수 있도록 한다. ConfigMap은 데이터베이스 주소나 애플리케이션 설정과 같은 일반적인 설정 정보를 저장한다. Secret은 비밀번호, API 키, 인증서 등 민감한 정보를 저장하기 위한 리소스이다. 이러한 방식은 동일한 컨테이너 이미지를 여러 환경에서 재사용하면서 환경별 설정을 유연하게 적용할 수 있도록 한다.

저장 공간 관리도 머신러닝 배포에서 중요한 요소이다. 머신러닝 모델 파일이나 처리 결과는 컨테이너가 종료되더라도 유지되어야 할 수 있다. 쿠버네티스는 Persistent Volume(PV)과 Persistent Volume Claim(PVC)을 통해 영구 저장 공간을 관리한다. Persistent Volume은 클러스터에서 사용할 수 있는 저장 공간을 나타내며, Persistent Volume Claim은 애플리케이션이 필요한 저장 공간을 요청하는 객체이다. 이러한 구조를 사용하면 파드가 재생성되더라도 모델 파일이나 기타 중요한 데이터를 지속적으로 사용할 수 있다.

네임스페이스(Namespace)는 하나의 쿠버네티스 클러스터 내에서 리소스를 논리적으로 구분하는 기능이다. 개발, 테스트, 운영 환경을 서로 다른 네임스페이스로 분리하거나, 여러 팀과 프로젝트의 리소스를 구분하여 관리할 수 있다. 예를 들어 개발 환경의 머신러닝 모델과 운영 환경의 모델을 별도의 네임스페이스에 배치하면 설정과 리소스 관리의 혼란을 줄일 수 있다. 네임스페이스는 접근 권한과 자원 할당 정책을 적용하는 데에도 유용하다.

쿠버네티스는 CPU와 메모리 사용량을 제어하기 위해 리소스 요청(Resource Requests)과 리소스 제한(Resource Limits)을 제공한다. 리소스 요청은 파드가 실행되기 위해 필요한 최소 자원량을 나타내며, 스케줄러가 적절한 노드를 선택하는 기준으로 활용된다. 리소스 제한은 컨테이너가 사용할 수 있는 최대 자원량을 지정한다. 머신러닝 추론 서비스는 모델의 크기와 요청량에 따라 상당한 메모리와 CPU를 사용할 수 있으므로, 적절한 자원 설정은 안정적인 서비스 운영에 중요하다.

자동 확장(Auto Scaling)은 서비스의 부하 변화에 따라 실행 자원을 조정하는 기능이다. 수평 파드 자동 확장(Horizontal Pod Autoscaler, HPA)은 CPU 사용률이나 메모리 사용량, 사용자 정의 지표 등을 기준으로 파드의 복제본 수를 자동으로 변경한다. 수직 파드 자동 확장(Vertical Pod Autoscaler, VPA)은 파드에 할당되는 CPU와 메모리 요청 및 제한을 조정하는 데 활용된다. 머신러닝 추론 서비스에서 요청량이 증가하면 HPA를 통해 파드 수를 늘려 처리 능력을 확장할 수 있다.

쿠버네티스는 무중단에 가까운 애플리케이션 업데이트를 지원한다. 롤링 업데이트(Rolling Update)는 기존 버전의 파드를 점진적으로 새로운 버전으로 교체하는 방식이다. 이 과정에서 모든 파드를 동시에 종료하지 않으므로 서비스 중단을 최소화할 수 있다. 새로운 버전에서 문제가 발생하면 롤백(Rollback)을 통해 이전 버전으로 복구할 수 있다. 이러한 기능은 머신러닝 모델이나 추론 서버를 업데이트할 때 서비스 가용성을 유지하는 데 도움이 된다.

파드가 정상적으로 작동하는지 확인하기 위해 쿠버네티스는 상태 점검 프로브(Health Check Probe)를 제공한다. 준비성 프로브(Readiness Probe)는 파드가 요청을 처리할 준비가 되었는지를 확인한다. 활성 상태 프로브(Liveness Probe)는 애플리케이션이 정상적으로 실행되고 있는지를 검사하며, 문제가 발생하면 컨테이너를 다시 시작하도록 할 수 있다. 시작 프로브(Startup Probe)는 초기화 시간이 긴 애플리케이션의 시작 과정을 확인하는 데 사용된다. 머신러닝 모델은 로딩과 초기화에 시간이 걸릴 수 있으므로 이러한 점검 기능을 적절히 설정하는 것이 중요하다.

머신러닝 워크로드는 일반적인 웹 애플리케이션과 달리 GPU와 같은 특수 하드웨어를 필요로 할 수 있다. 쿠버네티스는 GPU 리소스를 인식하고 파드에 할당할 수 있도록 지원한다. GPU를 사용하려면 노드에 적절한 드라이버와 장치 플러그인(Device Plugin)을 설치하고 구성해야 한다. 이후 파드의 리소스 설정에서 GPU 사용량을 지정하면 스케줄러가 GPU를 사용할 수 있는 노드에 파드를 배치한다. 이러한 기능은 대규모 모델 추론이나 머신러닝 관련 계산 작업을 효율적으로 실행하는 데 유용하다.

모델 아티팩트(Model Artifact)의 관리 역시 쿠버네티스 기반 배포에서 고려해야 할 요소이다. 모델 아티팩트에는 학습된 가중치, 모델 구조, 토크나이저, 전처리 설정, 버전 정보 등이 포함될 수 있다. 이러한 파일은 컨테이너 이미지에 포함하거나 외부 객체 저장소 및 공유 저장 공간에서 가져올 수 있다. 모델 파일을 컨테이너 이미지와 분리하면 모델 업데이트와 애플리케이션 업데이트를 독립적으로 수행할 수 있다. 다만 모델의 버전과 실행 환경을 정확하게 관리하여 배포된 모델을 재현할 수 있도록 해야 한다.

네트워크 구성과 보안도 중요한 운영 요소이다. 쿠버네티스는 파드와 서비스 간의 통신을 위한 네트워크 구조를 제공하며, 네트워크 정책(Network Policy)을 통해 특정 파드가 통신할 수 있는 대상을 제한할 수 있다. 예를 들어 외부 요청을 받는 추론 서비스만 접근을 허용하고, 내부 모델 저장소나 데이터베이스에 대한 접근은 필요한 서비스로 제한할 수 있다. 이러한 정책은 서비스 간의 불필요한 통신을 줄이고 클러스터의 보안 수준을 높이는 데 기여한다.

접근 제어를 위해 쿠버네티스는 역할 기반 접근 제어(Role-Based Access Control, RBAC)를 제공한다. RBAC는 사용자와 서비스 계정이 어떤 리소스에 대해 어떤 작업을 수행할 수 있는지를 정의한다. 역할(Role)과 클러스터 역할(ClusterRole)은 권한을 지정하며, 역할 바인딩(RoleBinding)과 클러스터 역할 바인딩(ClusterRoleBinding)은 해당 권한을 사용자나 서비스 계정에 연결한다. 머신러닝 운영 환경에서는 개발자, 운영자, 자동화 시스템에 필요한 권한만 부여하는 최소 권한 원칙(Principle of Least Privilege)을 적용하는 것이 중요하다.

운영 중인 머신러닝 서비스의 상태를 파악하려면 모니터링과 로깅이 필요하다. 쿠버네티스 환경에서는 CPU와 메모리 사용량, 파드 상태, 네트워크 트래픽, 요청 처리 시간, 오류 발생률 등을 지속적으로 관찰할 수 있다. Prometheus는 지표를 수집하고 저장하는 데 널리 사용되며, Grafana는 수집된 지표를 시각화하는 대시보드를 제공한다. 로그 시스템은 컨테이너와 애플리케이션에서 발생하는 이벤트를 수집하여 문제 분석을 지원한다. 이러한 관측 가능성(Observability)은 머신러닝 서비스의 성능과 안정성을 유지하는 데 필수적이다.

쿠버네티스는 다양한 머신러닝 플랫폼과 통합하여 사용할 수 있다. Kubeflow는 쿠버네티스 환경에서 머신러닝 워크플로를 실행하고 관리하기 위한 플랫폼이다. KServe는 머신러닝 모델을 배포하고 추론 서비스를 제공하는 기능을 지원한다. MLflow는 모델 실험, 모델 등록, 모델 버전 관리 등을 지원하며, 쿠버네티스 기반 배포 환경과 함께 사용할 수 있다. 이러한 도구를 활용하면 모델 학습부터 배포, 추론, 운영에 이르는 MLOps 워크플로를 보다 체계적으로 구성할 수 있다.

지속적 통합 및 지속적 배포(Continuous Integration and Continuous Deployment, CI/CD)는 쿠버네티스 기반 머신러닝 배포를 자동화하는 데 중요한 역할을 한다. 코드나 모델이 변경되면 CI/CD 파이프라인은 컨테이너 이미지를 빌드하고 테스트한 후, 새로운 이미지를 컨테이너 레지스트리에 저장할 수 있다. 이후 배포 설정을 업데이트하여 쿠버네티스 클러스터에 새로운 버전을 배포한다. Helm과 Kustomize는 쿠버네티스 리소스 설정을 관리하고 여러 환경에 동일한 애플리케이션을 일관되게 배포하는 데 활용할 수 있다.

보안과 운영 효율성은 쿠버네티스 환경을 설계할 때 지속적으로 고려해야 한다. 컨테이너 이미지의 취약점을 검사하고, 민감한 정보를 안전하게 관리하며, 네트워크 접근을 제한해야 한다. 또한 클러스터와 노드의 자원 사용량을 모니터링하고 불필요한 리소스를 줄여야 한다. 특히 GPU 인스턴스와 같은 고비용 컴퓨팅 자원은 사용량을 지속적으로 확인하고 적절하게 할당해야 한다. 이러한 관리 활동은 서비스의 안정성을 유지하면서 인프라 비용을 합리적으로 통제하는 데 도움이 된다.

쿠버네티스는 머신러닝 모델의 배포와 운영을 위한 강력하고 확장 가능한 기반을 제공하지만, 모든 환경에 적합한 단순한 해결책은 아니다. 클러스터 구성, 네트워크 관리, 보안 설정, 모니터링 및 장애 대응에는 전문적인 지식과 운영 경험이 필요하다. 소규모 프로젝트에서는 쿠버네티스의 복잡성이 오히려 부담이 될 수 있으며, 관리형 서비스나 더 단순한 배포 방식을 선택하는 것이 효율적일 수도 있다. 따라서 시스템의 규모와 운영 요구 사항을 고려하여 적절한 배포 방식을 결정해야 한다.

결론적으로 쿠버네티스 배포(Kubernetes Deployment)는 머신러닝 모델과 관련 서비스를 컨테이너 기반 환경에서 안정적으로 실행하고 관리할 수 있도록 지원한다. 파드와 디플로이먼트는 애플리케이션의 실행과 복제를 관리하고, 서비스와 인그레스는 네트워크 접근을 제공한다. 자동 확장, 상태 점검, 롤링 업데이트, 리소스 관리 기능은 서비스의 안정성과 확장성을 높여 준다. 여기에 모니터링, 보안, CI/CD 도구를 결합하면 머신러닝 모델의 배포와 운영을 자동화하고 지속적으로 관리할 수 있는 MLOps 인프라를 구축할 수 있다.

## 02.07 Serverless Deployment [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

서버리스 배포(Serverless Deployment)는 개발자가 기본 서버를 직접 관리하지 않고도 애플리케이션과 머신러닝 추론 서비스를 실행할 수 있도록 하는 모델 배포 방식이다. 가상 머신(Virtual Machine)이나 컨테이너 클러스터(Container Cluster)를 직접 구축하고 유지 관리하는 대신, 개발자는 애플리케이션 코드, 모델 로직, 실행 요구 사항에 집중할 수 있다. 클라우드 제공업체(Cloud Provider)는 인프라 프로비저닝(Infrastructure Provisioning), 자원 할당, 확장, 그리고 대부분의 운영 유지 관리 작업을 담당한다. 이러한 접근 방식은 인프라 관리의 복잡성을 줄이면서 머신러닝 팀이 모델을 더욱 신속하게 배포할 수 있도록 한다.

서버리스(Serverless)라는 용어가 서버가 완전히 존재하지 않는다는 의미는 아니다. 실제로 서버와 컴퓨팅 자원은 여전히 존재하지만, 클라우드 플랫폼이 해당 자원의 관리를 추상화한다. 개발자는 개별 머신을 구성하거나 운영체제를 유지 관리하거나, 모든 애플리케이션 인스턴스에 필요한 자원을 수동으로 할당할 필요가 없다. 플랫폼은 애플리케이션이 호출될 때 필요한 컴퓨팅 환경을 자동으로 제공한다. 이러한 추상화를 통해 개발팀은 일상적인 인프라 관리보다는 모델 개발과 추론 기능에 집중할 수 있다.

서버리스 배포의 주요 특징 중 하나는 자동 확장(Auto Scaling)이다. 기존 배포 환경에서는 개발자가 예상 트래픽을 추정하고 사전에 충분한 컴퓨팅 자원을 할당해야 하는 경우가 많다. 서버리스 플랫폼은 들어오는 요청에 따라 실행 인스턴스의 수를 자동으로 늘리거나 줄일 수 있다. 수요가 증가하면 추가 인스턴스가 자동으로 생성될 수 있으며, 수요가 감소하면 불필요한 인스턴스가 제거될 수 있다. 이러한 탄력성(Elasticity)은 시간에 따라 추론 작업량이 크게 달라지는 머신러닝 애플리케이션에 특히 유용하다.

또 다른 중요한 특징은 이벤트 기반 실행(Event-Driven Execution)이다. 서버리스 함수(Serverless Function)는 일반적으로 HTTP 요청, 메시지, 파일 업로드, 예약 작업 또는 클라우드 저장소의 변경과 같은 이벤트에 의해 활성화된다. 예를 들어 사용자가 애플리케이션을 통해 이미지를 제출하면, 이벤트가 서버리스 함수를 실행하여 이미지 분류를 수행하는 머신러닝 모델을 로드하거나 호출할 수 있다. 함수는 예측 결과를 반환하거나 나중에 처리할 수 있도록 저장한다. 이러한 이벤트 기반 아키텍처(Event-Driven Architecture)는 모델 추론을 다양한 애플리케이션 워크플로와 연결할 수 있도록 한다.

함수형 서비스(Function as a Service, FaaS)는 가장 일반적인 서버리스 컴퓨팅 모델 중 하나이다. FaaS는 개발자가 특정 이벤트에 반응하여 실행되는 개별 함수를 배포할 수 있도록 한다. 각 함수는 정의된 작업을 수행하며, 클라우드 제공업체가 관리하는 실행 환경에서 작동한다. MLOps 워크플로에서 함수는 입력 데이터 검증, 전처리, 모델 엔드포인트 호출 또는 예측 결과 변환과 같은 작업을 수행할 수 있다. 애플리케이션을 여러 개의 작은 함수로 분리하면 개별 구성 요소를 독립적으로 업데이트하고 유지 관리할 수 있는 모듈형 시스템을 구축할 수 있다.

서버리스 배포는 관리형 컨테이너 서비스(Managed Container Service)를 통해서도 구현할 수 있다. 기존 FaaS 플랫폼과 달리 이러한 서비스는 개발자가 기본 서버나 오케스트레이션 인프라를 직접 관리하지 않고도 완전한 컨테이너 이미지를 배포할 수 있도록 한다. 컨테이너에는 머신러닝 모델 서버, 애플리케이션 종속성, 전처리 로직 및 추론 코드가 포함될 수 있다. 클라우드 플랫폼은 컨테이너 실행, 확장 및 인프라 가용성을 관리한다. 이 접근 방식은 머신러닝 애플리케이션에 사용자 정의 런타임 환경이나 개별 함수로 패키징하기 어려운 종속성이 필요한 경우에 유용하다.

클라우드 제공업체는 작동 원리가 유사한 다양한 서버리스 플랫폼을 제공한다. AWS Lambda는 Amazon Web Services의 다른 서비스와 통합되는 함수 기반 실행 환경을 제공한다. Google Cloud Run은 들어오는 트래픽에 따라 확장할 수 있는 컨테이너 기반 애플리케이션 실행을 지원한다. Azure Functions는 Microsoft Azure 생태계 내에서 이벤트 기반 함수 실행 기능을 제공한다. 이러한 서비스는 구성 방식, 지원 런타임 및 통합 기능에서 차이가 있지만, 인프라 관리 책임을 줄인다는 공통된 목표를 가지고 있다. 적절한 플랫폼은 애플리케이션 요구 사항, 기존 클라우드 인프라 및 운영상의 제약 조건에 따라 선택해야 한다.

머신러닝 배포에서 서버리스 함수는 애플리케이션과 모델 추론 서비스 사이의 인터페이스 역할을 수행할 수 있다. HTTP 요청이 들어오면 함수가 실행되어 입력값을 검증하고 데이터를 준비한 다음, 관리형 모델 엔드포인트(Managed Model Endpoint)에 전달할 수 있다. 해당 엔드포인트는 추론을 수행하고 결과를 반환한다. 이후 함수는 결과를 적절한 형식으로 변환하여 요청한 애플리케이션에 전달할 수 있다. 이러한 분리 구조를 통해 애플리케이션 로직과 모델 실행을 독립적으로 관리할 수 있으므로 전체 시스템을 더욱 쉽게 유지 관리하고 확장할 수 있다.

서버리스 아키텍처(Serverless Architecture)는 가벼운 추론 작업을 함수 실행 환경에서 직접 처리하는 방식도 지원한다. 비교적 작은 모델은 함수에 함께 패키징하거나 실행이 시작될 때 외부 저장소에서 다운로드할 수 있다. 함수는 모델을 로드하고 입력을 처리한 다음 예측 결과를 생성한다. 이러한 접근 방식은 소규모 분류 모델, 텍스트 처리 작업 및 단순한 추천 로직에 효과적일 수 있다. 그러나 대규모 모델은 상당한 메모리, 특수 하드웨어 또는 긴 초기화 시간을 필요로 할 수 있으므로 서버리스 함수에서 직접 실행하기에는 적합하지 않을 수 있다.

머신러닝 환경에서 서버리스 배포를 고려할 때 중요한 요소 중 하나는 콜드 스타트 문제(Cold Start Problem)이다. 콜드 스타트는 플랫폼이 요청을 처리하기 전에 새로운 실행 환경을 초기화해야 하는 상황을 의미한다. 이 과정에는 자원 할당, 런타임 시작, 종속성 로드 및 모델 초기화가 포함될 수 있다. 머신러닝 애플리케이션에서는 모델 로딩 과정이 시작 시간을 크게 증가시킬 수 있다. 그 결과 첫 번째 요청은 이후 요청보다 더 높은 지연 시간을 경험할 수 있다. 콜드 스타트는 일관되게 빠른 실시간 추론이 필요한 애플리케이션에서 특히 중요하다.

콜드 스타트로 인한 오버헤드(Overhead)를 줄이기 위해 여러 가지 전략을 사용할 수 있다. 개발자는 불필요한 종속성을 제거하고, 경량 컨테이너 이미지를 사용하며, 모델 로딩을 최적화하고, 적절한 런타임 환경을 선택할 수 있다. 일부 플랫폼은 요청이 도착하기 전에 실행 환경을 미리 유지하는 프로비저닝된 동시성(Provisioned Concurrency)이나 최소 인스턴스(Minimum Instances) 설정을 제공한다. 이러한 기능은 응답 시간의 일관성을 개선할 수 있지만 운영 비용을 증가시킬 수 있다. 양자화(Quantization)와 저정밀도 연산(Reduced Precision)과 같은 모델 최적화 기법도 메모리 요구량과 초기화 시간을 줄이는 데 도움이 된다.

실행 시간과 자원 제한도 고려해야 한다. 서버리스 플랫폼은 일반적으로 함수 실행 시간, 메모리 할당량, 임시 저장 공간 및 사용 가능한 컴퓨팅 자원에 제한을 둔다. 이러한 제약은 짧은 시간에 완료되는 작업에는 적합하지만, 장시간 실행되는 모델 추론이나 대규모 데이터 처리에는 적합하지 않을 수 있다. 개발자는 서버리스 아키텍처를 선택하기 전에 모델의 예상 실행 시간과 자원 소비량을 평가해야 한다. 워크로드가 플랫폼의 제한을 초과하는 경우에는 관리형 컨테이너 서비스나 전용 추론 인프라가 더 적절한 해결책이 될 수 있다.

비용 효율성(Cost Efficiency)은 서버리스 배포의 주요 장점 중 하나이다. 기존 인프라에서는 애플리케이션에 요청이 거의 없거나 전혀 없더라도 서버가 계속 할당되어 있기 때문에 비용이 발생할 수 있다. 서버리스 플랫폼은 실제 실행 시간, 할당된 자원 또는 요청량을 기준으로 비용을 청구하는 경우가 많다. 이러한 사용량 기반 과금(Pay-per-Use) 모델은 트래픽이 불규칙하거나 예측하기 어려운 애플리케이션의 비용을 줄일 수 있다. 그러나 요청이 빈번하거나 실행 시간이 길고, 메모리 할당량이 크거나 인스턴스가 지속적으로 활성화되어 있으면 비용이 증가할 수 있다. 따라서 서버리스 배포가 모든 상황에서 자동으로 더 저렴해지는 것은 아니다.

모델 아티팩트(Model Artifact) 관리도 서버리스 MLOps에서 중요한 부분이다. 배포된 모델은 학습된 가중치, 설정 파일, 토크나이저(Tokenizer), 전처리 구성 요소 및 관련 메타데이터로 구성될 수 있다. 이러한 아티팩트는 실행 환경에서 사용할 수 있도록 저장하고 제공해야 한다. 개발자는 크기가 작은 아티팩트를 함수와 함께 패키징하거나, 더 큰 파일을 클라우드 객체 저장소(Cloud Object Storage)에서 가져올 수 있다. 모델 아티팩트를 애플리케이션 코드와 분리하면 전체 애플리케이션을 다시 빌드하지 않고도 모델을 업데이트하기가 쉬워진다. 또한 추론 과정에서 올바른 모델을 사용하고 문제가 발생했을 때 이전 버전을 복원할 수 있도록 모델 버전 관리(Model Versioning)를 수행해야 한다.

머신러닝 애플리케이션은 특수 라이브러리와 런타임 환경에 의존하는 경우가 많으므로 종속성 관리(Dependency Management)가 필수적이다. 모델은 특정 버전의 Python, 머신러닝 프레임워크, 수치 연산 라이브러리 또는 시스템 패키지를 필요로 할 수 있다. 이러한 종속성은 서버리스 플랫폼과 호환되어야 한다. 컨테이너 기반 서버리스 배포는 개발자가 컨테이너 이미지 내부에 종속성을 정의할 수 있으므로 실행 환경을 더 세밀하게 제어할 수 있다. 함수 기반 배포에서는 종속성 패키징, 런타임 구성 및 패키지 크기를 신중하게 관리해야 할 수 있다.

보안(Security)은 서버리스 배포의 전체 생명주기에서 고려해야 한다. 함수는 모델 아티팩트, 데이터베이스, 메시지 큐 및 기타 클라우드 자원에 접근하는 경우가 많다. 인증(Authentication) 및 권한 부여(Authorization) 메커니즘을 사용하여 각 함수가 해당 작업에 필요한 자원에만 접근할 수 있도록 해야 한다. 자격 증명과 API 키는 소스 코드나 컨테이너 이미지에 직접 포함하지 말고 관리형 비밀 정보 서비스(Managed Secret Service)에 저장해야 한다. 또한 공개적으로 접근할 수 있는 추론 엔드포인트는 잘못된 형식이나 악의적인 요청을 받을 수 있으므로 입력값 검증(Input Validation)이 중요하다. 안전한 통신, 접근 로그 및 적절한 네트워크 제한은 머신러닝 서비스와 관련 데이터를 보호하는 데 도움이 된다.

모니터링(Monitoring)과 로깅(Logging)은 서버리스 모델 운영에 대한 가시성을 제공한다. 개발자는 함수 호출 횟수, 실행 시간, 메모리 사용량, 오류 및 요청 지연 시간을 관찰해야 한다. 머신러닝 애플리케이션에서는 예측 품질, 입력 데이터의 특성 및 모델 관련 오류를 모니터링하는 것도 중요하다. 클라우드 모니터링 서비스는 실행 지표와 애플리케이션 로그를 수집할 수 있으며, 분산 추적 도구(Tracing Tool)는 여러 함수와 외부 서비스에 걸쳐 발생하는 지연을 파악하는 데 도움이 된다. 이러한 관측 정보는 문제 해결, 성능 최적화 및 운영 의사결정을 지원한다.

서버리스 배포는 자동화된 지속적 통합 및 지속적 배포(Continuous Integration and Continuous Deployment, CI/CD) 파이프라인과 통합할 수 있다. 애플리케이션 코드나 모델 아티팩트가 변경되면 자동화 파이프라인은 테스트를 실행하고 배포 패키지 또는 컨테이너 이미지를 빌드한 다음 업데이트된 버전을 게시할 수 있다. 이후 배포 프로세스는 해당 서버리스 함수 또는 컨테이너 서비스의 버전을 업데이트한다. 자동화된 검증은 변경 사항이 운영 환경에 적용되기 전에 종속성 충돌, 잘못된 설정 및 애플리케이션 오류를 발견하는 데 도움이 된다. 버전 관리 배포와 통제된 릴리스 전략을 함께 사용하면 머신러닝 서비스 업데이트와 관련된 위험을 더욱 줄일 수 있다.

더 복잡한 머신러닝 애플리케이션에서는 서버리스 함수를 관리형 서비스 및 워크플로 오케스트레이션 도구(Workflow Orchestration Tool)와 결합할 수 있다. 데이터 업로드 이벤트가 전처리 작업을 시작하고, 이후 모델 추론과 결과 저장 작업으로 이어질 수 있다. 서로 다른 함수가 데이터 검증, 변환, 예측 및 알림 작업을 각각 처리할 수 있다. 워크플로 오케스트레이션 서비스는 이러한 작업의 실행 순서를 조정하고 재시도 및 오류 처리를 관리할 수 있다. 이러한 설계를 활용하면 개발자는 상시 실행되는 애플리케이션 서버를 직접 유지 관리하지 않고도 확장 가능한 머신러닝 파이프라인을 구축할 수 있다.

서버리스 배포는 트래픽 변동이 크거나 이벤트 기반 처리가 필요하고, 비교적 짧은 실행 시간으로 완료되는 추론 작업에 특히 적합하다. 대표적인 사례로는 파일 업로드에 따라 실행되는 문서 분류, 간헐적인 사용자 요청을 처리하는 이미지 인식, 자동화된 텍스트 분석, 불규칙한 수요를 가진 애플리케이션에서 사용하는 예측 서비스 등이 있다. 또한 메타데이터 추출, 입력 데이터 검증 및 알림 처리와 같은 백그라운드 작업에도 활용할 수 있다. 이러한 워크로드는 자동 확장과 인프라 관리 부담 감소의 이점을 얻을 수 있다.

그러나 서버리스 배포에는 신중하게 평가해야 할 한계도 존재한다. 대규모 언어 모델(Large Language Model)과 기타 연산 집약적인 모델은 일반적인 서버리스 함수가 제공하는 것보다 더 많은 메모리, 긴 실행 시간 또는 GPU 자원을 필요로 할 수 있다. 콜드 스타트는 예측하기 어려운 지연 시간을 발생시킬 수 있으며, 실행 제한은 복잡한 추론 작업을 제약할 수 있다. 또한 지속적인 프로세스나 장시간 연결에 크게 의존하는 애플리케이션은 함수 기반 아키텍처와 자연스럽게 맞지 않을 수 있다. 이러한 경우에는 전용 모델 서빙 플랫폼(Model Serving Platform)이나 관리형 컨테이너 환경이 더 나은 제어 기능을 제공할 수 있다.

하이브리드 배포 전략(Hybrid Deployment Strategy)은 이러한 한계 중 일부를 해결할 수 있다. 경량 서버리스 함수는 요청을 수신하고 사용자를 인증하며 입력값을 검증한 다음, 추론 작업을 전용 모델 서빙 엔드포인트(Dedicated Model Serving Endpoint)로 전달할 수 있다. 실제 모델은 관리형 컨테이너 플랫폼이나 GPU 전용 인프라에서 실행할 수 있다. 이러한 구성은 서버리스 실행 환경의 유연성과 전용 추론 서비스의 연산 능력을 결합한다. 또한 애플리케이션 구성 요소를 개별 워크로드 요구 사항에 따라 독립적으로 확장할 수 있도록 한다.

안정적인 서버리스 운영을 위해서는 적절한 장애 처리 메커니즘(Failure Handling Mechanism)이 필요하다. 함수는 일시적인 네트워크 문제, 외부 서비스의 가용성 저하, 잘못된 입력값 또는 자원 부족으로 인해 실패할 수 있다. 재시도 정책(Retry Policy)은 일시적인 오류가 발생했을 때 작업을 자동으로 다시 수행할 수 있으며, 데드 레터 큐(Dead-Letter Queue)는 정상적으로 처리되지 못한 메시지를 보존할 수 있다. 또한 동일한 이벤트가 두 번 이상 전달될 수 있으므로 멱등성 함수 설계(Idempotent Function Design)가 중요하다. 반복 실행으로 인해 의도하지 않은 중복 작업이 발생하지 않도록 보장하면 이벤트 기반 머신러닝 워크플로의 신뢰성을 높일 수 있다.

결론적으로 서버리스 배포(Serverless Deployment)는 기본 서버 인프라를 직접 관리하지 않고 머신러닝 애플리케이션을 운영할 수 있는 유연한 접근 방식을 제공한다. 자동 확장, 이벤트 기반 실행, 관리형 런타임 환경 및 사용량 기반 과금은 다양한 추론 및 데이터 처리 워크로드에 적합한 장점을 제공한다. 동시에 콜드 스타트, 실행 제한, 종속성 요구 사항 및 연산 자원 제약을 시스템 설계 단계에서 고려해야 한다. 적절한 서버리스 서비스를 선택하고 모델 저장소, 모니터링, 보안 및 CI/CD 파이프라인과 통합하면 조직은 효율적이고 유지 관리가 용이한 MLOps 배포 환경을 구축할 수 있다.

## 02.08 Edge Deployment [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

모니터링(Monitoring)은 배포된 머신러닝 시스템(Machine Learning System)이 지속적으로 안정적으로 작동하고 유용한 예측 결과를 생성하는지 확인하는 데 도움을 주기 때문에 MLOps 생명주기(MLOps Lifecycle)의 필수적인 구성 요소이다. 모델 개발과 배포만으로 장기적인 성능이 보장되는 것은 아니다. 모델이 실제 데이터를 처리하기 시작하면 사용자 행동, 운영 환경, 인프라, 입력 데이터의 특성이 변화하면서 예측 결과에 영향을 미칠 수 있다. 모니터링은 이러한 상황을 지속적으로 파악하고 적시에 운영상의 의사결정을 내릴 수 있도록 지원한다.

머신러닝 모니터링(Machine Learning Monitoring)은 프로덕션 운영 전반에서 모델, 데이터 파이프라인(Data Pipeline), 애플리케이션, 지원 인프라의 동작을 관찰하는 작업이다. 기존 소프트웨어 모니터링(Software Monitoring)은 일반적으로 애플리케이션 가용성(Availability), 응답 시간(Response Time), 오류율(Error Rate), 자원 소비(Resource Consumption)에 중점을 둔다. 머신러닝 시스템은 이러한 운영 지표뿐만 아니라 예측 품질, 입력 데이터의 특성, 모델 동작의 변화와 관련된 추가적인 관찰도 필요하다. 이러한 관점을 결합하면 AI 서비스 전체의 상태를 종합적으로 평가할 수 있다.

모니터링의 중요한 목적 중 하나는 배포된 모델이 기대되는 성능 요구사항을 지속적으로 충족하는지 확인하는 것이다. 모델은 개발 및 검증 단계에서 우수한 성능을 보이더라도 배포 이후에는 신뢰성이 낮은 예측 결과를 생성할 수 있다. 이러한 현상은 프로덕션 데이터가 학습 데이터와 다르거나 모델이 작동하는 환경이 변화하기 때문에 발생할 수 있다. 지속적인 모니터링은 이러한 문제로 인해 심각한 비즈니스 또는 운영상의 결과가 발생하기 전에 문제를 발견하도록 돕는다.

모델 성능 모니터링(Model Performance Monitoring)은 배포된 모델이 생성하는 예측 결과의 품질을 평가하는 데 중점을 둔다. 애플리케이션의 유형에 따라 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-score), 평균 절대 오차(Mean Absolute Error), 평균 제곱근 오차(Root Mean Squared Error) 등이 주요 평가 지표로 사용될 수 있다. 분류 시스템(Classification System)과 회귀 시스템(Regression System)은 서로 다른 평가 방식을 필요로 한다. 하나의 측정값만으로 모델의 품질이나 예측 오류가 실제 환경에 미치는 영향을 충분히 설명하지 못할 수 있으므로 적절한 지표를 선택하는 것이 중요하다.

많은 프로덕션 환경에서는 각 예측에 대한 정답이 즉시 제공되지 않는다. 예를 들어 사기 탐지 모델(Fraud Detection Model)은 의심스러운 거래를 식별할 수 있지만, 해당 거래가 실제 사기인지 확인하는 데 며칠 또는 몇 주가 걸릴 수 있다. 마찬가지로 수요 예측 모델(Demand Forecasting Model)은 실제 판매 정보가 확보되기 전에 예측 결과를 생성한다. 따라서 모니터링 시스템은 실제 결과를 확보할 수 있는 시점에 기존 예측 정보와 연결하여 평가할 수 있도록 지연된 성능 평가(Delayed Evaluation)를 지원해야 한다.

예측 품질(Prediction Quality)은 비즈니스 목표와 연관하여 평가해야 한다. 전체 정확도가 높은 모델이라도 중요한 고객 그룹이나 특정 운영 조건에서는 성능이 낮을 수 있다. 의료 애플리케이션에서는 중요한 질환을 놓치는 오류가 불필요한 경고를 발생시키는 오류보다 더 큰 영향을 미칠 수 있다. 금융 애플리케이션에서는 거짓 양성(False Positive)과 거짓 음성(False Negative) 예측이 서로 다른 비용을 발생시킬 수 있다. 따라서 모니터링은 기술적 지표와 의사결정 임계값(Decision Threshold), 실제 환경에서 발생하는 결과 사이의 관계를 고려해야 한다.

데이터 드리프트 감지(Data Drift Detection)는 또 다른 중요한 모니터링 활동이다. 데이터 드리프트(Data Drift)는 프로덕션에서 유입되는 데이터의 통계적 특성이 모델 학습이나 검증에 사용된 데이터와 달라지는 현상을 의미한다. 이러한 변화는 특성 분포(Feature Distribution), 수치 범위(Numerical Range), 범주형 데이터의 빈도(Categorical Frequency), 결측값(Missing Value) 또는 기타 입력 데이터의 특성에서 발생할 수 있다. 예를 들어 소매 수요 예측 모델은 계절에 따라 서로 다른 구매 패턴을 입력 데이터로 받을 수 있다. 이러한 변화를 모니터링하면 프로덕션 입력 데이터가 개발 단계에서 사용한 가정과 일치하는지 판단하는 데 도움이 된다.

개념 드리프트(Concept Drift)는 입력 변수와 목표 결과 사이의 관계가 변화하는 현상을 의미한다는 점에서 데이터 드리프트와 다르다. 입력 데이터의 전반적인 분포가 비교적 안정적으로 유지되더라도 입력값이 의미하는 관계는 달라질 수 있다. 예를 들어 고객의 구매 행동은 경제 상황, 마케팅 전략, 제품 공급 상태의 변화에 따라 다르게 나타날 수 있다. 과거의 관계를 기반으로 학습된 모델은 이러한 관계가 더 이상 현재 상황을 반영하지 못할 때 점차 정확도가 낮아질 수 있다.

데이터 드리프트와 개념 드리프트는 독립적으로 발생하거나 동시에 나타날 수 있다. 입력 데이터 분포의 변화가 반드시 모델 성능 저하를 의미하는 것은 아니며, 전체 입력 데이터 분포에 뚜렷한 변화가 나타나지 않더라도 개념 드리프트가 발생할 수 있다. 따라서 효과적인 모니터링을 위해서는 여러 유형의 증거를 함께 살펴보아야 한다. 통계적 비교를 통해 입력 데이터의 변화를 식별하고, 성능 평가와 실제 결과 분석을 통해 모델의 예측 관계가 여전히 유효한지 판단할 수 있다.

모니터링에는 체계적인 로그 및 메트릭 수집(Log and Metrics Collection)도 필요하다. 로그(Logs)는 애플리케이션과 모델 실행 과정에서 발생하는 이벤트를 기록한다. 여기에는 서비스 초기화, 예측 요청, 처리 실패, 설정 변경, 예상하지 못한 예외 상황 등이 포함된다. 메트릭(Metrics)은 시간에 따른 시스템 동작을 수치로 측정한 정보이다. 요청량(Request Volume), 추론 지연 시간(Inference Latency), CPU 사용률, 메모리 소비량, 예측 빈도, 오류율, 모델별 통계 등이 대표적인 예다. 로그와 메트릭을 함께 활용하면 운영 분석과 문제 해결에 필요한 정보를 확보할 수 있다.

수집 과정은 운영 의사결정을 지원하는 정보를 유지하면서 불필요한 처리 부담을 최소화하도록 설계해야 한다. 모든 예측에 대한 모든 세부 정보를 기록하면 특히 요청량이 많은 애플리케이션에서 상당한 저장 및 처리 비용이 발생할 수 있다. 조직은 구조화된 로깅(Structured Logging), 샘플링(Sampling), 집계(Aggregation), 보존 정책(Retention Policy)을 활용하여 수집되는 정보의 양을 관리할 수 있다. 또한 적절한 접근 제어(Access Control)와 데이터 처리 절차를 통해 민감한 정보를 보호하거나 수집 대상에서 제외해야 한다.

경고 및 알림 체계(Alerting and Notification)는 모니터링 측정값이 비정상적인 상태를 나타낼 때 운영팀이 대응할 수 있도록 지원한다. 추론 지연 시간이 허용 가능한 임계값을 초과하거나, 예측 오류가 증가하거나, 서비스에 장애가 발생하거나, 입력 데이터가 크게 변화하면 경고가 생성될 수 있다. 경고는 이메일, 메시징 플랫폼(Messaging Platform), 사고 관리 시스템(Incident Management System) 또는 기타 알림 채널을 통해 전달할 수 있다. 효과적으로 설계된 경고 시스템은 중요한 모니터링 이벤트를 명확한 대응 절차와 연결한다.

경고 임계값(Alert Threshold)은 지나치게 민감하게 설정하면 과도한 알림이 발생할 수 있으므로 신중하게 선택해야 한다. 잘못된 경고(False Alarm)가 반복되면 엔지니어가 실제 사고를 식별하기 어려워지는 경고 피로(Alert Fatigue)가 발생할 수 있다. 반대로 임계값이 지나치게 느슨하면 심각한 문제를 발견하는 시점이 늦어질 수 있다. 모니터링 시스템은 고정 임계값(Fixed Threshold), 통계적 기준선(Statistical Baseline), 고급 이상 탐지(Anomaly Detection) 기법을 활용하여 비정상적인 동작을 식별할 수 있다. 애플리케이션 요구사항과 운영 조건이 변화함에 따라 임계값도 정기적으로 검토해야 한다.

시각화 대시보드(Visualization Dashboard)는 모델과 인프라의 동작 상태를 중앙에서 확인할 수 있는 환경을 제공한다. 대시보드에는 성능 지표, 예측 분포, 요청량, 데이터 품질 지표, 자원 사용률, 경고 이력 등을 표시할 수 있다. 시계열 차트(Time-Series Chart)는 점진적인 변화, 갑작스러운 장애, 반복적인 패턴을 식별하는 데 도움을 준다. 대시보드를 활용하면 모델 버전, 배포 환경, 고객 세그먼트(Customer Segment) 간의 성능도 비교할 수 있다. 효과적인 시각화는 복잡한 모니터링 정보를 쉽게 이해하도록 하며 기술팀과 비즈니스팀 간의 의사소통을 지원한다.

모니터링 대시보드는 사용 목적과 대상 사용자에 따라 정보를 제공해야 한다. 머신러닝 엔지니어(Machine Learning Engineer)는 특성 분포, 예측 신뢰도(Prediction Confidence), 모델 평가 지표에 관한 상세한 정보를 필요로 할 수 있다. 인프라 엔지니어(Infrastructure Engineer)는 CPU 사용량, 메모리 소비량, 네트워크 활동, 서비스 가용성에 집중할 수 있다. 비즈니스 이해관계자(Business Stakeholder)는 예측 결과, 운영 효율성, 모델 기반 의사결정의 영향에 더 많은 관심을 가질 수 있다. 이러한 다양한 역할에 맞추어 정보를 구성하면 모니터링의 실질적인 활용 가치를 높일 수 있다.

설명 가능성 및 디버깅(Explainability and Debugging) 역시 머신러닝 모니터링의 중요한 부분이다. 모델이 예상하지 못한 예측 결과를 생성하면 엔지니어는 어떤 입력 특성이 해당 결과에 영향을 주었는지, 그리고 그 결과가 기술적인 문제 때문인지 데이터의 정상적인 변화 때문인지 조사해야 한다. 설명 가능성 기법(Explainability Technique)은 특성 중요도(Feature Importance)와 개별 예측의 동작에 관한 정보를 제공할 수 있다. 이러한 분석 결과는 팀이 모델의 의사결정을 이해하고 오류를 조사하며 성능 저하의 잠재적인 원인을 파악하는 데 도움을 준다.

프로덕션 모델의 디버깅(Debugging)은 예측 결과만 확인하는 것으로 충분하지 않다. 엔지니어는 입력 데이터 수집, 전처리(Preprocessing), 특성 변환(Feature Transformation), 모델 실행, 결과 생성에 이르는 전체 처리 과정을 추적해야 할 수 있다. 잘못된 전처리, 누락된 특성, 일관되지 않은 데이터 유형, 설정 오류 등은 모두 예측 결과에 영향을 미칠 수 있다. 관련 메타데이터(Metadata), 모델 버전, 타임스탬프(Timestamp), 실행 정보를 기록하면 문제를 재현하고 원인을 식별하기가 쉬워진다.

모니터링은 모델 자체뿐만 아니라 머신러닝 서비스를 지원하는 인프라까지 포함해야 한다. 모델을 독립적으로 테스트했을 때 정확한 예측을 생성하더라도 서버 장애, 메모리 고갈, 네트워크 중단, 데이터베이스 문제로 인해 서비스를 이용할 수 없게 될 수 있다. 인프라 모니터링(Infrastructure Monitoring)은 이러한 상황을 식별하고 모델과 관련된 문제를 애플리케이션 또는 플랫폼의 장애와 구분하는 데 도움을 준다. 이러한 구분은 적절한 대응 방법을 선택하고 불필요한 모델 변경을 방지하는 데 필수적이다.

모델 버전 추적(Model Version Tracking)도 필요한 모니터링 활동이다. 프로덕션 시스템에서는 테스트, 점진적 배포(Gradual Rollout), A/B 테스트(A/B Testing)를 위해 여러 모델 버전이 동시에 실행될 수 있다. 모니터링 시스템은 각 예측을 생성한 모델 버전을 기록하고 성능 측정값을 해당 모델 아티팩트(Model Artifact)와 연결해야 한다. 이를 통해 모델 버전 간의 성능을 비교하고, 예상하지 못한 차이를 조사하며, 새롭게 배포된 모델이 이전 모델보다 우수한 성능을 보이는지 판단할 수 있다.

모니터링 정보는 지속적 학습(Continuous Learning)과 모델 개선(Model Improvement)에도 활용할 수 있다. 성능 저하나 중요한 데이터 변화가 감지되면 조직은 그 원인을 조사하고 추가 학습 데이터를 수집하거나 모델을 재학습해야 할 수 있다. 그러나 모니터링 신호만으로 검증 절차 없이 모델을 자동으로 교체해서는 안 된다. 새로운 모델은 프로덕션에 배포하기 전에 적절한 데이터셋과 운영 기준을 사용하여 평가해야 한다.

모니터링 과정 전반에서는 개인정보 보호(Privacy)와 보안(Security)을 고려해야 한다. 로그와 예측 기록에는 개인 정보, 기밀 비즈니스 데이터, 민감한 운영 정보가 포함될 수 있다. 조직은 모니터링에 필요한 정보만 수집하고, 승인된 담당자에게만 접근을 허용하며, 적절한 보존 및 암호화 정책을 적용해야 한다. 모니터링 플랫폼 자체도 보호해야 한다. 해당 플랫폼에는 시스템 아키텍처, 애플리케이션 동작, 모델 운영에 관한 중요한 정보가 포함될 수 있기 때문이다.

신뢰할 수 있는 모니터링 전략을 구축하려면 명확하게 정의된 책임과 운영 절차가 필요하다. 팀은 어떤 메트릭이 중요한지, 어떤 조건에서 조사가 필요한지, 누가 경고를 수신하는지, 사고를 어떤 방식으로 해결할 것인지 결정해야 한다. 모니터링 설정은 임시적인 개발 환경 설정으로 취급하지 않고 전체 MLOps 워크플로(MLOps Workflow)의 일부로 유지해야 한다. 정기적인 검토를 통해 모니터링 체계가 변화하는 애플리케이션 요구사항, 모델 특성, 프로덕션 위험을 지속적으로 반영하도록 관리할 수 있다.

결론적으로 모니터링은 배포 이후에도 안정적인 머신러닝 시스템을 유지하는 데 필요한 지속적인 가시성(Visibility)을 제공한다. 모니터링은 모델 성능 평가, 데이터 및 개념 드리프트 감지, 로그 및 메트릭 수집, 경고, 시각화, 설명 가능성, 디버깅을 하나의 통합된 운영 프로세스로 연결한다. 예측 동작과 인프라 상태를 함께 관찰함으로써 조직은 문제를 식별하고 원인을 조사하며 모델 유지보수와 개선에 관한 합리적인 의사결정을 내릴 수 있다. 따라서 효과적인 모니터링은 신뢰할 수 있고 안정적이며 지속적으로 유지관리할 수 있는 MLOps 환경을 구축하기 위한 기본적인 요구사항이다.
