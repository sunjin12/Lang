# LangGraph 입문: AI 에세이 작성 및 피드백 루프 (Writer-Critique Loop) 설계서

이 문서는 LangChain과 LangGraph의 핵심 개념(State, Node, Edge, Conditional Edge, LCEL)을 2시간 내에 효율적으로 학습할 수 있도록 설계된 미니 프로젝트의 기술 명세서입니다.

---

## 1. 프로젝트 개요
- **목표**: 사용자가 제공한 글의 주제를 가지고 초안 작성(Writer) → 피드백(Critic) → 피드백 반영 수정(Rewriter) 과정을 거치는 에이전트 순환 루프 구축
- **학습 핵심 개념**:
  - **State**: 그래프가 순환하는 동안 유지되는 전역 상태 데이터 관리
  - **Node**: LLM 호출, 데이터 변환 등을 담당하는 워크플로우 단위
  - **Edge**: 노드 간의 실행 순서 제어
  - **Conditional Edge**: 조건식(평가 점수, 횟수 초과 등)에 따라 다음 노드를 유동적으로 결정하는 분기 처리
  - **LCEL (LangChain Expression Language)**: 프롬프트 + LLM + 파서의 간결한 결합 체인 구성
- **대상 LLM**: DeepSeek API (OpenAI 호환 규격 활용)
- **개발 환경**: Jupyter Notebook (`essay_critic.ipynb`)

---

## 2. 시스템 아키텍처 및 상태(State) 명세

### 2.1. 워크플로우 다이어그램 (Workflow Diagram)
```mermaid
stateDiagram-v2
    [*] --> WriteDraft : 시작 (topic 전달)
    WriteDraft --> EvaluateDraft : 초안 작성 완료
    EvaluateDraft --> IsApproved : 통과 여부 검사 (Conditional Edge)
    IsApproved --> RewriteDraft : 개선 필요 (is_approved == False)
    RewriteDraft --> EvaluateDraft : 수정 에세이 제출 (순환)
    IsApproved --> [*] : 최종 통과 (is_approved == True 또는 최대 시도 3회 초과)
```

### 2.2. 공유 상태 (State Definition)
노드들이 입출력 데이터로 공유하며 수정하는 상태 구조입니다. 파이썬 `TypedDict` 형태로 구현됩니다.

```python
from typing import TypedDict

class EssayState(TypedDict):
    topic: str              # 작성할 글의 주제
    draft: str              # 현재 작성되거나 수정된 에세이 본문
    critique: str           # 심사위원(Critic)의 피드백 내용
    revision_number: int    # 에세이가 수정된 누적 횟수 (초기값: 0)
    is_approved: bool       # 최종 승인 완료 여부
```

---

## 3. 컴포넌트(노드) 및 프롬프트 명세

### 3.1. Write Draft Node (작성자)
- **역할**: `topic`을 기반으로 에세이 초안을 처음 작성합니다.
- **프롬프트**:
  ```text
  당신은 전문 수필가입니다. 다음 주제에 대해 독자를 설득할 수 있는 짧은 글을 3문단으로 작성해 주세요.
  주제: {topic}
  답변에는 에세이 본문만 포함해야 합니다.
  ```

### 3.2. Evaluate Draft Node (평가자)
- **역할**: `draft` 본문을 읽고 평가합니다. 논리적 일관성과 매끄러운 표현을 충족할 시 `[APPROVED]` 문구를 최종 피드백에 포함시킵니다. 만족하지 못하면 구체적인 피드백만 반환합니다.
- **상태 업데이트**:
  - LLM의 답변에 `[APPROVED]`가 들어가면 `is_approved = True`로 설정
  - 그렇지 않으면 `is_approved = False`, `critique` 필드에 LLM의 피드백 문자열 저장
- **프롬프트**:
  ```text
  당신은 글쓰기 심사위원입니다. 다음 글을 평가하고 피드백을 제공하세요.
  글: {draft}

  [평가 기준]
  1. 주제가 명확히 드러나며 논리적으로 일관성이 있는가?
  2. 표현이 매끄럽고 설득력이 있는가?

  모든 기준에 만족하면 피드백의 맨 마지막에 반드시 '[APPROVED]' 단어를 포함해 주세요.
  불만족스럽다면 구체적으로 어떤 부분을 수정해야 할지 피드백만 남겨주세요.
  ```

### 3.3. Rewrite Draft Node (수정자)
- **역할**: 기존 `draft`와 피드백(`critique`)을 참조하여 더 나은 에세이를 재작성합니다.
- **상태 업데이트**: `revision_number`를 1 증가시킵니다.
- **프롬프트**:
  ```text
  당신은 전문 교정 작가입니다. 이전 에세이를 아래의 피드백에 맞춰 전면 수정해 주세요.
  이전 에세이: {draft}
  피드백: {critique}

  피드백이 반영되어 개선된 완성도 높은 에세이 본문만 다시 작성해 주세요.
  ```

---

## 4. 제어 및 조건부 라우팅 (Routing Logic)

평가 노드(`EvaluateDraft`) 이후 그래프 엔진이 호출하는 라우팅 함수는 다음과 같습니다.
- **함수명**: `should_continue`
- **로직**:
  - 만약 `state["is_approved"]`가 `True` 이거나, `state["revision_number"]`가 `3` 이상이면 `__end__` (종료 노드)로 라우팅합니다.
  - 그렇지 않으면 `rewrite_draft` 노드로 보냅니다.

---

## 5. 단계별 학습 마일스톤

2시간 안에 완성하기 위해 다음과 같이 4개의 마일스톤으로 나누어 코딩을 실습합니다.

1. **마일스톤 1 (15분)**: 패키지 설치 및 가상환경 세팅, `.env` 파일을 로딩하여 DeepSeek 연동 테스트 (`ChatOpenAI` 클래스 사용)
2. **마일스톤 2 (25분)**: LCEL을 사용하여 단일 체인 3개(Writer Chain, Critic Chain, Rewriter Chain) 구현 및 각각 테스트
3. **마일스톤 3 (40분)**: `langgraph.graph` 모듈을 사용해 `StateGraph` 정의, 노드 등록, 엣지(Edge) 및 조건부 엣지(Conditional Edge) 연결
4. **마일스톤 4 (40분)**: 완성된 그래프를 쥬피터 노트북 내에 Mermaid 다이어그램으로 가시화하고, 예시 주제로 전체 루프를 가동하여 중간 과정(`state` 로그) 디버깅 및 분석

---

## 6. 예외 처리 및 검증 계획

- **API 연결 실패**: 가상환경 실행 시 `.env` 환경 변수가 유실되어 API 통신에 실패하는 경우에 대비하여 명확한 오류 핸들링 코드를 추가합니다.
- **무한 루프 방지**: 조건부 엣지(`should_continue`)에서 `revision_number` 상한선(3회)을 설정하여, LLM의 평가가 통과하지 못하더라도 최대 3회 이내에 강제 종료되도록 무장합니다.
