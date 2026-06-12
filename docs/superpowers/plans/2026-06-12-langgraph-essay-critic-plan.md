# LangGraph Essay Critic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LangChain과 LangGraph를 활용하여 사용자가 입력한 주제에 대한 AI 에세이 작성, 피드백, 그리고 순환 보완 교정을 수행하는 완전한 동작형 워크플로우를 구축합니다.

**Architecture:** 핵심 비즈니스 로직(State 정의, Node 구현, Graph 결합)을 파이썬 파일(`essay_critic.py`)에 먼저 모듈화하여 `pytest`로 검증하며 빌드하고, 최종적으로 Jupyter Notebook(`essay_critic.ipynb`)에서 그래프를 시각화하고 최종 사용자 인터페이스 형태로 테스트하는 2단계 아키텍처를 취합니다.

**Tech Stack:** Python, LangChain Core, LangChain OpenAI (DeepSeek 연동용), LangGraph, Pytest, Python-dotenv, Ipykernel, Grandalf

---

### Task 1: 환경 설정 및 의존성 설치

**Files:**
- Create: `requirements.txt`
- Create: `.env`
- Test: `tests/test_env.py`

- [ ] **Step 1: `requirements.txt` 작성**
  ```text
  langchain>=0.2.0
  langchain-openai>=0.1.0
  langgraph>=0.0.30
  python-dotenv>=1.0.0
  ipykernel>=6.0.0
  pytest>=7.0.0
  grandalf>=3.0
  ```

- [ ] **Step 2: `.env` 파일 작성 (DeepSeek API 설정)**
  API Key는 로컬 환경의 값으로 대입합니다. DeepSeek API는 OpenAI 규격과 호환되므로 환경변수를 매핑합니다.
  ```env
  DEEPSEEK_API_KEY="your-api-key"
  DEEPSEEK_API_BASE="https://api.deepseek.com"
  ```

- [ ] **Step 3: 라이브러리 설치 명령 실행**
  Run: `pip install -r requirements.txt`
  Expected: 모든 의존성 패키지가 성공적으로 설치됨.

- [ ] **Step 4: 환경 및 API 연결을 확인하는 실패 테스트 코드 작성**
  Create: `tests/test_env.py`
  ```python
  import os
  from dotenv import load_dotenv
  from langchain_openai import ChatOpenAI

  load_dotenv()

  def test_api_connection():
      # API Key 로드가 안 되면 실패함
      api_key = os.getenv("DEEPSEEK_API_KEY")
      api_base = os.getenv("DEEPSEEK_API_BASE")
      assert api_key is not None, "API Key is missing"
      assert api_base is not None, "API Base is missing"
      
      # DeepSeek 연동 테스트
      llm = ChatOpenAI(
          model="deepseek-chat",
          openai_api_key=api_key,
          openai_api_base=api_base,
          temperature=0.7
      )
      response = llm.invoke("안녕, 1+1은 뭐야? 숫자만 대답해줘.")
      assert "2" in response.content, f"Unexpected response: {response.content}"
  ```

- [ ] **Step 5: 테스트 실행 및 성공 확인**
  Run: `pytest tests/test_env.py -v`
  Expected: PASS

- [ ] **Step 6: Git 커밋**
  ```bash
  git add requirements.txt .env tests/test_env.py
  git commit -m "chore: 프로젝트 초기 환경 구성 및 API 연동 테스트 검증"
  ```

---

### Task 2: State 정의 및 Base LLM 클래스 생성

**Files:**
- Create: `essay_critic.py`
- Test: `tests/test_state.py`

- [ ] **Step 1: State 데이터 모델과 모듈 뼈대 작성을 위한 실패 테스트 작성**
  Create: `tests/test_state.py`
  ```python
  from essay_critic import EssayState

  def test_state_structure():
      # EssayState의 필요한 필드 및 타입이 올바른지 정의 검사
      state = EssayState(
          topic="AI",
          draft="This is a draft.",
          critique="Needs improve.",
          revision_number=1,
          is_approved=False
      )
      assert state["topic"] == "AI"
      assert state["revision_number"] == 1
      assert state["is_approved"] is False
  ```

- [ ] **Step 2: 테스트 실패 확인**
  Run: `pytest tests/test_state.py -v`
  Expected: FAIL (essay_critic 모듈 및 EssayState가 없음)

- [ ] **Step 3: State 정의 및 Base LLM 인스턴스 초기화 구현**
  Create: `essay_critic.py`
  ```python
  import os
  from typing import TypedDict
  from dotenv import load_dotenv
  from langchain_openai import ChatOpenAI

  load_dotenv()

  # 1. LangGraph State 정의
  class EssayState(TypedDict):
      topic: str
      draft: str
      critique: str
      revision_number: int
      is_approved: bool

  # 2. DeepSeek API 연동을 위한 LLM 인스턴스 생성 함수
  def get_llm():
      api_key = os.getenv("DEEPSEEK_API_KEY")
      api_base = os.getenv("DEEPSEEK_API_BASE")
      return ChatOpenAI(
          model="deepseek-chat",
          openai_api_key=api_key,
          openai_api_base=api_base,
          temperature=0.7
      )
  ```

- [ ] **Step 4: 테스트 실행 및 성공 확인**
  Run: `pytest tests/test_state.py -v`
  Expected: PASS

- [ ] **Step 5: Git 커밋**
  ```bash
  git add essay_critic.py tests/test_state.py
  git commit -m "feat: LangGraph State 구조체 및 기본 LLM 셋업 완료"
  ```

---

### Task 3: Writer 노드 구현 및 LCEL 체인 작성

**Files:**
- Modify: `essay_critic.py`
- Create: `tests/test_writer.py`

- [ ] **Step 1: Writer 노드의 출력을 검증하는 실패 테스트 작성**
  Create: `tests/test_writer.py`
  ```python
  from essay_critic import write_draft_node, EssayState

  def test_writer_node_execution():
      state = EssayState(
          topic="자율주행 자동차의 미래",
          draft="",
          critique="",
          revision_number=0,
          is_approved=False
      )
      updated_state = write_draft_node(state)
      
      # draft가 성공적으로 채워졌는지 검증
      assert len(updated_state["draft"]) > 10
      assert updated_state["topic"] == "자율주행 자동차의 미래"
  ```

- [ ] **Step 2: 테스트 실패 확인**
  Run: `pytest tests/test_writer.py -v`
  Expected: FAIL (write_draft_node 함수 없음)

- [ ] **Step 3: `essay_critic.py`에 Writer 노드 함수 구현**
  Modify: `essay_critic.py`에 아래 코드 추가
  ```python
  from langchain_core.prompts import ChatPromptTemplate
  from langchain_core.output_parsers import StrOutputParser

  def write_draft_node(state: EssayState) -> EssayState:
      llm = get_llm()
      
      # 1. 프롬프트 정의
      prompt = ChatPromptTemplate.from_template(
          "당신은 전문 수필가입니다. 다음 주제에 대해 독자를 설득할 수 있는 짧은 글을 3문단으로 작성해 주세요.\n"
          "주제: {topic}\n"
          "답변에는 에세이 본문만 포함해야 합니다."
      )
      
      # 2. LCEL 체인 결합
      chain = prompt | llm | StrOutputParser()
      
      # 3. 체인 호출 및 상태 업데이트
      result = chain.invoke({"topic": state["topic"]})
      
      # 기존 상태를 복사하며 새로운 값을 덮어써서 반환
      return {
          **state,
          "draft": result
      }
  ```

- [ ] **Step 4: 테스트 실행 및 성공 확인**
  Run: `pytest tests/test_writer.py -v`
  Expected: PASS

- [ ] **Step 5: Git 커밋**
  ```bash
  git add essay_critic.py tests/test_writer.py
  git commit -m "feat: 에세이 초안을 작성하는 write_draft_node 구현 및 검증"
  ```

---

### Task 4: Critic 및 Rewriter 노드 구현

**Files:**
- Modify: `essay_critic.py`
- Create: `tests/test_critic_rewrite.py`

- [ ] **Step 1: Critic 노드와 Rewriter 노드의 정상 처리를 검증하는 실패 테스트 작성**
  Create: `tests/test_critic_rewrite.py`
  ```python
  from essay_critic import evaluate_draft_node, rewrite_draft_node, EssayState

  def test_critic_and_rewriter_nodes():
      # 1. Critic 테스트
      state_for_critic = EssayState(
          topic="인공지능",
          draft="인공지능은 우리의 미래를 바꿀 기술입니다. 하지만 윤리적 문제가 존재합니다.",
          critique="",
          revision_number=0,
          is_approved=False
      )
      evaluated_state = evaluate_draft_node(state_for_critic)
      assert len(evaluated_state["critique"]) > 0
      
      # 2. Rewriter 테스트
      state_for_rewrite = EssayState(
          topic="인공지능",
          draft="인공지능은 우리의 미래를 바꿀 기술입니다. 하지만 윤리적 문제가 존재합니다.",
          critique="글이 너무 짧습니다. 문단을 늘리고 세부 내용을 추가하세요.",
          revision_number=0,
          is_approved=False
      )
      rewritten_state = rewrite_draft_node(state_for_rewrite)
      assert len(rewritten_state["draft"]) > len(state_for_rewrite["draft"])
      assert rewritten_state["revision_number"] == 1
  ```

- [ ] **Step 2: 테스트 실패 확인**
  Run: `pytest tests/test_critic_rewrite.py -v`
  Expected: FAIL (노드 함수 없음)

- [ ] **Step 3: `essay_critic.py`에 Critic 및 Rewriter 노드 함수 구현**
  Modify: `essay_critic.py`에 아래 코드 추가
  ```python
  def evaluate_draft_node(state: EssayState) -> EssayState:
      llm = get_llm()
      prompt = ChatPromptTemplate.from_template(
          "당신은 글쓰기 심사위원입니다. 다음 글을 평가하고 피드백을 제공하세요.\n"
          "글: {draft}\n\n"
          "[평가 기준]\n"
          "1. 주제가 명확히 드러나며 논리적으로 일관성이 있는가?\n"
          "2. 표현이 매끄럽고 설득력이 있는가?\n\n"
          "모든 기준에 만족하면 피드백의 맨 마지막에 반드시 '[APPROVED]' 단어를 포함해 주세요.\n"
          "불만족스럽다면 구체적으로 어떤 부분을 수정해야 할지 피드백만 남겨주세요."
      )
      
      chain = prompt | llm | StrOutputParser()
      feedback = chain.invoke({"draft": state["draft"]})
      
      # '[APPROVED]' 문자열 존재 여부로 승인 상태 판단
      is_approved = "[APPROVED]" in feedback
      
      return {
          **state,
          "critique": feedback,
          "is_approved": is_approved
      }

  def rewrite_draft_node(state: EssayState) -> EssayState:
      llm = get_llm()
      prompt = ChatPromptTemplate.from_template(
          "당신은 전문 교정 작가입니다. 이전 에세이를 아래의 피드백에 맞춰 전면 수정해 주세요.\n"
          "이전 에세이: {draft}\n"
          "피드백: {critique}\n\n"
          "피드백이 반영되어 개선된 완성도 높은 에세이 본문만 다시 작성해 주세요."
      )
      
      chain = prompt | llm | StrOutputParser()
      revised_draft = chain.invoke({
          "draft": state["draft"],
          "critique": state["critique"]
      })
      
      return {
          **state,
          "draft": revised_draft,
          "revision_number": state["revision_number"] + 1
      }
  ```

- [ ] **Step 4: 테스트 실행 및 성공 확인**
  Run: `pytest tests/test_critic_rewrite.py -v`
  Expected: PASS

- [ ] **Step 5: Git 커밋**
  ```bash
  git add essay_critic.py tests/test_critic_rewrite.py
  git commit -m "feat: 평가(evaluate_draft_node) 및 수정(rewrite_draft_node) 구현 완료"
  ```

---

### Task 5: LangGraph 구성 및 조건부 분기 결합

**Files:**
- Modify: `essay_critic.py`
- Create: `tests/test_graph.py`

- [ ] **Step 1: 전체 그래프의 순환과 강제 종료(3회 초과)를 검증하는 실패 테스트 작성**
  Create: `tests/test_graph.py`
  ```python
  from essay_critic import build_graph, EssayState

  def test_graph_flow():
      graph = build_graph()
      
      # 초기 입력 설정
      initial_state = EssayState(
          topic="스마트폰 중독의 해결 방안",
          draft="",
          critique="",
          revision_number=0,
          is_approved=False
      )
      
      # 전체 워크플로우 실행
      final_state = graph.invoke(initial_state)
      
      # 1. 결과 검증 - 에세이 초안이 최종 존재해야 함
      assert len(final_state["draft"]) > 0
      # 2. 결과 검증 - 승인되었거나, 또는 최대 3번 수정되어 강제 종료되었어야 함
      assert final_state["is_approved"] is True or final_state["revision_number"] >= 3
  ```

- [ ] **Step 2: 테스트 실패 확인**
  Run: `pytest tests/test_graph.py -v`
  Expected: FAIL (build_graph 함수 없음)

- [ ] **Step 3: `essay_critic.py`에 조건부 라우터 함수 및 그래프 결합 함수 구현**
  Modify: `essay_critic.py`에 아래 코드 추가
  ```python
  from langgraph.graph import StateGraph, END

  # 1. 조건부 분기(Edge) 판단 함수
  def should_continue(state: EssayState):
      if state["is_approved"] or state["revision_number"] >= 3:
          return END
      return "rewrite_draft"

  # 2. 그래프 빌드 및 컴파일 함수
  def build_graph():
      # State 정보 기반으로 그래프 인스턴스 생성
      workflow = StateGraph(EssayState)
      
      # 노드 추가
      workflow.add_node("write_draft", write_draft_node)
      workflow.add_node("evaluate_draft", evaluate_draft_node)
      workflow.add_node("rewrite_draft", rewrite_draft_node)
      
      # 진입점 설정
      workflow.set_entry_point("write_draft")
      
      # 엣지 연결
      workflow.add_edge("write_draft", "evaluate_draft")
      
      # 조건부 분기 연결
      workflow.add_conditional_edges(
          "evaluate_draft",
          should_continue,
          {
              END: END,
              "rewrite_draft": "rewrite_draft"
          }
      )
      
      # 수정 완료 후 다시 평가 노드로 리턴하는 순환 엣지 추가
      workflow.add_edge("rewrite_draft", "evaluate_draft")
      
      return workflow.compile()
  ```

- [ ] **Step 4: 테스트 실행 및 성공 확인**
  Run: `pytest tests/test_graph.py -v`
  Expected: PASS (DeepSeek API 호출과 함께 평가-수정 반복을 거쳐 성공적으로 종료)

- [ ] **Step 5: Git 커밋**
  ```bash
  git add essay_critic.py tests/test_graph.py
  git commit -m "feat: LangGraph의 StateGraph 기반 워크플로우 조립 및 빌드 기능 검증 완료"
  ```

---

### Task 6: Jupyter Notebook 연동 및 시각화 실습

**Files:**
- Create: `essay_critic.ipynb`

- [ ] **Step 1: 노트북 파일 생성 및 Jupyter 연동 코드 작성**
  Create: `essay_critic.ipynb`에 다음 셀 단위 내용들을 삽입해 작성합니다.

  * **셀 1 (가상환경 설정 및 모듈 테스트)**:
    ```python
    # 의존성 로드 및 모듈 임포트 검증
    from essay_critic import build_graph, EssayState
    print("모듈 로드 성공!")
    ```

  * **셀 2 (LangGraph 아키텍처 다이어그램 시각화)**:
    노트북 내부에서 그래프를 이미지로 렌더링하여 눈으로 구조를 확인합니다.
    ```python
    from IPython.display import Image, display

    graph = build_graph()
    try:
        # Pygraphviz 또는 기본 렌더러로 시각화
        display(Image(graph.get_graph().draw_mermaid_png()))
    except Exception as e:
        print("시각화 도구가 설치되지 않아 텍스트 다이어그램으로 출력합니다:")
        print(graph.get_graph().draw_mermaid())
    ```

  * **셀 3 (워크플로우 가동 및 상세 State 로깅)**:
    그래프가 실행되면서 업데이트하는 데이터의 흐름을 콘솔에 실시간으로 예쁘게 출력하는 실습 루프입니다.
    ```python
    # 실행 매개변수 정의
    initial_state = {
        "topic": "일주일에 4일만 일하는 주 4일 근무제의 찬반 논란",
        "draft": "",
        "critique": "",
        "revision_number": 0,
        "is_approved": False
    }

    # 스트리밍 실행 (중간 상태 추적)
    print("=== LangGraph 에이전트 실행 시작 ===\n")
    for event in graph.stream(initial_state):
        for node_name, state_data in event.items():
            print(f"▶️ [Node: {node_name}] 실행 완료")
            print(f"   - 현재 수정 횟수: {state_data.get('revision_number', 0)}")
            print(f"   - 승인 상태: {state_data.get('is_approved', False)}")
            if state_data.get('critique'):
                print(f"   - 심사위원 피드백 요약: {state_data['critique'][:100]}...")
            print("-" * 50)

    # 최종 결과물 출력
    final_output = graph.invoke(initial_state)
    print("\n=== [최종 완성본 에세이] ===")
    print(final_output["draft"])
    ```

- [ ] **Step 2: Jupyter Notebook 순차 실행 테스트**
  Jupyter Notebook을 열고 모든 셀을 위에서부터 차례로 실행합니다.
  Expected: 에세이 작성, 평가, 교정의 텍스트 로그가 출력되고 마지막에 최종 에세이가 출력되어 PASS.

- [ ] **Step 3: 최종 프로젝트 커밋 및 마무리**
  ```bash
  git add essay_critic.ipynb
  git commit -m "feat: 실습 및 결과 출력을 위한 Jupyter Notebook 추가 완료"
  ```
