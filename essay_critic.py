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
