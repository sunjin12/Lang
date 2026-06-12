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
