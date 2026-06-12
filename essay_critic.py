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
