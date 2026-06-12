import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

def test_api_connection():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    api_base = os.getenv("DEEPSEEK_API_BASE")
    
    assert api_key is not None, "DEEPSEEK_API_KEY가 설정되지 않았습니다."
    assert api_base is not None, "DEEPSEEK_API_BASE가 설정되지 않았습니다."
    
    # DeepSeek API가 올바른 OpenAI 호환 형태로 호출되는지 테스트
    llm = ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=api_key,
        openai_api_base=api_base,
        temperature=0.7
    )
    
    response = llm.invoke("안녕, 1+1은 뭐야? 숫자만 대답해줘.")
    assert "2" in response.content, f"예상치 못한 응답: {response.content}"
