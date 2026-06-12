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
    assert state["draft"] == "This is a draft."
    assert state["critique"] == "Needs improve."
    assert state["revision_number"] == 1
    assert state["is_approved"] is False
