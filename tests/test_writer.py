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
