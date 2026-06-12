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
