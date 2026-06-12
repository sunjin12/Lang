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
