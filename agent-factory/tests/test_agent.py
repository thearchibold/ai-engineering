import pytest

from factory.agent import PageFindings, Plan, ResearcherAction, StepFailed, ToolResult, ask, run_agent


def test_invalid_reply_retried_once(fake_chat, make_run):
    calls = fake_chat(["not json", {"reason": "r", "sub_questions": ["a"]}])
    run = make_run()
    assert ask(run, "foreman", [{"role": "user", "content": "t"}], Plan).sub_questions == ["a"]
    assert len(calls) == 2 and "invalid" in calls[1]["messages"][-1]["content"]
    assert [e["kind"] for e in run.trace.events].count("rejected_reply") == 1


def test_two_invalid_replies_fail_step(fake_chat, make_run):
    fake_chat(["nope", {"reason": "r", "tool": "search"}])   # second: search without query
    with pytest.raises(StepFailed):
        ask(make_run(), "researcher", [], ResearcherAction)


def test_forced_turn_and_compaction(fake_chat, make_run):
    fake_chat([{"reason": "r", "tool": "read", "url": "u"},
               {"reason": "r", "findings": []},
               {"reason": "r", "tool": "done"}])
    run = make_run()
    seen = []
    tools = {"read": lambda run, a: ToolResult("PAGE " * 50, force=PageFindings,
                                                on_forced=lambda run, r: seen.append(r) or "ok",
                                                compact_to="[page removed]"),
             "done": lambda run, a: ToolResult("bye", done=True)}
    msgs, finished = run_agent(run, "researcher", [{"role": "user", "content": "go"}], ResearcherAction, tools)
    assert finished and len(seen) == 1
    assert not any("PAGE PAGE" in m["content"] for m in msgs)
    assert any(m["content"] == "[page removed]" for m in msgs)
    assert [e["kind"] for e in run.trace.events].count("compaction") == 1


def test_max_turns_stops_loop(fake_chat, make_run):
    fake_chat([{"reason": "r", "tool": "search", "query": "q"}] * 6)
    run = make_run()
    msgs, finished = run_agent(run, "researcher", [], ResearcherAction,
                               {"search": lambda run, a: ToolResult("results")})
    assert not finished and run.model_calls == 6     # researcher max_turns


def test_ask_text_drops_leaked_reasoning(fake_chat, make_run):
    # qwen3 with think=false can still write its reasoning into the reply, ending with </think>
    fake_chat(["Okay, the user wants an answer. Let me think.\n</think>\n\nVerified Access needs no VPN [1]."])
    run = make_run()
    from factory.agent import ask_text
    assert ask_text(run, "writer", []) == "Verified Access needs no VPN [1]."
    assert "</think>" in run.trace.events[-1]["reply"]        # the trace keeps the raw reply
