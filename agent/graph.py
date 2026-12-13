"""The workflow as a LangGraph state machine.

    intake -> plan -> write_tests -> code -> checks -> review -> publish
                                       ^        |         |
                                       +--------+---------+   (loop back with feedback)
                                       any failure past the attempt cap -> fail
"""
from langgraph.graph import END, START, StateGraph

from agent.nodes import Deps, Nodes
from agent.state import AgentState


def build_graph(deps: Deps):
    max_attempts = deps.settings.max_attempts
    n = Nodes(deps)          # one instance per graph: every node and every retry reuses these methods

    def route_after_intake(s: AgentState) -> str:
        return "plan" if s["acs"] else "fail"

    def route_after_tests(s: AgentState) -> str:
        return "fail" if s.get("failure_reason") else "code"

    def route_after_checks(s: AgentState) -> str:
        if s["checks"]["passed"]:
            return "review"
        return "fail" if s["attempts"] >= max_attempts else "code"

    def route_after_review(s: AgentState) -> str:
        if s["review"]["approved"]:
            return "done" if deps.dry_run else "publish"
        return "fail" if s["attempts"] >= max_attempts else "code"

    g = StateGraph(AgentState)
    g.add_node("intake", n.intake)
    g.add_node("plan", n.plan)
    g.add_node("write_tests", n.write_tests)
    g.add_node("code", n.code)
    g.add_node("checks", n.run_checks)
    g.add_node("review", n.review)
    g.add_node("publish", n.publish)
    g.add_node("fail", n.fail)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, {"plan": "plan", "fail": "fail"})
    g.add_edge("plan", "write_tests")
    g.add_conditional_edges("write_tests", route_after_tests, {"code": "code", "fail": "fail"})
    g.add_edge("code", "checks")
    g.add_conditional_edges("checks", route_after_checks, {"review": "review", "code": "code", "fail": "fail"})
    g.add_conditional_edges("review", route_after_review,
                            {"publish": "publish", "code": "code", "fail": "fail", "done": END})
    g.add_edge("publish", END)
    g.add_edge("fail", END)
    return g.compile()
