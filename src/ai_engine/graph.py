"""The workflow: plan, screen, write questions and a task, then let a critic send weak work back."""
import json
from typing import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src import config
from src.ai_engine.agents import AgentError, HiringAgents, Plan
from src.ai_engine.rag import confirm_missing
from src.ai_engine.tools import TOOLS
from src.infra.logger import logger


class HiringState(TypedDict, total=False):
    candidate_id: str
    job: str
    cv: str          # what the agents read
    full_text: str   # the whole CV, used to double-check missing skills
    messages: list[BaseMessage]
    tool_rounds: int
    plan: dict
    screening: dict
    questions: dict
    assessment: dict
    critique: dict
    attempts: int
    feedback: str


def read_plan(content: str) -> dict:
    try:
        return Plan(**json.loads(content[content.find("{") : content.rfind("}") + 1])).model_dump()
    except (ValueError, TypeError):
        logger.warning("Planner gave no valid plan, using the default steps")
        return {"steps": ["Compare skills", "Find gaps", "Write questions"], "logic": "Default plan"}


def after_plan(state: HiringState) -> str:
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "read_plan"


def after_critic(state: HiringState) -> str:
    if state["critique"]["critique_passed"] or state["attempts"] >= config.MAX_ATTEMPTS:
        return END
    return "screen"


def build_graph(agents: HiringAgents, store):
    tool_node = ToolNode(TOOLS)

    def plan(state: HiringState):
        messages = state.get("messages") or agents.planner_start(state["job"], state["cv"])
        reply = agents.plan(messages, allow_tools=state.get("tool_rounds", 0) < config.MAX_TOOL_ROUNDS)
        return {"messages": messages + [reply]}

    def tools(state: HiringState):
        results = tool_node.invoke({"messages": [state["messages"][-1]]})["messages"]
        return {"messages": state["messages"] + results, "tool_rounds": state.get("tool_rounds", 0) + 1}

    def parse(state: HiringState):
        return {"plan": read_plan(str(state["messages"][-1].content))}

    def screen(state: HiringState):
        result = agents.screen(state["job"], state["cv"], state.get("feedback", "")).model_dump()
        result["missing_skills"] = confirm_missing(
            result["missing_skills"], state["candidate_id"], state["full_text"], store, agents
        )
        return {"screening": result, "attempts": state.get("attempts", 0) + 1}

    def write_questions(state: HiringState):
        missing = state["screening"]["missing_skills"]
        return {
            "questions": agents.write_questions(
                state["job"], state["cv"], missing, state.get("feedback", "")
            ).model_dump()
        }

    def write_assessment(state: HiringState):
        # The task depends only on the job, so a rewrite of the screening does not need a new one
        return {} if state.get("assessment") else {"assessment": agents.write_assessment(state["job"]).model_dump()}

    def critic(state: HiringState):
        try:
            critique = agents.critique(
                state["job"], state["cv"], state["screening"], state["questions"]
            ).model_dump()
        except AgentError:
            # No answer from the critic is not a pass
            critique = {"critique_passed": False, "critic_feedback": "", "issues": ["The critic gave no valid answer"]}
        logger.info("Attempt %d: critic %s", state["attempts"], "passed" if critique["critique_passed"] else "rejected")
        return {"critique": critique, "feedback": critique["critic_feedback"]}

    graph = StateGraph(HiringState)
    graph.add_node("plan_steps", plan)
    graph.add_node("tools", tools)
    graph.add_node("read_plan", parse)
    graph.add_node("screen", screen)
    graph.add_node("write_questions", write_questions)
    graph.add_node("write_assessment", write_assessment)
    graph.add_node("critic", critic)
    graph.add_edge(START, "plan_steps")
    graph.add_conditional_edges("plan_steps", after_plan, ["tools", "read_plan"])
    graph.add_edge("tools", "plan_steps")
    graph.add_edge("read_plan", "screen")
    graph.add_edge("screen", "write_questions")
    graph.add_edge("write_questions", "write_assessment")
    graph.add_edge("write_assessment", "critic")
    graph.add_conditional_edges("critic", after_critic, ["screen", END])
    return graph.compile()
