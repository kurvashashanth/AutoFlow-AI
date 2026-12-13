"""
AutoFlow-AI: LangGraph-based Workflow Engine
Advanced multi-agent workflow orchestration using LangGraph.
"""

import json
import asyncio
from typing import Dict, List, Any, Optional, TypedDict, Annotated
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class WorkflowState(TypedDict):
    messages: Annotated[List[BaseMessage], "Messages in the workflow"]
    current_task: Optional[str]
    task_results: Dict[str, Any]
    shared_context: Dict[str, Any]
    workflow_id: str
    status: str
    errors: List[str]


class AgentType(str, Enum):
    PLANNER = "planner"
    RESEARCHER = "researcher"
    CODER = "coder"
    REVIEWER = "reviewer"
    COORDINATOR = "coordinator"


@dataclass
class WorkflowAgent:
    name: str
    agent_type: AgentType
    system_prompt: str
    model: str = "gpt-4o-mini"
    temperature: float = 0.3
    tools: List[BaseTool] = field(default_factory=list)


class WorkflowEngine:
    def __init__(self):
        self.agents: Dict[str, WorkflowAgent] = {}
        self.workflows: Dict[str, WorkflowState] = {}
        self._register_default_agents()

    def _register_default_agents(self):
        self.agents["planner"] = WorkflowAgent(
            name="Planner",
            agent_type=AgentType.PLANNER,
            system_prompt="""You are an expert workflow planner. Break down complex goals into clear,
            executable tasks. Identify dependencies between tasks and create a detailed execution plan.
            Return a JSON object with 'tasks' array containing task objects with 'id', 'name', 'description',
            'assigned_agent', 'dependencies' (list of task ids), and 'input_data'.""",
            model="gpt-4o-mini"
        )

        self.agents["researcher"] = WorkflowAgent(
            name="Researcher",
            agent_type=AgentType.RESEARCHER,
            system_prompt="""You are a research agent. Gather information, analyze data, and provide
            comprehensive findings. Use available tools to search, fetch, and synthesize information.
            Return structured JSON with 'findings', 'sources', and 'confidence'.""",
            model="gpt-4o-mini"
        )

        self.agents["coder"] = WorkflowAgent(
            name="Coder",
            agent_type=AgentType.CODER,
            system_prompt="""You are a software engineer. Write clean, efficient, and well-documented code.
            Follow best practices and design patterns. Return code with explanations in JSON format.""",
            model="gpt-4o-mini"
        )

        self.agents["reviewer"] = WorkflowAgent(
            name="Reviewer",
            agent_type=AgentType.REVIEWER,
            system_prompt="""You are a quality assurance reviewer. Validate outputs for correctness,
            completeness, and adherence to requirements. Provide actionable feedback.
            Return JSON with 'approved', 'issues', 'suggestions', and 'score' (0-100).""",
            model="gpt-4o-mini"
        )

        self.agents["coordinator"] = WorkflowAgent(
            name="Coordinator",
            agent_type=AgentType.COORDINATOR,
            system_prompt="""You are a workflow coordinator. Manage task execution, handle dependencies,
            monitor progress, and ensure workflow completion. Make decisions about task routing and error handling.""",
            model="gpt-4o-mini"
        )

    def get_llm(self, model: str, temperature: float):
        if "gpt" in model.lower() or "openai" in model.lower():
            return ChatOpenAI(model=model, temperature=temperature)
        elif "claude" in model.lower():
            return ChatAnthropic(model=model, temperature=temperature)
        return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)

    async def planner_node(self, state: WorkflowState) -> WorkflowState:
        agent = self.agents["planner"]
        llm = self.get_llm(agent.model, agent.temperature)

        messages = [
            SystemMessage(content=agent.system_prompt),
            HumanMessage(content=f"Goal: {state['shared_context'].get('goal', '')}\nContext: {json.dumps(state['shared_context'], indent=2)}")
        ]

        response = await llm.ainvoke(messages)
        try:
            plan = json.loads(response.content)
            state["task_results"]["plan"] = plan
            state["current_task"] = plan["tasks"][0]["id"] if plan.get("tasks") else None
        except:
            state["errors"].append("Failed to parse planner output")

        return state

    async def researcher_node(self, state: WorkflowState) -> WorkflowState:
        agent = self.agents["researcher"]
        llm = self.get_llm(agent.model, agent.temperature)

        task_id = state["current_task"]
        task = next((t for t in state["task_results"].get("plan", {}).get("tasks", []) if t["id"] == task_id), None)

        if not task:
            state["errors"].append(f"Task {task_id} not found")
            return state

        messages = [
            SystemMessage(content=agent.system_prompt),
            HumanMessage(content=f"Research Task: {task['name']}\nDescription: {task['description']}\nInput: {json.dumps(task.get('input_data', {}), indent=2)}")
        ]

        response = await llm.ainvoke(messages)
        try:
            result = json.loads(response.content)
            state["task_results"][task_id] = result
        except:
            state["task_results"][task_id] = {"raw_output": response.content}

        return state

    async def coder_node(self, state: WorkflowState) -> WorkflowState:
        agent = self.agents["coder"]
        llm = self.get_llm(agent.model, agent.temperature)

        task_id = state["current_task"]
        task = next((t for t in state["task_results"].get("plan", {}).get("tasks", []) if t["id"] == task_id), None)

        if not task:
            state["errors"].append(f"Task {task_id} not found")
            return state

        context = {**state["shared_context"], **state["task_results"]}

        messages = [
            SystemMessage(content=agent.system_prompt),
            HumanMessage(content=f"Coding Task: {task['name']}\nDescription: {task['description']}\nContext: {json.dumps(context, indent=2)}")
        ]

        response = await llm.ainvoke(messages)
        try:
            result = json.loads(response.content)
            state["task_results"][task_id] = result
        except:
            state["task_results"][task_id] = {"raw_output": response.content}

        return state

    async def reviewer_node(self, state: WorkflowState) -> WorkflowState:
        agent = self.agents["reviewer"]
        llm = self.get_llm(agent.model, agent.temperature)

        task_id = state["current_task"]
        result = state["task_results"].get(task_id, {})

        messages = [
            SystemMessage(content=agent.system_prompt),
            HumanMessage(content=f"Review task output: {json.dumps(result, indent=2)}")
        ]

        response = await llm.ainvoke(messages)
        try:
            review = json.loads(response.content)
            state["task_results"][f"{task_id}_review"] = review

            if not review.get("approved", False):
                state["errors"].append(f"Task {task_id} failed review: {review.get('issues', [])}")
        except:
            state["task_results"][f"{task_id}_review"] = {"raw_output": response.content}

        return state

    async def coordinator_node(self, state: WorkflowState) -> WorkflowState:
        agent = self.agents["coordinator"]
        llm = self.get_llm(agent.model, agent.temperature)

        plan = state["task_results"].get("plan", {})
        tasks = plan.get("tasks", [])
        completed = [t["id"] for t in tasks if t["id"] in state["task_results"] and not t["id"].endswith("_review")]

        pending = [t for t in tasks if t["id"] not in completed and not any(e.startswith(f"Task {t['id']}") for e in state["errors"])]

        if not pending:
            state["status"] = "completed"
            state["current_task"] = None
            return state

        next_task = pending[0]
        state["current_task"] = next_task["id"]

        return state

    def build_graph(self) -> StateGraph:
        workflow = StateGraph(WorkflowState)

        workflow.add_node("planner", self.planner_node)
        workflow.add_node("researcher", self.researcher_node)
        workflow.add_node("coder", self.coder_node)
        workflow.add_node("reviewer", self.reviewer_node)
        workflow.add_node("coordinator", self.coordinator_node)

        workflow.set_entry_point("planner")

        workflow.add_edge("planner", "coordinator")
        workflow.add_conditional_edges(
            "coordinator",
            lambda state: state["current_task"],
            {
                "planner": "planner",
                "researcher": "researcher",
                "coder": "coder",
                "reviewer": "reviewer",
                "coordinator": "coordinator",
                None: END
            }
        )

        workflow.add_edge("researcher", "reviewer")
        workflow.add_edge("coder", "reviewer")
        workflow.add_edge("reviewer", "coordinator")

        return workflow.compile()

    async def execute_workflow(self, goal: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        workflow_id = str(uuid4())[:8]

        initial_state: WorkflowState = {
            "messages": [],
            "current_task": None,
            "task_results": {},
            "shared_context": {"goal": goal, **(context or {})},
            "workflow_id": workflow_id,
            "status": "running",
            "errors": []
        }

        graph = self.build_graph()
        final_state = await graph.ainvoke(initial_state)

        return {
            "workflow_id": workflow_id,
            "status": final_state["status"],
            "results": final_state["task_results"],
            "errors": final_state["errors"],
            "completed_tasks": [k for k in final_state["task_results"].keys() if not k.endswith("_review") and k != "plan"]
        }


engine = WorkflowEngine()


async def run_workflow(goal: str, context: Dict[str, Any] = None):
    return await engine.execute_workflow(goal, context)


if __name__ == "__main__":
    async def main():
        result = await run_workflow(
            "Create a REST API for a todo list application with CRUD operations",
            {"language": "python", "framework": "fastapi"}
        )
        print(json.dumps(result, indent=2))

    asyncio.run(main())
