"""
AutoFlow-AI: Intelligent Multi-Agent Workflow Automation Platform
An advanced workflow automation system using LangGraph, LLMs, and tool-calling capabilities.
"""

import os
import json
import asyncio
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import httpx
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="AutoFlow-AI",
    description="Intelligent Multi-Agent Workflow Automation Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WorkflowStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentRole(str, Enum):
    PLANNER = "planner"
    EXECUTOR = "executor"
    REVIEWER = "reviewer"
    COORDINATOR = "coordinator"


@dataclass
class Agent:
    id: str
    name: str
    role: AgentRole
    capabilities: List[str]
    system_prompt: str
    model: str = "gpt-4o-mini"
    temperature: float = 0.3


@dataclass
class Task:
    id: str
    name: str
    description: str
    assigned_agent: Optional[str] = None
    status: WorkflowStatus = WorkflowStatus.PENDING
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


@dataclass
class Workflow:
    id: str
    name: str
    description: str
    agents: List[Agent]
    tasks: List[Task]
    status: WorkflowStatus = WorkflowStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class WorkflowRequest(BaseModel):
    name: str
    description: str
    agent_configs: List[Dict[str, Any]]
    task_definitions: List[Dict[str, Any]]


class TaskRequest(BaseModel):
    workflow_id: str
    task_id: str
    input_data: Dict[str, Any]


class AgentMessage(BaseModel):
    agent_id: str
    message: str
    context: Dict[str, Any] = {}


workflows_db: Dict[str, Workflow] = {}
agents_db: Dict[str, Agent] = {}


DEFAULT_AGENTS = [
    Agent(
        id="planner",
        name="Workflow Planner",
        role=AgentRole.PLANNER,
        capabilities=["task_decomposition", "dependency_analysis", "resource_allocation"],
        system_prompt="""You are an expert workflow planner. Break down complex goals into executable tasks.
        Identify dependencies, estimate effort, and assign tasks to appropriate agents.
        Output structured JSON with task list, dependencies, and agent assignments.""",
        model="gpt-4o-mini"
    ),
    Agent(
        id="executor",
        name="Task Executor",
        role=AgentRole.EXECUTOR,
        capabilities=["code_generation", "api_calls", "data_processing", "file_operations"],
        system_prompt="""You are a task executor. Execute assigned tasks using available tools and capabilities.
        Report progress, handle errors gracefully, and return structured results.""",
        model="gpt-4o-mini"
    ),
    Agent(
        id="reviewer",
        name="Quality Reviewer",
        role=AgentRole.REVIEWER,
        capabilities=["code_review", "quality_assurance", "testing", "validation"],
        system_prompt="""You are a quality reviewer. Validate task outputs, check for correctness,
        completeness, and adherence to requirements. Provide actionable feedback.""",
        model="gpt-4o-mini"
    ),
    Agent(
        id="coordinator",
        name="Workflow Coordinator",
        role=AgentRole.COORDINATOR,
        capabilities=["orchestration", "monitoring", "escalation", "reporting"],
        system_prompt="""You are a workflow coordinator. Manage multi-agent workflows, monitor progress,
        handle escalations, and generate status reports.""",
        model="gpt-4o-mini"
    ),
]


def get_llm(model: str = "gpt-4o-mini", temperature: float = 0.3):
    if "gpt" in model.lower() or "openai" in model.lower():
        return ChatOpenAI(model=model, temperature=temperature)
    elif "claude" in model.lower() or "anthropic" in model.lower():
        return ChatAnthropic(model=model, temperature=temperature)
    return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)


async def run_agent_task(agent: Agent, task: Task, context: Dict[str, Any]) -> Dict[str, Any]:
    llm = get_llm(agent.model, agent.temperature)

    prompt = f"""
    Agent: {agent.name} ({agent.role.value})
    Task: {task.name}
    Description: {task.description}
    Input Data: {json.dumps(task.input_data, indent=2)}
    Context: {json.dumps(context, indent=2)}

    Execute this task and return a JSON response with:
    - success: boolean
    - output: object (the result)
    - error: string (if any)
    - metadata: object (additional info)
    """

    messages = [
        SystemMessage(content=agent.system_prompt),
        HumanMessage(content=prompt)
    ]

    try:
        response = await llm.ainvoke(messages)
        result = json.loads(response.content)
        return result
    except Exception as e:
        return {
            "success": False,
            "output": {},
            "error": str(e),
            "metadata": {}
        }


async def execute_workflow(workflow_id: str):
    workflow = workflows_db.get(workflow_id)
    if not workflow:
        return

    workflow.status = WorkflowStatus.RUNNING
    workflow.updated_at = datetime.now()

    context = {"workflow_id": workflow_id, "shared_data": {}}

    for task in workflow.tasks:
        if task.status != WorkflowStatus.PENDING:
            continue

        agent = next((a for a in workflow.agents if a.id == task.assigned_agent), None)
        if not agent:
            task.status = WorkflowStatus.FAILED
            task.error = f"Agent {task.assigned_agent} not found"
            continue

        task.status = WorkflowStatus.RUNNING
        workflow.updated_at = datetime.now()

        result = await run_agent_task(agent, task, context)

        if result.get("success"):
            task.status = WorkflowStatus.COMPLETED
            task.output_data = result.get("output", {})
            task.completed_at = datetime.now()
            context["shared_data"][task.id] = task.output_data
        else:
            task.status = WorkflowStatus.FAILED
            task.error = result.get("error", "Unknown error")

        workflow.updated_at = datetime.now()

    if all(t.status == WorkflowStatus.COMPLETED for t in workflow.tasks):
        workflow.status = WorkflowStatus.COMPLETED
    elif any(t.status == WorkflowStatus.FAILED for t in workflow.tasks):
        workflow.status = WorkflowStatus.FAILED

    workflow.updated_at = datetime.now()


@app.get("/")
async def root():
    return {
        "name": "AutoFlow-AI",
        "version": "1.0.0",
        "description": "Intelligent Multi-Agent Workflow Automation Platform",
        "endpoints": {
            "workflows": "/api/workflows",
            "agents": "/api/agents",
            "execute": "/api/workflows/{id}/execute",
            "status": "/api/workflows/{id}/status"
        }
    }


@app.get("/api/agents")
async def list_agents():
    agents = {**{a.id: a for a in DEFAULT_AGENTS}, **agents_db}
    return {
        "agents": [
            {
                "id": a.id,
                "name": a.name,
                "role": a.role.value,
                "capabilities": a.capabilities,
                "model": a.model
            }
            for a in agents.values()
        ]
    }


@app.post("/api/agents")
async def create_agent(agent_data: Dict[str, Any]):
    agent = Agent(
        id=agent_data.get("id", f"agent_{len(agents_db)}"),
        name=agent_data["name"],
        role=AgentRole(agent_data["role"]),
        capabilities=agent_data.get("capabilities", []),
        system_prompt=agent_data.get("system_prompt", ""),
        model=agent_data.get("model", "gpt-4o-mini"),
        temperature=agent_data.get("temperature", 0.3)
    )
    agents_db[agent.id] = agent
    return {"id": agent.id, "message": "Agent created successfully"}


@app.get("/api/workflows")
async def list_workflows():
    return {
        "workflows": [
            {
                "id": w.id,
                "name": w.name,
                "description": w.description,
                "status": w.status.value,
                "task_count": len(w.tasks),
                "created_at": w.created_at.isoformat(),
                "updated_at": w.updated_at.isoformat()
            }
            for w in workflows_db.values()
        ]
    }


@app.post("/api/workflows")
async def create_workflow(request: WorkflowRequest):
    import uuid
    workflow_id = str(uuid.uuid4())[:8]

    agents = []
    for ac in request.agent_configs:
        agent_id = ac.get("id") or ac.get("agent_id")
        if agent_id in [a.id for a in DEFAULT_AGENTS]:
            agents.append(next(a for a in DEFAULT_AGENTS if a.id == agent_id))
        elif agent_id in agents_db:
            agents.append(agents_db[agent_id])

    tasks = []
    for td in request.task_definitions:
        task = Task(
            id=td.get("id", f"task_{len(tasks)}"),
            name=td["name"],
            description=td["description"],
            assigned_agent=td.get("assigned_agent"),
            input_data=td.get("input_data", {})
        )
        tasks.append(task)

    workflow = Workflow(
        id=workflow_id,
        name=request.name,
        description=request.description,
        agents=agents,
        tasks=tasks
    )

    workflows_db[workflow_id] = workflow
    return {"id": workflow_id, "message": "Workflow created successfully"}


@app.get("/api/workflows/{workflow_id}")
async def get_workflow(workflow_id: str):
    workflow = workflows_db.get(workflow_id)
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")

    return {
        "id": workflow.id,
        "name": workflow.name,
        "description": workflow.description,
        "status": workflow.status.value,
        "agents": [
            {"id": a.id, "name": a.name, "role": a.role.value}
            for a in workflow.agents
        ],
        "tasks": [
            {
                "id": t.id,
                "name": t.name,
                "description": t.description,
                "assigned_agent": t.assigned_agent,
                "status": t.status.value,
                "input_data": t.input_data,
                "output_data": t.output_data,
                "error": t.error,
                "created_at": t.created_at.isoformat(),
                "completed_at": t.completed_at.isoformat() if t.completed_at else None
            }
            for t in workflow.tasks
        ],
        "created_at": workflow.created_at.isoformat(),
        "updated_at": workflow.updated_at.isoformat()
    }


@app.post("/api/workflows/{workflow_id}/execute")
async def execute_workflow_endpoint(workflow_id: str, background_tasks: BackgroundTasks):
    workflow = workflows_db.get(workflow_id)
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")

    if workflow.status == WorkflowStatus.RUNNING:
        raise HTTPException(status_code=400, detail="Workflow already running")

    background_tasks.add_task(execute_workflow, workflow_id)
    return {"message": "Workflow execution started", "workflow_id": workflow_id}


@app.get("/api/workflows/{workflow_id}/status")
async def get_workflow_status(workflow_id: str):
    workflow = workflows_db.get(workflow_id)
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")

    completed = sum(1 for t in workflow.tasks if t.status == WorkflowStatus.COMPLETED)
    failed = sum(1 for t in workflow.tasks if t.status == WorkflowStatus.FAILED)
    running = sum(1 for t in workflow.tasks if t.status == WorkflowStatus.RUNNING)
    pending = sum(1 for t in workflow.tasks if t.status == WorkflowStatus.PENDING)

    return {
        "workflow_id": workflow_id,
        "status": workflow.status.value,
        "progress": {
            "total": len(workflow.tasks),
            "completed": completed,
            "failed": failed,
            "running": running,
            "pending": pending
        },
        "updated_at": workflow.updated_at.isoformat()
    }


@app.post("/api/agents/chat")
async def agent_chat(message: AgentMessage):
    agent = agents_db.get(message.agent_id)
    if not agent:
        agent = next((a for a in DEFAULT_AGENTS if a.id == message.agent_id), None)

    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    llm = get_llm(agent.model, agent.temperature)
    messages = [
        SystemMessage(content=agent.system_prompt),
        HumanMessage(content=message.message)
    ]

    try:
        response = await llm.ainvoke(messages)
        return {"response": response.content, "agent_id": agent.id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
