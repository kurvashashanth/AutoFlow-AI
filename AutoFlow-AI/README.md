# AutoFlow-AI 🤖

An intelligent multi-agent workflow automation platform built with LangGraph, LLMs, and tool-calling capabilities.

## Features

- **Multi-Agent Architecture**: Planner, Researcher, Coder, Reviewer, and Coordinator agents
- **LangGraph Integration**: Stateful workflow orchestration with conditional edges
- **Flexible LLM Support**: OpenAI GPT and Anthropic Claude models
- **REST API**: FastAPI-based API for workflow management
- **Real-time Monitoring**: Track workflow progress and task status
- **Extensible Design**: Custom agents, tools, and workflows

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Planner   │────▶│ Coordinator │────▶│ Researcher  │
└─────────────┘     └─────────────┘     └─────────────┘
                           │                    │
                           ▼                    ▼
                    ┌─────────────┐     ┌─────────────┐
                    │   Coder     │     │  Reviewer   │
                    └─────────────┘     └─────────────┘
                           │                    │
                           └────────┬────────────┘
                                    ▼
                              ┌─────────────┐
                              │ Coordinator │
                              └─────────────┘
```

## Installation

```bash
# Clone the repository
git clone https://github.com/kurvashashanth/AutoFlow-AI.git
cd AutoFlow-AI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Create a `.env` file with your API keys:

```env
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
```

## Usage

### Starting the API Server

```bash
python main.py
```

The server will start at `http://localhost:8000`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check and info |
| GET | `/api/agents` | List available agents |
| POST | `/api/agents` | Create custom agent |
| GET | `/api/workflows` | List all workflows |
| POST | `/api/workflows` | Create new workflow |
| GET | `/api/workflows/{id}` | Get workflow details |
| POST | `/api/workflows/{id}/execute` | Execute workflow |
| GET | `/api/workflows/{id}/status` | Get workflow status |
| POST | `/api/agents/chat` | Chat with an agent |

### Example: Create and Execute a Workflow

```bash
curl -X POST http://localhost:8000/api/workflows \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Build Todo API",
    "description": "Create a REST API for todo list with CRUD operations",
    "agent_configs": [
      {"id": "planner"},
      {"id": "coder"},
      {"id": "reviewer"}
    ],
    "task_definitions": [
      {
        "id": "plan",
        "name": "Plan API Structure",
        "description": "Design the API endpoints and data models",
        "assigned_agent": "planner"
      },
      {
        "id": "implement",
        "name": "Implement API",
        "description": "Write FastAPI code for todo CRUD operations",
        "assigned_agent": "coder",
        "input_data": {"language": "python", "framework": "fastapi"}
      },
      {
        "id": "review",
        "name": "Review Code",
        "description": "Review implementation for best practices",
        "assigned_agent": "reviewer"
      }
    ]
  }'
```

### Using the LangGraph Engine Directly

```python
from workflow import run_workflow
import asyncio

async def main():
    result = await run_workflow(
        "Create a REST API for a todo list application with CRUD operations",
        {"language": "python", "framework": "fastapi"}
    )
    print(result)

asyncio.run(main())
```

## Project Structure

```
AutoFlow-AI/
├── main.py              # FastAPI REST API server
├── workflow.py          # LangGraph workflow engine
├── requirements.txt     # Python dependencies
├── .env.example         # Environment template
└── README.md            # This file
```

## Custom Agents

Create custom agents with specific capabilities:

```python
from workflow import WorkflowEngine, WorkflowAgent, AgentType

engine = WorkflowEngine()

engine.agents["custom"] = WorkflowAgent(
    name="Custom Agent",
    agent_type=AgentType.CODER,
    system_prompt="Your specialized prompt here...",
    model="gpt-4o-mini",
    temperature=0.2
)
```

## Tools Integration

Add tools to agents for extended capabilities:

```python
from langchain_core.tools import tool

@tool
def search_web(query: str) -> str:
    """Search the web for information."""
    # Implementation here
    return results

engine.agents["researcher"].tools.append(search_web)
```

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

```bash
black .
isort .
flake8 .
```

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

```bash
docker build -t autoflow-ai .
docker run -p 8000:8000 --env-file .env autoflow-ai
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Author

**Kurva Shashanth** - [GitHub](https://github.com/kurvashashanth)

---

*AutoFlow-AI: Automate intelligently, build efficiently.*