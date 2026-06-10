# Agentic Web Testing

This repository contains the experimental setup for multi-agent web testing using LLM-driven agents. 
It provides infrastructure to run browser-based test scenarios with different agent configurations, including coordinator, observer, and browser-execution agents.

## Setup

commands to execute in project root:

```
uv sync

.\.venv\Scripts\activate

$env:PYTHONPATH="src" 

uv run -m evaluation.main
```

### Create and activate the virtual environment

```bash
uv venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

## Run evaluation

```bash
python -m evaluation.main
```