# Multi-Agent Race Engineer 🏎️🤖

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview
The **Multi-Agent Race Engineer** is an advanced AI-driven decision support system designed for motorsports. By leveraging a multi-agent architecture and Retrieval-Augmented Generation (RAG), the system processes real-time race data, historical circuit knowledge, and telemetry to provide dynamic, optimal pit and race strategy recommendations.

## Key Features
- **Multi-Agent Architecture**: Specialized AI agents (e.g., Strategy Agent, Weather Analyst, Orchestrator) work collaboratively to synthesize complex race data.
- **RAG-Powered Knowledge Base**: Dynamically retrieves track-specific historical data, tire wear models, and weather impacts from a dedicated vector database.
- **Deterministic & Generative Routing**: Intelligently routes predefined queries through deterministic pathways for speed, while utilizing LLMs for complex, generative strategic decisions.
- **Circuit-Aware Recommendations**: Tailors race strategies based on the nuances of specific circuits (e.g., safety car probabilities, pit lane time loss).

## System Architecture
The system is orchestrated by a central **Orchestrator Agent** that delegates tasks to specialized sub-agents based on the user's intent. 
1. **User Query** $\rightarrow$ **Orchestrator**
2. **Orchestrator** identifies the required domain (Tires, Weather, Pit Strategy).
3. **Domain Agent** queries the **RAG Knowledge Base**.
4. **Domain Agent** synthesizes the data and returns it to the **Orchestrator**.
5. **Orchestrator** formulates the final strategic recommendation.

## Tech Stack
- **Language**: Python 3.9+
- **LLM Integration**: LangChain / LlamaIndex (Framework), OpenAI / Anthropic Models
- **Vector Database**: ChromaDB / FAISS
- **Data Processing**: Pandas, NumPy

## Folder Structure
```text
Multi-Agent-Race-Engineer/
├── config/             # System and agent configurations
├── data/               # Vector DBs, raw data, and circuit JSONs
├── notebooks/          # Exploratory data analysis and agent testing
├── src/
│   ├── agents/         # Orchestrator and specialized sub-agents
│   ├── core/           # Core domain logic
│   ├── data_pipeline/  # ETL scripts for RAG knowledge bases
│   └── rag/            # Retrievers and vector DB interfaces
└── tests/              # Unit and integration test suites
```

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone https://github.com/HarshKarakasia/Multi-Agent-Race-Engineer.git
   cd Multi-Agent-Race-Engineer
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root directory and add your API keys:
   ```env
   OPENAI_API_KEY=your_api_key_here
   ```

## How to Run the Project

1. **Initialize the Vector Database**:
   ```bash
   python src/data_pipeline/ingest_to_chroma.py
   ```

2. **Run the Application**:
   ```bash
   python src/main.py
   ```

## Example Usage
> **User**: "What is the optimal pit strategy for a 2-stop race at Silverstone given the current high track temperatures?"  
> **System**: "Based on the RAG data for Silverstone and current high track temps, a Soft-Medium-Hard strategy is recommended. The high temperature accelerates thermal degradation on the Softs, meaning the first pit stop should occur around lap 12-15..."

## Future Improvements
- [ ] Real-time telemetry API integration (e.g., FastF1).
- [ ] Reinforcement Learning (RL) models for proactive strategy adjustments.
- [ ] Web-based UI/Dashboard using Streamlit or React.

## License
Distributed under the MIT License. See `LICENSE` for more information.
