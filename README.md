# AutoStream Conversational Agent

This is a Machine Learning Intern assignment project.
It’s a small conversational agent for a SaaS product called AutoStream.
The goal is to show intent detection, retrieval-based Q&A, and a basic lead capture flow.
It runs as a CLI and keeps state across turns using LangGraph.

## 1. Project Overview

I built this to simulate a product chat assistant for AutoStream.
It answers plan/policy questions from a local knowledge base.
If the user shows sign-up intent, it switches into lead capture.
It collects name/email/platform over multiple turns.
Once all fields are present, it calls a mock lead capture tool.

## 2. What the Agent Does

Flow (high level):

1. The user sends a message.
2. The agent classifies the intent: greeting, product question, or high intent.
3. If it’s a product question, it retrieves relevant KB chunks and answers from that context.
4. If it’s high intent, it starts collecting lead details (name, email, platform).
5. When the lead details are complete, it calls a mock API/tool once.

## 3. Tech Used

- Python
- LangGraph
- Grok (LLM)
- FAISS + sentence-transformers embeddings

## 4. How It Works (Simple Explanation)

### Intent detection

- The latest user message is sent to the intent classifier.
- It returns one label: `greeting`, `product_query`, or `high_intent`.
- If a lead is in progress (`pending_lead=True`), the agent does not re-route away from lead capture.

### RAG (answering from the knowledge base)

- The knowledge base lives in `data/autostream_kb.json`.
- At runtime it is loaded, split into chunks, embedded, and indexed in FAISS.
- For a question, the retriever pulls the top relevant chunks.
- The QA prompt tells the LLM to answer only from those chunks.
- If the context doesn’t contain the answer, the code returns `INSUFFICIENT_CONTEXT` and the agent replies that it can’t find it in the KB.

### Lead capture flow

- When intent is `high_intent`, the graph sets `pending_lead=True`.
- The lead node tries to extract `name`, `email`, and `platform` from the user’s messages.
- If anything is missing, it asks the user for just the missing fields.
- When all fields exist and the email is valid, the tool node calls `mock_lead_capture(...)`.
- After the call, it sets `lead_submitted=True` so it won’t run again.

### State management (`pending_lead`, `lead_submitted`)

- `pending_lead`: keeps the conversation in lead-collection mode across turns.
- `lead_submitted`: marks that the mock tool already ran.
- The state also stores the full message history and the captured lead fields.

## 5. How to Run

1. Create a venv and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -U pip
   pip install langgraph langchain-core langchain-community sentence-transformers faiss-cpu pytest
   ```

2. Set environment variables:

   ```bash
   cp .env.example .env
   ```

   Then edit `.env` and set `GROK_API_KEY`.

3. Run the CLI:

   ```bash
   python app/main.py
   ```

Optional: run tests:

```bash
pytest -q
```

## 6. Example Conversation

```text
User: Hey
Agent: Hello! Ask me about AutoStream plans, policies, or demo setup.

User: I want to sign up for AutoStream.
Agent: To continue, please share the missing details: name, email, platform.

User: My name is Jeevan. jeevan@example.com. YouTube.
Agent: Thanks. Your details are captured and sent to our team.

[tool] mock_lead_capture(name="Jeevan", email="jeevan@example.com", platform="youtube")
```

## 7. Project Structure

- `app/`: CLI entrypoint, env config, prompt loading, LLM wrapper
- `graph/`: LangGraph state schema, nodes, routing
- `nlu/`: intent classifier
- `rag/`: KB loader, chunking, FAISS retriever, QA chain
- `tools/`: mock lead capture tool and validation helpers
- `prompts/`: prompt templates used by intent/RAG/lead collection
- `data/`: local knowledge base JSON
- `tests/`: pytest tests (including a full-flow integration test)
- `llm/`: empty folder (not used)

## 8. Notes

- The “API call” is a mock (`mock_lead_capture`) that prints to stdout.
- The knowledge base is local (`data/autostream_kb.json`).
- This is not deployed as a service. It’s a local CLI for the assignment.
