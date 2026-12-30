# J*bless: a multi-agent CV screener

Reads a CV against a job description, scores the match, writes interview questions about the gaps, and has a second agent check the work before anyone relies on it.

It is a course project, not a hiring product. Scores are a starting point for a person reading CVs, not a decision.

## How it works

```mermaid
flowchart LR
    P[Candidate page] --> Q[(Redis queue)]
    D[Recruiter dashboard] --> Q
    Q --> W[Worker]
    W --> Plan
    Plan <--> Tools
    Plan --> Screen --> Questions --> Task --> Critic
    Critic -- "rejected, with the reason" --> Screen
    Critic -- "approved, or 3 attempts" --> R[Report]
    R --> D
```

1. **Queue.** An uploaded PDF is saved and added to a Redis queue. The worker takes the oldest first. If the worker stops halfway, that CV goes back to the front when it restarts.
2. **Prepare.** Emails, phone numbers and links are removed from the text. The CV is split up and stored in ChromaDB with embeddings computed on your own machine.
3. **Plan.** The planner decides which steps suit the job and can call two small tools.
4. **Screen.** The screener scores the match and lists shown and missing skills. Each "missing" skill is looked up again in that CV, so a skill described in other words is not marked as missing.
5. **Questions and task.** Two agents write interview questions and a short practical task.
6. **Critic.** The critic compares the result with the CV. If a claim is not supported, the work goes back with the reason. After three attempts the report is saved and marked **needs review**.

The workflow is built with LangGraph and runs GPT-OSS 120B through Groq. Set `MODEL_NAME` to use another Groq model. The first version used Llama 3.3 70B, which Groq has since retired for free accounts.

## Run it

You need Python 3.11 or newer, a Redis server and a [Groq API key](https://console.groq.com/keys).

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your Groq key
docker run -d -p 6379:6379 redis:7
```

Start each part in its own terminal:

```bash
python -m src.worker
streamlit run src/ui/candidate_portal.py --server.port 8501
streamlit run src/ui/recruiter_dash.py --server.port 8502
```

The candidate page is at http://localhost:8501 and the dashboard at http://localhost:8502. Edit the job description in the dashboard, or in `data/jobs/current_job.txt`.

`python -m src.summary` prints every result in the terminal.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a scripted model and an in-memory Redis, so they need no API key. They check the workflow, such as the critic loop, the queue and the removal of contact details. They do not measure how good the model's judgements are.

## Limits

- **Accuracy has not been measured.** There is no labelled set of CVs behind the scores, and the critic is the same model as the screener, so it can share its mistakes.
- **Bias has not been tested.** Names inside the CV text are not removed.
- **CV text is sent to Groq.** Only the embeddings are computed locally. Contact details are removed by pattern matching, which can miss unusual formats.
- **The dashboard has no login.** Run it only on your own machine.
- **The two planner tools return sample data**, not live salaries or a real skills database.
- **Scanned PDFs are not supported**, because there is no text recognition.

## Files

| Path | What it does |
|---|---|
| `src/ai_engine/agents.py` | The agents, their prompts and the output they must return |
| `src/ai_engine/graph.py` | The order of the steps and the critic loop |
| `src/ai_engine/rag.py` | Search inside one CV, and the second look at missing skills |
| `src/ai_engine/tools.py` | The planner's two tools |
| `src/infra/` | Queue, contact removal, Discord alerts, logging |
| `src/worker.py` | Takes CVs from the queue and saves reports |
| `src/ui/` | Candidate page and recruiter dashboard |

## Team

Built as an AI engineering course capstone by Mohammed Ruknuddin, Aakar Mathur, Mustafa Fatehi, Palak Sharma and Parina Parekh.
