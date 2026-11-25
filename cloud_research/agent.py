"""Evidence workers plugged into the actual upstream DAG orchestrator."""
import asyncio
import json
import os
import uuid
from pathlib import Path

from .io import read_rows, write_json
from .schema import tokens


class LocalSearch:
    name = "local_search"

    def __init__(self, path):
        self.documents = read_rows(path)
        if not self.documents or any(not isinstance(d.get("text"), str) or not d["text"].strip() for d in self.documents):
            raise ValueError("Local corpus requires nonempty documents with title/text fields")

    async def execute(self, query, top_n=5):
        query_terms = set(tokens(query))
        ranked = sorted(enumerate(self.documents), key=lambda pair: (
            -len(query_terms & set(tokens(pair[1].get("title", "") + " " + pair[1]["text"]))), pair[0]))
        return {"results": [{"title": d.get("title", "Local document"),
                             "url": d.get("url", f"local:document-{index}"), "snippet": d["text"]}
                            for index, d in ranked[:top_n]]}


def evidence_from_results(results, namespace=""):
    evidence = []
    for item in results:
        # Sentence-level evidence is used both in HotpotQA and deployment.
        import re
        for index, sentence in enumerate(re.split(r"(?<=[.!?。！？])\s+|\n+", item.get("snippet", ""))):
            if sentence.strip():
                evidence.append(dict(id=f"{namespace}E{len(evidence)+1}", title=item.get("title", "Source"),
                    text=sentence.strip(), sentence_index=index, url=item.get("url", "")))
    return evidence


class PolicyResponse(dict):
    """Upstream uses both result.get('content') and result.content."""
    @property
    def content(self):
        return self.get("content", "")


class GeneralPolicy:
    """The unmodified base serves planner/reviewer; the adapter serves only QA."""
    tools = None
    was_truncated = False

    def __init__(self, answerer):
        self.answerer = answerer

    def __call__(self, messages):
        return PolicyResponse(content=self.answerer.generate_prompt(messages, base=True, budget=6144, max_new_tokens=1024),
                              tool_calls=[])


class MockAnswerer:
    """CPU wiring demonstration, deliberately not an evaluation model."""
    def answer(self, question, evidence):
        if not evidence:
            raise ValueError("No evidence")
        return {"answer": "MOCK ONLY: " + evidence[0]["text"], "citations": [evidence[0]["id"]], "evidence": evidence}


class MockPolicy:
    tools = None
    was_truncated = False

    def __call__(self, messages):
        text = "\n".join(m["content"] for m in messages)
        if "research planner" in text:
            return PolicyResponse(content=json.dumps({"sub_tasks": [
                {"task_id": "find", "task_type": "search", "description": "Find supporting evidence", "dependencies": []},
                {"task_id": "check", "task_type": "verify", "description": "Check supporting evidence", "dependencies": ["find"]}
            ]}))
        if "Red Agent" in text:
            return PolicyResponse(content='{"score":9,"issues":[]}')
        return PolicyResponse(content="# MOCK wiring report\n\n" + text[-3500:] + "\n\nOverall Confidence: 0.00")


async def run_research(question, answerer, search, policy, output, full_agent=False, embedding_model=None):
    # Avoid upstream's implicit third-party endpoint default.
    os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
    from src.orchestrator.agent_pool import AgentPool
    from src.orchestrator.orchestrator import Orchestrator
    from src.orchestrator.schemas import AgentResult, AgentStatus, RunConfig
    from src.planner.planner import Planner
    from src.planner.budget_tracker import BudgetTracker

    audit = []

    class EvidenceWorker:
        def __init__(self, name):
            self.name, self.policy, self.tools = name, policy, []

        async def run(self, task, context):
            try:
                found = await search.execute(query=question + " " + task.description, top_n=5)
                if found.get("error"):
                    raise RuntimeError(str(found["error"]))
                # E IDs are model-local; task IDs are added when rendering report citations.
                evidence = evidence_from_results(found.get("results", []))
                result = await asyncio.to_thread(answerer.answer, task.description + "\nResearch question: " + question, evidence)
                sources = {e["id"]: e for e in result["evidence"]}
                citation_lines = [f'[{task.task_id}:{eid}] {sources[eid]["title"]} {sources[eid].get("url", "")}'
                                  for eid in result["citations"]]
                text = result["answer"] + "\n" + "\n".join(citation_lines)
                audit.append(dict(task_id=task.task_id, question=task.description, result=result))
                return AgentResult(task_id=task.task_id, status=AgentStatus.SUCCESS,
                    output=text, confidence=0.5, trajectory=[{"role": "tool", "name": search.name, "result": found}])
            except Exception as error:
                audit.append(dict(task_id=task.task_id, error=str(error)))
                return AgentResult(task_id=task.task_id, status=AgentStatus.FAILED, output=str(error), confidence=0.)

    class EvidencePool(AgentPool):
        def _create_agent(self, type_key):
            return EvidenceWorker(f"evidence_{type_key}")

    memory, compressor, adversarial = None, None, None
    review_history = []
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if full_agent:
        if not embedding_model or not Path(embedding_model).is_dir():
            raise ValueError("--full-agent requires --embedding-model pointing to downloaded MiniLM files")
        from src.memory.embedder import Embedder
        from src.memory.memory_store import SharedMemoryStore
        from src.compressor.compressor import ContextCompressor
        from src.adversarial.loop import AdversarialLoop
        from src.adversarial.red_agent import RedAgent
        from src.adversarial.blue_agent import BlueAgent
        embedder = Embedder(model_name=embedding_model)
        if not embedder.is_available:
            raise RuntimeError("Embedding load failed; refusing random embedding fallback")
        memory = SharedMemoryStore(db_path=str(output / "memory.sqlite"), embedder=embedder, session_id=str(uuid.uuid4()))
        compressor = ContextCompressor(llm_policy=policy, embedder=embedder, budget=6144, output_reserve=1024)
        class LoggedAdversarialLoop(AdversarialLoop):
            async def run(self, report):
                revised, history = await super().run(report)
                review_history.extend(history)
                return revised, history
        adversarial = LoggedAdversarialLoop(RedAgent(policy=policy), BlueAgent(policy=policy, tools=[]),
                                            policy=policy, max_rounds=2)
    engine = Orchestrator(planner=Planner(policy=policy),
        agent_pool=EvidencePool(policy_factory=lambda: policy), budget_tracker=BudgetTracker(),
        memory_store=memory, compressor=compressor, adversarial_loop=adversarial, summarizer_policy=policy)
    report = await engine.run(question, config=RunConfig(max_concurrent=1, max_sub_questions=3,
        max_replan_rounds=1, global_timeout_seconds=600, enable_adversarial=full_agent, enable_evolution=False))
    write_json(output / "evidence_trace.json", audit)
    write_json(output / "adversarial_history.json", review_history)
    (output / "report.md").write_text(report.content, encoding="utf-8")
    write_json(output / "run.json", dict(query=question, mock=isinstance(answerer, MockAnswerer),
        full_agent=full_agent, evidence_tasks=len(audit), confidence=report.confidence,
        adversarial_rounds=len(review_history),
        note="Confidence is an upstream heuristic, not calibrated factual accuracy. Inspect evidence_trace.json."))
    if not audit or not any("result" in a for a in audit):
        raise RuntimeError("No evidence task succeeded; inspect report.md and evidence_trace.json")
    return report


def research(args):
    from .model import EvidenceAnswerer
    if args.mock and args.full_agent:
        raise ValueError("Mock covers DAG wiring only; full-agent requires real models")
    if args.mock and args.search != "local":
        raise ValueError("Mock requires --search local")
    if args.mock:
        answerer, policy = MockAnswerer(), MockPolicy()
    else:
        if not args.model:
            raise ValueError("Research requires --model (or --mock)")
        answerer = EvidenceAnswerer(args.model, args.adapter, args.max_prompt_tokens)
        policy = GeneralPolicy(answerer)
    if args.search == "local":
        search = LocalSearch(args.corpus)
    else:
        from src.tools.web_search import WebSearchTool
        search = WebSearchTool(backend="bocha")
        if not os.getenv("BOCHA_API_KEY"):
            raise ValueError("Live search requires BOCHA_API_KEY; it can incur provider charges")
    async def execute():
        try:
            return await run_research(args.query, answerer, search, policy, args.output,
                                      args.full_agent, args.embedding_model)
        finally:
            if args.search == "bocha":
                await search.close_session()
    asyncio.run(execute())
    print(f"Report: {Path(args.output).resolve() / 'report.md'}")
