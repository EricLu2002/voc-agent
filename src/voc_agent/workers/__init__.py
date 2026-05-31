from voc_agent.workers.retriever import RetrieverWorker
from voc_agent.workers.analyst import AnalystWorker
from voc_agent.workers.absa import ABSAWorker
from voc_agent.workers.calculator import CalculatorWorker


def build_worker_registry() -> dict:
    """Return the default worker registry for M0."""
    return {
        "retriever":  RetrieverWorker(),
        "analyst":    AnalystWorker(),
        "absa":       ABSAWorker(),
        "calculator": CalculatorWorker(),
    }
