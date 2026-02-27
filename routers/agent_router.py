"""
Agent Router — individual REST endpoints for each research agent/feature.

Each endpoint runs the minimum required sub-pipeline and returns
a standardized JSON response:
{
    "success": true/false,
    "data": ...,
    "metadata": { "agent": "...", "timestamp": "...", "processing_time": "..." }
}
"""

import time
import logging
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.paper_search import search_papers, PaperResult
from services.knowledge_graph import KnowledgeGraphBuilder
from agents.summarizer_agent import SummarizerAgent
from agents.comparison_agent import ComparisonAgent
from agents.insight_agent import InsightAgent
from agents.gap_agent import GapDetectionAgent
from agents.literature_agent import LiteratureReviewAgent
from agents.novelty_agent import NoveltyAgent
from agents.trend_agent import TrendAgent
from agents.critique_agent import CritiqueAgent
from agents.roadmap_agent import RoadmapAgent
from agents.intent_router import IntentRouter
from agents.orchestrator import AgentOrchestrator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Agent Endpoints"])


# ─────────────────── Helpers ───────────────────

def _ok(data: Any, agent: str, elapsed: float) -> Dict[str, Any]:
    """Wrap data in the standardized success response."""
    return {
        "success": True,
        "data": data,
        "metadata": {
            "agent": agent,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "processing_time": f"{elapsed:.2f}s",
        },
    }


def _fail(agent: str, detail: str, elapsed: float) -> Dict[str, Any]:
    """Wrap error in the standardized failure response (used before raising)."""
    return {
        "success": False,
        "data": None,
        "metadata": {
            "agent": agent,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "processing_time": f"{elapsed:.2f}s",
        },
        "error": detail,
    }


async def _search_and_summarize(query: str):
    """Shared helper: search papers + summarize (needed by most endpoints)."""
    papers = await search_papers(query)
    if not papers:
        raise ValueError("No papers found for this query")
    summarizer = SummarizerAgent()
    summaries = await summarizer.run(papers)
    return papers, summaries


# ─────────────────── Request Schemas ───────────────────

class QueryBody(BaseModel):
    query: str = Field(..., min_length=1, description="Research question or topic")


class PaperSearchBody(BaseModel):
    query: str = Field(..., min_length=1)
    max_results: int = Field(default=10, ge=1, le=50)


class SurveyBody(BaseModel):
    query: str = Field(..., min_length=1, description="Topic for the auto-survey")


# ─────────────────── 1. Paper Search ───────────────────

@router.post("/papers/search")
async def paper_search(body: PaperSearchBody):
    """Search arXiv + PubMed for papers matching the query."""
    start = time.time()
    try:
        papers = await search_papers(body.query)
        data = [p.to_dict() for p in papers]
        return _ok(data, "paper_search", time.time() - start)
    except Exception as e:
        logger.error(f"Paper search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 2. RAG Query (full pipeline) ───────────────────

@router.post("/rag/query")
async def rag_query(body: QueryBody):
    """
    Run the full multi-agent pipeline and return the 16-section output.
    This is the main RAG endpoint — retrieves papers, chains all agents.
    """
    start = time.time()
    try:
        orchestrator = AgentOrchestrator()
        result = await orchestrator.run(body.query)
        return _ok(result, "orchestrator", time.time() - start)
    except Exception as e:
        logger.error(f"RAG pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 3. Comparison ───────────────────

@router.post("/compare")
async def compare(body: QueryBody):
    """
    Search papers → summarize → run ComparisonAgent.
    Returns methodology similarities/differences and performance trade-offs.
    """
    start = time.time()
    try:
        papers, summaries = await _search_and_summarize(body.query)
        comparison_agent = ComparisonAgent()
        comparison = await comparison_agent.run(summaries)
        data = {
            "comparison": comparison,
            "papers_analyzed": len(papers),
        }
        return _ok(data, "comparison_agent", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 4. Research Gaps ───────────────────

@router.post("/research-gaps")
async def research_gaps(body: QueryBody):
    """
    Search → summarize → compare + insight (parallel) → gap analysis.
    Returns repeated limitations, underexplored combinations, novel directions.
    """
    start = time.time()
    try:
        import asyncio

        papers, summaries = await _search_and_summarize(body.query)

        comparison_agent = ComparisonAgent()
        insight_agent = InsightAgent()
        results = await asyncio.gather(
            comparison_agent.run(summaries),
            insight_agent.run(summaries),
            return_exceptions=True,
        )
        comparison = results[0] if not isinstance(results[0], Exception) else {}
        insights = results[1] if not isinstance(results[1], Exception) else {}

        gap_agent = GapDetectionAgent()
        gaps = await gap_agent.run(summaries, comparison, insights)
        data = {
            "gaps": gaps,
            "insights": insights,
            "papers_analyzed": len(papers),
        }
        return _ok(data, "gap_agent", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Research gaps failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 5. Auto-Survey / Literature Review ───────────────────

@router.post("/survey/generate")
async def generate_survey(body: SurveyBody):
    """
    Full sub-pipeline → LiteratureReviewAgent.
    Returns a markdown literature review.
    """
    start = time.time()
    try:
        import asyncio

        papers, summaries = await _search_and_summarize(body.query)

        comparison_agent = ComparisonAgent()
        insight_agent = InsightAgent()
        parallel = await asyncio.gather(
            comparison_agent.run(summaries),
            insight_agent.run(summaries),
            return_exceptions=True,
        )
        comparison = parallel[0] if not isinstance(parallel[0], Exception) else {}
        insights = parallel[1] if not isinstance(parallel[1], Exception) else {}

        gap_agent = GapDetectionAgent()
        gaps = await gap_agent.run(summaries, comparison, insights)

        lit_agent = LiteratureReviewAgent()
        review = await lit_agent.run(summaries, comparison, insights, gaps)

        data = {
            "literature_review": review,
            "papers_analyzed": len(papers),
            "sections": [
                "Background",
                "Taxonomy of Approaches",
                "Comparative Discussion",
                "Key Limitations",
                "Identified Research Gaps",
                "Future Work Directions",
            ],
        }
        return _ok(data, "literature_agent", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Survey generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 6. Knowledge Graph ───────────────────

@router.post("/knowledge-graph")
async def knowledge_graph(body: QueryBody):
    """
    Search → summarize → insight → KnowledgeGraphBuilder.
    Returns nodes, edges, centrality, hidden connections.
    """
    start = time.time()
    try:
        papers, summaries = await _search_and_summarize(body.query)
        insight_agent = InsightAgent()
        insights = await insight_agent.run(summaries)

        kg = KnowledgeGraphBuilder()
        kg_result = await kg.build(summaries, insights)
        data = {
            "knowledge_graph": kg_result,
            "papers_analyzed": len(papers),
        }
        return _ok(data, "knowledge_graph", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Knowledge graph failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 7. Trend Forecast ───────────────────

@router.post("/trends")
async def trend_forecast(body: QueryBody):
    """
    Search → summarize → insight → TrendAgent.
    Returns rising/declining topics, predictions, emerging tools.
    """
    start = time.time()
    try:
        papers, summaries = await _search_and_summarize(body.query)
        insight_agent = InsightAgent()
        insights = await insight_agent.run(summaries)

        trend_agent = TrendAgent()
        trends = await trend_agent.run(body.query, summaries, insights)
        data = {
            "trends": trends,
            "papers_analyzed": len(papers),
        }
        return _ok(data, "trend_agent", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Trend forecast failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 8. Novelty Score ───────────────────

@router.post("/novelty")
async def novelty_score(body: QueryBody):
    """
    Search → summarize → insight → NoveltyAgent.
    Returns 0-100 novelty score with sub-dimensions.
    """
    start = time.time()
    try:
        papers, summaries = await _search_and_summarize(body.query)
        insight_agent = InsightAgent()
        insights = await insight_agent.run(summaries)

        novelty_agent = NoveltyAgent()
        novelty = await novelty_agent.run(body.query, summaries, insights)
        data = {
            "novelty": novelty,
            "papers_analyzed": len(papers),
        }
        return _ok(data, "novelty_agent", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Novelty scoring failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 9. Critique ───────────────────

@router.post("/critique")
async def critique(body: QueryBody):
    """
    Search → summarize → compare → CritiqueAgent.
    Returns scientific critique + argument strength analysis.
    """
    start = time.time()
    try:
        papers, summaries = await _search_and_summarize(body.query)
        comparison_agent = ComparisonAgent()
        comparison = await comparison_agent.run(summaries)

        critique_agent = CritiqueAgent()
        critique_result = await critique_agent.run(summaries, comparison)
        data = {
            "critique": critique_result,
            "papers_analyzed": len(papers),
        }
        return _ok(data, "critique_agent", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Critique failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 10. Roadmap ───────────────────

@router.post("/roadmap")
async def roadmap(body: QueryBody):
    """
    Search → summarize → compare + insight → gaps → RoadmapAgent.
    Returns 30-day researcher roadmap with project ideas.
    """
    start = time.time()
    try:
        import asyncio

        papers, summaries = await _search_and_summarize(body.query)

        comparison_agent = ComparisonAgent()
        insight_agent = InsightAgent()
        parallel = await asyncio.gather(
            comparison_agent.run(summaries),
            insight_agent.run(summaries),
            return_exceptions=True,
        )
        comparison = parallel[0] if not isinstance(parallel[0], Exception) else {}
        insights = parallel[1] if not isinstance(parallel[1], Exception) else {}

        gap_agent = GapDetectionAgent()
        gaps = await gap_agent.run(summaries, comparison, insights)

        roadmap_agent = RoadmapAgent()
        roadmap_result = await roadmap_agent.run(body.query, summaries, gaps)
        data = {
            "roadmap": roadmap_result,
            "papers_analyzed": len(papers),
        }
        return _ok(data, "roadmap_agent", time.time() - start)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Roadmap generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────── 11. Dashboard Summary ───────────────────

@router.get("/dashboard/summary")
async def dashboard_summary():
    """
    Returns system status information for the dashboard.
    No heavy computation — just agent metadata.
    """
    start = time.time()
    agents_info = [
        {"name": "Summarizer", "key": "summarizer", "status": "active", "description": "Produces structured summaries for each paper"},
        {"name": "Comparison", "key": "comparison", "status": "active", "description": "Cross-paper comparative analysis"},
        {"name": "Insight", "key": "insight", "status": "active", "description": "Extracts cross-paper themes and patterns"},
        {"name": "Gap Detection", "key": "gap", "status": "active", "description": "Identifies research gaps and opportunities"},
        {"name": "Literature Review", "key": "literature", "status": "active", "description": "Generates structured literature reviews"},
        {"name": "Novelty Scorer", "key": "novelty", "status": "active", "description": "Scores research novelty 0-100"},
        {"name": "Trend Forecaster", "key": "trend", "status": "active", "description": "Forecasts research directions"},
        {"name": "Critique", "key": "critique", "status": "active", "description": "Scientific methodology critique"},
        {"name": "Roadmap", "key": "roadmap", "status": "active", "description": "30-day researcher learning plan"},
        {"name": "Knowledge Graph", "key": "knowledge_graph", "status": "active", "description": "Builds research concept graphs"},
        {"name": "Intent Router", "key": "intent_router", "status": "active", "description": "Classifies user query intent"},
    ]
    data = {
        "agents": agents_info,
        "total_agents": len(agents_info),
        "system_status": "operational",
        "pipeline_version": "4.0",
        "sources": ["arXiv", "PubMed"],
    }
    return _ok(data, "system", time.time() - start)


# ─────────────────── 12. Agent Status ───────────────────

@router.get("/agents/status")
async def agents_status():
    """Returns the status of all agents in the system."""
    start = time.time()
    agents = [
        {"name": "Paper Finder", "key": "paper_search", "status": "active", "description": "Searches arXiv and PubMed for relevant papers"},
        {"name": "Summarizer", "key": "summarizer", "status": "active", "description": "Produces structured summaries for each paper"},
        {"name": "Method Comparator", "key": "comparison", "status": "active", "description": "Cross-paper methodology comparison"},
        {"name": "Insight Extractor", "key": "insight", "status": "active", "description": "Extracts cross-paper themes, methods, datasets"},
        {"name": "Gap Identifier", "key": "gap", "status": "active", "description": "Identifies research gaps and novel directions"},
        {"name": "Literature Reviewer", "key": "literature", "status": "active", "description": "Generates structured literature reviews"},
        {"name": "Novelty Scorer", "key": "novelty", "status": "active", "description": "Scores research novelty 0-100"},
        {"name": "Trend Forecaster", "key": "trend", "status": "active", "description": "Forecasts 1-year and 3-year research trends"},
        {"name": "Critique Engine", "key": "critique", "status": "active", "description": "Scientific methodology and argument strength critique"},
        {"name": "Roadmap Planner", "key": "roadmap", "status": "active", "description": "Generates 30-day researcher learning roadmaps"},
        {"name": "Knowledge Graph Builder", "key": "knowledge_graph", "status": "active", "description": "Builds and analyzes research concept graphs"},
    ]
    return _ok(agents, "system", time.time() - start)
