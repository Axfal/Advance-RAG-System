"""Unit tests for SmartQueryProcessor."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.memory_manager import ConversationContext
from app.services.query_processor import SmartQueryProcessor


def test_intent_and_entity_extraction():
    processor = SmartQueryProcessor()
    analysis = processor.extract_query_intent_and_entities(
        "Compare HMW-20DGS and HMW-28100 microwave ovens"
    )
    assert analysis["intent"] == "comparison"
    assert "microwave" in analysis["entities"]["product_type"]
    assert "HMW-20DGS" in analysis["entities"]["model"]
    assert "HMW-28100" in analysis["entities"]["model"]


def test_price_constraint_parsing():
    processor = SmartQueryProcessor()
    assert processor.parse_price_constraints("microwaves under 65k") == {
        "price_rs": {"$lt": 65000}
    }
    assert processor.parse_price_constraints("washing machine above 80,000") == {
        "price_rs": {"$gt": 80000}
    }
    assert processor.parse_price_constraints("fridge between 100k and 200k") == {
        "price_rs": {"$gte": 100000, "$lte": 200000}
    }


def test_followup_context_resolution():
    processor = SmartQueryProcessor()
    ctx = ConversationContext()
    ctx.update_from_sources(
        [{"product_info": "HMW-20DGS-20L Digital Grill Microwave Oven", "model": "HMW-20DGS"}],
        "Tell me about HMW-20DGS microwave",
    )
    history = [
        {"type": "user", "content": "Tell me about HMW-20DGS microwave"},
        {"type": "assistant", "content": "HMW-20DGS is a 20L Digital Grill Microwave Oven."},
    ]

    resolved = processor.smart_context_selection("under 60k", ctx, history)
    assert resolved["strategy"] == "price_filter_with_context"
    assert "microwave" in resolved["enhanced_query"].lower()
    assert "under 60k" in resolved["enhanced_query"].lower()


def test_web_search_decision():
    processor = SmartQueryProcessor()
    review_decision = processor.should_use_web_search(
        "What are the reviews for HMW-20DGS?",
        docs=[{"content": "sample"}],
        context_info={"strategy": "standalone_query"},
    )
    assert review_decision["use_web_search"] is True
    assert review_decision["mode"] == "hybrid"

    local_price_decision = processor.should_use_web_search(
        "microwave under 60k",
        docs=[{"content": "a"}, {"content": "b"}, {"content": "c"}],
        context_info={"strategy": "standalone_query"},
    )
    assert local_price_decision["use_web_search"] is False
    assert local_price_decision["mode"] == "database"
