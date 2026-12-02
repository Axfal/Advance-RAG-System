"""Unit tests for MemoryManager and ConversationContext."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.memory_manager import ConversationContext, MemoryManager


def test_conversation_context_tracks_products_and_price():
    ctx = ConversationContext()
    sources = [
        {
            "product_info": "HMW-20DGS-20L Digital Grill Microwave Oven",
            "model": "HMW-20DGS",
            "category": "Home Appliances/Microwave Ovens/Grill Series",
            "price_rs": 60899,
        }
    ]
    ctx.update_from_sources(sources, "Show microwave ovens under 65k")

    assert "HMW-20DGS-20L Digital Grill Microwave Oven" in ctx.current_products
    assert "HMW-20DGS" in ctx.mentioned_models
    assert "microwave" in ctx.product_categories
    assert ctx.last_query_type == "price_inquiry"
    assert ctx.last_price_range == {"max": 65000}
    assert ctx.get_dominant_product_category() == "microwave"


def test_memory_manager_sqlite_persistence(tmp_path):
    db_file = str(tmp_path / "memory.db")
    manager = MemoryManager(memory_window=3, db_path=db_file)

    ctx = manager.get_context("sess_1")
    ctx.update_from_sources(
        [{"product_info": "HRF-622ICG Refrigerator", "model": "HRF-622ICG"}],
        "HRF-622ICG price?",
    )
    manager.save_conversation("HRF-622ICG price?", "The price is Rs 250,000.", "sess_1")

    # Reload from SQLite in a fresh MemoryManager instance
    reloaded = MemoryManager(memory_window=3, db_path=db_file)
    assert reloaded.session_exists("sess_1")
    history = reloaded.get_history("sess_1")
    assert len(history) == 2
    assert history[0].content == "HRF-622ICG price?"
    reloaded_ctx = reloaded.get_context("sess_1")
    assert "HRF-622ICG" in reloaded_ctx.mentioned_models

    # Clear single session
    assert reloaded.clear_session("sess_1") is True
    assert reloaded.session_exists("sess_1") is False


def test_memory_window_truncation():
    manager = MemoryManager(memory_window=2, db_path=None)
    for idx in range(4):
        manager.save_conversation(f"Q{idx}", f"A{idx}", "window_sess")

    history = manager.get_history("window_sess")
    assert len(history) == 4  # 2 exchanges = 4 messages
    assert history[0].content == "Q2"
    assert history[-1].content == "A3"
