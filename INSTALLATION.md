# 🚀 Installation Guide

## Quick Setup

```bash
# 1. Create environment
uv venv --python=3.12 .venv
source .venv/bin/activate

# 2. Install dependencies
uv pip install -r requirements.txt

# 3. Test system
uv run python test_note_graph.py

# 4. Run demo
uv run python demo.py

# 5. Launch web interface
uv run python gradio_app.py
```

## API Key Setup

```bash
export OPENAI_API_KEY="your-openai-api-key"
```

## Verify Installation

All tests should pass:

```bash
✅ Vector operations test passed
✅ Database operations test passed
✅ Embeddings and search test passed
✅ Knowledge graph test passed
✅ LLM integration test passed

🏆 Test Results: 5/5 tests passed
🎉 All tests passed! NoteGraph is working correctly.
```

## Access Web Interface

Navigate to `http://localhost:7860` after launching `gradio_app.py`.

## Files Created

- `note_graph.db`: SQLite database with vector extensions
- `demo_notes.db`: Sample database from demo script