# Quick Start Guide

## Installation (5 minutes)

```bash
# 1. Navigate to project directory
cd SummaryTask

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Install spaCy model
python -m spacy download en_core_web_sm
```

## Run the Demo (1 minute)

```bash
python demo.py
```

This processes the sample meeting and shows:
- Summary
- Action items with owners and due dates
- Decisions
- Open questions
- Statistics

Output saved to `output/` directory.

## Process Your Own Meeting (2 minutes)

### 1. Prepare Your Data

Create a JSON file with this format:

```json
{
  "meeting_id": "my_meeting_001",
  "utterances": [
    {
      "utt_id": "u1",
      "speaker": "Alice",
      "text": "Let's discuss the project.",
      "start_time": 0.0,
      "end_time": 2.5
    }
  ]
}
```

Timestamps are optional.

### 2. Run Pipeline

```bash
python src/cli.py process your_meeting.json --output-dir my_output
```

### 3. Check Results

```bash
# View summary
cat my_output/my_meeting_001_output.md

# View full output with debug info
cat my_output/my_meeting_001_output.json
```

## Customize Behavior (5 minutes)

Edit `config.yaml`:

### Adjust Chunking

```yaml
chunking:
  chunk_max_tokens: 2000  # Larger = fewer chunks
  drift_similarity_threshold: 0.75  # Lower = more sensitive to topic shifts
  boundary_cues:
    - "next topic"
    - "moving on"
    - "your custom phrase"
```

### Change Summary Length

```yaml
budget:
  summary_target_tokens: 500  # Increase for longer summaries
  task_target_k: 10  # Max number of tasks
```

### Add Custom Action Patterns

```yaml
encoding:
  commitment_patterns:
    - "I will"
    - "I'll handle"
    - "your custom pattern"
  deadline_patterns:
    - "by Friday"
    - "before EOD"
    - "your deadline phrase"
```

## Common Use Cases

### Batch Process Multiple Meetings

```bash
python src/cli.py batch meetings_folder/ --output-dir batch_output
```

### Change Node Granularity

For more fine-grained analysis:

```yaml
chunking:
  node_type: "edu"  # Use EDU-level nodes instead of utterances
```

### Disable GNN (Use Heuristics Only)

If you don't have a trained model:

```yaml
gnn:
  enabled: false  # Uses heuristic scoring instead
```

### Use Different Summarization Model

```yaml
summarization:
  model_name: "facebook/bart-large-cnn"  # or "t5-base"
```

## Troubleshooting

### Error: "No module named 'torch_geometric'"

GNN functionality requires PyTorch Geometric. Install it:

```bash
pip install torch-geometric
```

Or disable GNN in config:

```yaml
gnn:
  enabled: false
```

### Error: "Model download failed"

First run downloads models (sentence-transformers, BART). This is normal and only happens once.

If it fails:
1. Check internet connection
2. Try again (sometimes servers are busy)
3. Use extractive fallback:

```yaml
summarization:
  summarizer_type: "extractive"
```

### Warning: "PyTorch Geometric not available"

Non-critical. System uses heuristic scoring instead of GNN. For better results, install PyTorch Geometric.

### Slow Processing

1. **Use GPU**: Install PyTorch with CUDA
2. **Reduce chunk size**: Lower `chunk_max_tokens`
3. **Use extractive summarization**: Faster than BART
4. **Disable features**: Turn off coref or semantic edges

```yaml
graph:
  add_semantic_edges: false  # Faster
coreference:
  enabled: false  # Faster
```

## Python API Examples

### Basic Usage

```python
from pipeline import MeetingPipeline

pipeline = MeetingPipeline('config.yaml')
output = pipeline.process_from_file('meeting.json')

print(f"Summary: {output.final_summary}")
print(f"Tasks: {len(output.structured_tasks)}")
```

### Access Specific Fields

```python
# Get tasks by owner
alice_tasks = [t for t in output.structured_tasks if t.owner == 'Alice']

# Get tasks with deadlines
urgent_tasks = [t for t in output.structured_tasks if t.due_date]

# Get high-confidence tasks
confident_tasks = [t for t in output.structured_tasks if t.confidence > 0.8]

# Get decisions
if output.decisions:
    for decision in output.decisions:
        print(f"Decision: {decision}")
```

### Debug Information

```python
if output.debug:
    print(f"Chunks: {output.debug['num_chunks']}")
    print(f"Nodes: {output.debug['num_nodes']}")
    print(f"Tasks before filtering: {output.debug['num_raw_tasks']}")
    print(f"Tasks after dedup: {output.debug['num_consolidated_tasks']}")
```

## Testing

Run all tests:

```bash
pytest tests/ -v
```

Run specific test:

```bash
pytest tests/test_pipeline.py::TestChunking -v
```

## Performance Tips

1. **Batch similar meetings**: Embedding model stays loaded
2. **Use CPU for small meetings**: <100 utterances don't need GPU
3. **Cache embeddings**: System caches within run automatically
4. **Tune chunk size**: Balance between context and speed

## Getting Help

1. **Check logs**: `pipeline.log` contains detailed execution info
2. **Enable debug output**: Set `logging.level: DEBUG` in config
3. **Review architecture**: See `ARCHITECTURE.md` for design details
4. **Check examples**: `examples/sample_meeting.json` shows format

## What's Next?

1. ✅ Run demo
2. ✅ Process your meeting
3. ✅ Customize config
4. Read ARCHITECTURE.md for deeper understanding
5. Train GNN on your data (see training/train_gnn.py)
6. Extend with custom modules
7. Deploy as API (wrap pipeline in FastAPI/Flask)

## Key Files Reference

- `config.yaml` - All settings
- `demo.py` - Quick demo
- `src/cli.py` - Command-line interface
- `src/pipeline.py` - Main orchestrator
- `examples/sample_meeting.json` - Example input
- `README.md` - Full documentation
- `ARCHITECTURE.md` - Design details

Happy analyzing! 🎯
