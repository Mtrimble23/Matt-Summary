# Meeting Summary + Tasks System

An end-to-end ML/NLP pipeline for extracting structured summaries and action items from meeting transcripts.

## Architecture

The system follows this pipeline:

```
Input Transcript → Preprocessing → Chunking (Topical Drift) →
EDU Segmentation → EDU Encoding (Embeddings + Metadata) →
Graph & Coreference → GNN Node Classification (Salience + Action) →
Chunk Summary + Extract Action Items →
Consolidation (Dedupe + Conflict Resolution) →
Budget Gates → Hierarchical Summarizer →
Output (Final Summary + Structured Tasks)
```

## Features

- **Unsupervised Chunking**: Linear concept segmentation using topical drift detection, pause analysis, and boundary cues
- **EDU Segmentation**: Clause-level discourse unit extraction for fine-grained analysis
- **Graph Neural Network**: Dual-head GNN for salience and action-likelihood prediction
- **Multi-Edge Graph**: Adjacency, speaker, semantic similarity, and coreference edges
- **Action Extraction**: Structured task extraction with owner, due date, and confidence scores
- **Deduplication**: Smart task consolidation with conflict resolution
- **Budget Control**: Enforces token/count limits on summaries and tasks
- **Hierarchical Summarization**: Iterative reduction for long meetings

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Install spaCy model (optional, for better text processing)
python -m spacy download en_core_web_sm
```

## Quick Start

### Process a Single Meeting

```bash
python src/cli.py process examples/sample_meeting.json --config config.yaml --output-dir output
```

### Batch Processing

```bash
python src/cli.py batch path/to/meetings/ --config config.yaml --output-dir output_batch
```

### Python API

```python
from pipeline import MeetingPipeline
from preprocess import load_transcript_from_json

# Initialize pipeline
pipeline = MeetingPipeline(config_path='config.yaml')

# Load transcript
with open('examples/sample_meeting.json') as f:
    import json
    data = json.load(f)
    transcript = load_transcript_from_json(data)

# Process
output = pipeline.process(transcript)

# Access results
print(f"Summary: {output.final_summary}")
print(f"Tasks: {len(output.structured_tasks)}")

for task in output.structured_tasks:
    print(f"- {task.task_text_canonical} (Owner: {task.owner}, Due: {task.due_date})")
```

## Input Format

Meetings should be in JSON format:

```json
{
  "meeting_id": "meeting_001",
  "utterances": [
    {
      "utt_id": "u1",
      "speaker": "Alice",
      "text": "Let's discuss the project timeline.",
      "start_time": 0.0,
      "end_time": 3.5
    },
    ...
  ]
}
```

Timestamps are optional but improve chunking quality.

## Configuration

Edit `config.yaml` to customize:

- Chunking parameters (drift threshold, max tokens, boundary cues)
- EDU segmentation method (heuristic or model-based)
- GNN architecture (GAT, GCN) and hyperparameters
- Summarization model (BART, T5, or extractive fallback)
- Budget targets (summary tokens, top-K tasks)
- Feature extraction patterns (commitment, request, deadline keywords)

## Training

### GNN Training

Train the GNN on labeled meeting data:

```bash
python training/train_gnn.py config.yaml
```

**Data sources** (see paper references):
- AMI Meeting Corpus
- ICSI Meeting Corpus
- STAC Corpus (for discourse)
- QMSum (optional)

**Label generation**:
- Salience: Align utterances to reference summaries using ROUGE/BERTScore
- Action: Weak supervision from commitment patterns + optional manual annotations

### Checkpoints

Trained models are saved to `checkpoints/`. Update `config.yaml`:

```yaml
gnn:
  enabled: true
  model_path: "checkpoints/best_model.pt"
```

## Output

The system generates:

1. **JSON output** (`{meeting_id}_output.json`):
   - Final summary
   - Structured tasks with metadata
   - Decisions and open questions
   - Debug artifacts (chunks, graphs, scores)

2. **Markdown report** (`{meeting_id}_output.md`):
   - Human-readable summary
   - Action items table
   - Decisions and issues

## Testing

Run unit tests:

```bash
pytest tests/ -v
```

Tests cover:
- Preprocessing (speaker standardization, whitespace)
- Chunking (boundary detection, token limits)
- EDU segmentation
- Action extraction (commitment/request detection)
- Task consolidation (deduplication, merging)
- Budget enforcement

## Architecture Details

### Node Types

Choose between utterance-level or EDU-level graph nodes:

```yaml
chunking:
  node_type: "utterance"  # or "edu"
```

**Utterance nodes** (default): Simpler, faster, suitable for most meetings.
**EDU nodes**: Fine-grained discourse analysis, better for complex discussions.

### Edge Types

Graphs include multiple edge types for rich relational structure:

- **Adjacency**: Sequential flow
- **Speaker**: Same-speaker connections
- **Semantic**: Cosine similarity (KNN)
- **Coreference**: Entity co-reference links

### GNN Architecture

Dual-head classification:
- **Salience head**: Predicts summary-worthiness (sigmoid output)
- **Action head**: Predicts action-likelihood (sigmoid output)

Supports GAT (Graph Attention Networks) and GCN (Graph Convolutional Networks).

### Heuristic Fallback

When GNN model is unavailable, the system uses heuristic scoring:
- Salience: Questions, decisions, speaker diversity, position
- Action: Commitments, requests, deadlines, modal verbs

## Performance Tips

1. **GPU Acceleration**: Install PyTorch with CUDA for faster GNN inference
2. **Batch Processing**: Use `cli.py batch` for multiple meetings
3. **Model Selection**: BART-large-cnn provides best summaries but is slower; use extractive fallback for speed
4. **Chunk Size**: Tune `chunk_max_tokens` based on your GPU memory
5. **Embedding Cache**: The system caches embeddings per session

## Known Limitations

- **ASR Artifacts**: The system expects reasonably clean text; heavy ASR errors may degrade performance
- **Very Long Meetings**: Meetings >2 hours may require multiple hierarchical reduction iterations
- **Cross-Chunk References**: Coreference is chunk-scoped; cross-chunk entity tracking is limited
- **Language**: Currently English-only (models are English-specific)

## Extending the System

### Add a Custom Summarizer

```python
from summarization import ChunkSummarizer

class MySummarizer(ChunkSummarizer):
    def _generate_abstractive(self, text: str) -> str:
        # Your summarization logic
        return summary
```

### Add Custom Action Patterns

Edit `config.yaml`:

```yaml
encoding:
  commitment_patterns:
    - "I will"
    - "I'll take care of"
    - "I'm planning to"
```

### Replace GNN with Custom Model

Implement the `predict_graph` interface:

```python
def predict_graph(self, graph: MeetingGraph) -> MeetingGraph:
    for node in graph.nodes:
        node.salience_score = my_model(node)
        node.action_score = my_action_model(node)
    return graph
```

## References

- **Meeting Summarization**: AMI/ICSI corpus papers
- **Discourse Segmentation**: STAC corpus
- **GNNs for NLP**: Graph attention networks (Veličković et al., 2018)
- **Action Item Detection**: Commitment detection in dialogue

## Training Your Own Models

See **[data/README.md](data/README.md)** for comprehensive training documentation:

### Quick Training Guide

1. **Download datasets** (AMI recommended):
```bash
./scripts/get_ami.sh
./scripts/get_qmsum.sh  # Optional
```

2. **Process datasets** (converts to unified format + adds labels):
```bash
python -m src.data.prepare --dataset ami
python -m src.data.prepare --dataset qmsum  # Optional
```

3. **Train GNN model**:
```bash
# Train on AMI only
python train_gnn.py --dataset ami --epochs 50

# Train on multiple datasets
python train_gnn.py --dataset all --epochs 50
```

4. **Run smoke test** (validates everything):
```bash
python smoke_test.py
```

### Available Datasets

- **AMI Meeting Corpus**: Primary training dataset (100+ hours, summaries)
- **ICSI Meeting Corpus**: Additional meeting data (⚠️ requires LDC access)
- **QMSum**: Query-based summaries (1.8K query-summary pairs)
- **STAC**: Discourse structure (optional, for EDU segmentation)

See [data/README.md](data/README.md) for:
- Dataset sources and download instructions
- Unified JSONL format specification
- Label derivation (salience via alignment, actions via weak supervision)
- Training/dev/test splits
- Citation requirements

## License

MIT License

## Citation

If you use this system in your research, please cite:

```bibtex
@software{meeting_summary_tasks,
  title={Meeting Summary + Tasks: End-to-End Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/meeting-summary-tasks}
}
```

And please cite the datasets you use (see [data/README.md](data/README.md)).

## Support

For issues, questions, or contributions, please open an issue on GitHub.

---

Built with PyTorch, Transformers, PyTorch Geometric, and Sentence-Transformers.
