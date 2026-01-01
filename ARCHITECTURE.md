# Architecture and Design Documentation

## System Overview

The Meeting Summary + Tasks system is a sophisticated ML/NLP pipeline that processes meeting transcripts through multiple stages to produce concise summaries and structured action items. The system is designed with modularity, extensibility, and production-readiness in mind.

## Core Design Principles

1. **Modularity**: Each stage is a self-contained module with clear interfaces
2. **Configurability**: All parameters externalized in YAML config
3. **Provenance**: Every output traces back to source utterances
4. **Graceful Degradation**: Heuristic fallbacks when ML models unavailable
5. **Debuggability**: Comprehensive logging and intermediate artifact preservation

## Pipeline Stages

### 1. Input Processing (preprocess.py)

**Purpose**: Clean and normalize raw transcripts

**Key Operations**:
- Whitespace normalization
- Speaker name standardization
- Optional ASR artifact removal
- Optional punctuation restoration

**Output**: Cleaned utterances with preserved IDs and timestamps

**Design Notes**:
- Preserves original utterance IDs for provenance
- Timestamps critical for pause-based chunking
- Extensible via plugin architecture for custom cleaning

### 2. Chunking (chunking.py)

**Purpose**: Segment transcript into coherent topical chunks

**Algorithm**: Unsupervised linear segmentation using:
1. Running centroid tracking
2. Cosine similarity to centroid
3. Smoothing window (N consecutive low similarities)
4. Pause detection (if timestamps available)
5. Boundary cue detection (lexical markers)
6. Token limit enforcement with intelligent splitting

**Key Parameters**:
- `chunk_max_tokens`: Hard limit on chunk size
- `chunk_min_utterances`: Minimum utterances per chunk
- `drift_similarity_threshold`: Similarity below which topic shift detected
- `smoothing_n`: Consecutive utterances needed to confirm shift
- `pause_threshold_seconds`: Silence duration that triggers chunk boundary

**Output**: List of Chunk objects, each containing ordered utterances

**Design Notes**:
- No training required (unsupervised)
- Can be replaced with supervised boundary classifier
- Preserves temporal ordering (no reordering)

### 3. EDU Segmentation (edu.py)

**Purpose**: Break utterances into Elementary Discourse Units (clauses)

**Algorithm**: Heuristic clause splitting via:
1. Sentence boundary detection
2. Coordinating conjunction splits (with commas)
3. Subordinating conjunction splits
4. Semicolon/colon boundaries

**Output**: List of EDU objects with character offsets

**Design Notes**:
- EDUs are NOT embeddings - they're text spans
- Used to create richer node representations when node_type='edu'
- Can be replaced with trained discourse segmenter (e.g., on STAC corpus)
- Minimum EDU length enforced to avoid over-segmentation

### 4. Encoding (encoding.py)

**Purpose**: Convert nodes (utterances or EDUs) to vector representations

**Components**:
- **Text embeddings**: Sentence-BERT or similar (384-768 dim)
- **Metadata features**: 
  - Position in chunk (normalized 0-1)
  - Length (normalized)
  - Has modal verbs (boolean)
  - Has commitment patterns (boolean)
  - Has request patterns (boolean)
  - Has deadline mentions (boolean)
  - Is question (boolean)

**Node Types**:
- **Utterance nodes** (default): One node per utterance, optionally enriched with aggregated EDU embeddings
- **EDU nodes**: One node per EDU for fine-grained analysis

**Output**: EncodedNode objects with embeddings + metadata

**Design Notes**:
- Embeddings cached within pipeline run
- Metadata features hand-crafted (could be learned)
- Node granularity configurable via `chunking.node_type`

### 5. Coreference Resolution (coref.py)

**Purpose**: Identify entity mentions and cluster them

**Algorithm**: Heuristic approach:
1. Extract named entities (capitalized sequences)
2. Extract pronouns
3. Cluster entities by exact string match
4. Resolve pronouns to nearest preceding entity by same speaker

**Output**: List of coreference clusters (lists of node_ids)

**Design Notes**:
- Chunk-scoped (not document-wide) for efficiency
- Used for two purposes:
  - Creating coref edges in graph
  - Resolving pronouns in action items ("it" → "the report")
- Can be replaced with neural coref (fastcoref, spacy experimental)

### 6. Graph Construction (graph_build.py)

**Purpose**: Build heterogeneous graph with multiple edge types

**Edge Types**:
1. **Adjacency**: Sequential flow (i → i+1)
2. **Speaker**: Same speaker within chunk
3. **Semantic**: KNN based on embedding cosine similarity
4. **Coreference**: Nodes mentioning same entity

**Parameters**:
- `semantic_top_k`: How many similar nodes to connect
- `semantic_threshold`: Minimum similarity for edge
- Edge weights from similarity scores

**Output**: MeetingGraph with nodes + edges

**Design Notes**:
- Undirected graph (edges added bidirectionally)
- PyTorch Geometric compatible format
- Supports heterogeneous GNNs (edge type embeddings)
- Avoids over-connectivity (KNN constraint)

### 7. GNN Node Classification (gnn_model.py)

**Purpose**: Predict salience and action scores for each node

**Architecture**:
- Graph Attention Networks (GAT) or Graph Convolutional Networks (GCN)
- 2-3 layers
- Dual output heads:
  - Salience head: MLP → sigmoid
  - Action head: MLP → sigmoid

**Training**:
- **Salience labels**: Weak supervision via ROUGE alignment to reference summaries
- **Action labels**: Pattern-based weak supervision + optional manual labels
- **Loss**: Binary cross-entropy on both heads (weighted sum)
- **Datasets**: AMI, ICSI, QMSum

**Fallback**: Heuristic scoring when model unavailable
- Salience: Questions, decisions, speaker diversity, middle position
- Action: Commitments, requests, deadlines

**Output**: Updated graph with node scores

**Design Notes**:
- Single model for both tasks (shared representations)
- Graceful degradation to heuristics
- Model checkpoint includes input_dim for compatibility

### 8. Chunk Summarization (summarization.py)

**Purpose**: Generate abstractive summary for each chunk

**Algorithm**:
1. Select top-p salient nodes (by salience_score)
2. Extract text in original order
3. Truncate to max_extract_tokens
4. Feed to abstractive summarizer (BART/T5)
5. Extract decisions, issues, key points

**Models**:
- BART-large-cnn (default)
- T5-base
- Extractive fallback (bullet points)

**Output**: ChunkSummary with text + structured fields

**Design Notes**:
- Two-stage: extractive selection → abstractive generation
- Preserves temporal ordering
- Separate structured extraction (decisions, issues)

### 9. Action Extraction (action_extract.py)

**Purpose**: Extract structured tasks from high-action nodes

**Algorithm**:
1. Select nodes with action_score ≥ threshold
2. Get context window (adjacent nodes)
3. Detect commitment vs request patterns
4. Extract task text (normalize, remove fillers)
5. Extract owner:
   - Commitment: speaker is owner
   - Request: look for target in text/context
6. Extract due date: regex + dateparser
7. Determine status (proposed/assigned/confirmed)
8. Compute confidence

**Patterns**:
- Commitments: "I will", "I'll", "we will", "let me"
- Requests: "can you", "could you", "would you"
- Deadlines: "by Friday", "before EOD", "deadline is"

**Output**: List of ActionItem objects

**Design Notes**:
- Hybrid approach (rules + optionally LLM)
- Uses coref for pronoun resolution
- Source provenance preserved

### 10. Consolidation (consolidate.py)

**Purpose**: Deduplicate and merge tasks across chunks

**Algorithm**:
1. Normalize task texts (lowercase, remove punctuation)
2. Find duplicates:
   - Exact match on normalized text
   - OR embedding similarity > threshold
3. Group duplicates
4. Select representative (most specific: has owner + due date)
5. Merge information from duplicates
6. Resolve conflicts (prefer explicit assignments)

**Merge Strategy**:
- `most_specific`: Keep task with most metadata
- `latest`: Keep most recent mention
- `highest_confidence`: Keep highest confidence

**Output**: ConsolidatedTasks with merged list

**Design Notes**:
- Handles updates ("I'll do X" → "I'll do X by Friday")
- Prevents duplicate tasks in final output
- Preserves alternative assignments in metadata

### 11. Budget Gates (budget.py)

**Purpose**: Enforce size constraints on outputs

**Summary Budget**:
- Target: N tokens (configurable)
- Method: Truncation (simple) or hierarchical reduction (advanced)

**Task Budget**:
- Target: Top-K tasks or M tokens
- Method: Rank by composite score:
  - Confidence (25%)
  - Action score (20%)
  - Has owner (20%)
  - Has deadline (20%)
  - Repetition count (15%)

**Output**: Filtered summary + filtered tasks

**Design Notes**:
- Hard constraints for predictable output size
- Ranking ensures most important tasks retained
- Configurable weights for domain adaptation

### 12. Hierarchical Summarization (budget.py)

**Purpose**: Iteratively reduce long summaries to target size

**Algorithm**:
1. Split combined summary into sections (by chunk)
2. While over budget and iterations < max:
   - Group sections into batches
   - Summarize each batch
   - Replace batch with summary
3. Final truncation if still over

**Parameters**:
- `summary_target_tokens`: Final target
- `summary_batch_limit_tokens`: Max per batch
- `batch_size`: Sections per batch
- `max_iterations`: Prevent infinite loops

**Output**: Final summary within budget

**Design Notes**:
- Lossless until budget constraint
- Preserves high-level structure
- Falls back to truncation if no summarizer

### 13. Final Output (pipeline.py)

**Purpose**: Package results and save

**Formats**:
- JSON: Machine-readable with full metadata
- Markdown: Human-readable report

**Contents**:
- Final summary (within budget)
- Structured tasks (within budget)
- Decisions (optional)
- Open questions (optional)
- Debug artifacts (optional)

## Data Structures

All intermediate artifacts use dataclasses (see models.py):
- Type-safe
- JSON-serializable
- Clear interfaces
- Extensible via inheritance

## Configuration Management

YAML-based configuration with dot-notation access:
```python
config.get('chunking.chunk_max_tokens', default=2000)
```

All hyperparameters externalized:
- No hardcoded magic numbers
- Easy experimentation
- Environment-specific overrides

## Testing Strategy

Unit tests for each module:
- Preprocessing: speaker mapping, whitespace
- Chunking: boundary detection, token limits
- EDU: clause splitting
- Action extraction: pattern detection
- Consolidation: deduplication, merging
- Budget: ranking, truncation

Integration test: Full pipeline on sample meeting

## Performance Considerations

**Bottlenecks**:
1. Embedding computation (batched)
2. GNN forward pass (GPU-accelerated)
3. Abstractive summarization (GPU-accelerated)

**Optimizations**:
- Embedding caching
- Batch processing in GNN
- Chunk-scoped coref (not document-wide)
- Early stopping in hierarchical reduction

**Scalability**:
- Linear in transcript length (chunking)
- Linear in chunk size (graph construction)
- Parallel processing of chunks (possible future optimization)

## Extensibility Points

1. **Custom chunker**: Replace ConceptChunker
2. **Custom EDU segmenter**: Train on discourse corpus
3. **Custom GNN**: Different architecture or loss
4. **Custom summarizer**: LLM-based, domain-specific
5. **Custom action extractor**: LLM structured output
6. **Custom consolidator**: ML-based deduplication

## Training Data Pipeline

See training/train_gnn.py for GNN training

**Label Generation**:
1. Salience: ROUGE-L/BERTScore alignment of utterances to reference summaries
2. Action: Weak supervision via commitment patterns

**Datasets**:
- AMI Meeting Corpus (100+ meetings)
- ICSI Meeting Corpus (75+ meetings)
- STAC Corpus (discourse)
- QMSum (optional, query-based)

**Splits**: By meeting_id to prevent leakage

## Production Deployment

**Requirements**:
- Python 3.8+
- 8GB RAM minimum (16GB recommended)
- GPU optional (10x speedup for GNN + summarization)

**Serving Options**:
1. Batch CLI: Process files in directory
2. REST API: Wrap pipeline in FastAPI/Flask
3. Streaming: Process utterances in real-time

**Monitoring**:
- Log all boundary decisions
- Track node score distributions
- Alert on unusual outputs (no tasks, very short summary)

## Future Enhancements

1. **Cross-chunk coreference**: Document-level entity tracking
2. **Speaker diarization integration**: Process raw audio
3. **Multi-modal**: Incorporate slides, screen shares
4. **Multilingual**: Extend to non-English
5. **Active learning**: User feedback to improve GNN
6. **Task dependencies**: Automatically infer task ordering
7. **Sentiment analysis**: Track meeting tone, conflicts
8. **Real-time processing**: Incremental updates during meeting

---

This architecture balances research-grade sophistication with production practicality. Each module can be independently improved while maintaining system stability.
