"""
Pipeline orchestrator - coordinates all modules to process meeting transcripts.
"""

import logging
import yaml
from typing import Dict, List
from pathlib import Path

from .data_model import MeetingTranscript
from .preprocessing import MeetingPreprocessor
from .chunking import MeetingChunker
from .encoding import NodeEncoder
from .coref_resolution import CoreferenceResolver
from .graph_build import GraphBuilder
from .gnn_model import GNNNodeClassifier
from .summarization import ChunkSummarizer
from .action_extract import ActionExtractor
from action_extract import extract_all_actions
from consolidate import TaskConsolidator, SummaryConsolidator
from budget import BudgetGate, HierarchicalReducer

logger = logging.getLogger(__name__)


class MeetingPipeline:
    """
    End-to-end pipeline for meeting summarization and task extraction.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize pipeline with configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        self.config = PipelineConfig(config_dict=config_dict)
        
        # Setup logging
        self._setup_logging()
        
        logger.info("Meeting Pipeline initialized")
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_level = self.config.get('logging.level', 'INFO')
        log_file = self.config.get('logging.log_file', 'pipeline.log')
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    
    def process(self, transcript: MeetingTranscript) -> FinalOutput:
        """
        Process a meeting transcript through the full pipeline.
        
        Args:
            transcript: MeetingTranscript object
            
        Returns:
            FinalOutput with summary and structured tasks
        """
        logger.info(f"=" * 80)
        logger.info(f"Processing meeting: {transcript.meeting_id}")
        logger.info(f"=" * 80)
        
        debug_artifacts = {}
        
        # ========== 1. PREPROCESSING ==========
        logger.info("Step 1: Preprocessing")
        preprocessor = Preprocessor(self.config)
        cleaned_transcript = preprocessor.preprocess(transcript)
        debug_artifacts['preprocessed_utterances'] = len(cleaned_transcript.utterances)
        
        # ========== 2. CHUNKING ==========
        logger.info("Step 2: Chunking (Concept Segmentation)")
        chunker = ConceptChunker(self.config)
        chunks = chunker.chunk(cleaned_transcript)
        debug_artifacts['num_chunks'] = len(chunks)
        debug_artifacts['chunks'] = [
            {
                'chunk_id': c.chunk_id,
                'num_utterances': c.num_utterances(),
                'start_time': c.start_time,
                'end_time': c.end_time
            }
            for c in chunks
        ]
        
        # ========== 3. EDU SEGMENTATION ==========
        logger.info("Step 3: EDU Segmentation")
        chunk_edus = segment_all_chunks(chunks, self.config)
        total_edus = sum(len(edus) for edus in chunk_edus.values())
        debug_artifacts['num_edus'] = total_edus
        
        # ========== 4. ENCODING ==========
        logger.info("Step 4: Node Encoding")
        chunk_nodes = encode_all_chunks(chunks, chunk_edus, self.config)
        total_nodes = sum(len(nodes) for nodes in chunk_nodes.values())
        debug_artifacts['num_nodes'] = total_nodes
        
        # ========== 5. COREFERENCE RESOLUTION ==========
        logger.info("Step 5: Coreference Resolution")
        chunk_coref = resolve_all_chunks(chunks, chunk_nodes, self.config)
        total_clusters = sum(len(clusters) for clusters in chunk_coref.values())
        debug_artifacts['num_coref_clusters'] = total_clusters
        
        # ========== 6. GRAPH CONSTRUCTION ==========
        logger.info("Step 6: Graph Construction")
        chunk_graphs = build_all_graphs(chunks, chunk_nodes, chunk_coref, self.config)
        debug_artifacts['graphs'] = [
            {
                'chunk_id': g.chunk_id,
                'num_nodes': len(g.nodes),
                'num_edges': len(g.edges),
                'edge_types': g.metadata.get('edge_types', {})
            }
            for g in chunk_graphs.values()
        ]
        
        # ========== 7. GNN NODE CLASSIFICATION ==========
        logger.info("Step 7: GNN Node Classification")
        chunk_graphs = predict_all_graphs(chunk_graphs, self.config)
        
        # Collect node scores for debugging
        all_salience_scores = []
        all_action_scores = []
        for graph in chunk_graphs.values():
            all_salience_scores.extend([n.salience_score or 0.0 for n in graph.nodes])
            all_action_scores.extend([n.action_score or 0.0 for n in graph.nodes])
        
        if all_salience_scores:
            import numpy as np
            debug_artifacts['salience_stats'] = {
                'mean': float(np.mean(all_salience_scores)),
                'std': float(np.std(all_salience_scores)),
                'max': float(np.max(all_salience_scores))
            }
            debug_artifacts['action_stats'] = {
                'mean': float(np.mean(all_action_scores)),
                'std': float(np.std(all_action_scores)),
                'max': float(np.max(all_action_scores))
            }
        
        # ========== 8. CHUNK SUMMARIZATION ==========
        logger.info("Step 8: Chunk Summarization")
        chunk_summaries = summarize_all_chunks(chunk_graphs, self.config)
        debug_artifacts['chunk_summaries'] = [
            {
                'chunk_id': s.chunk_id,
                'summary_length': len(s.summary_text),
                'num_key_points': len(s.key_points),
                'num_decisions': len(s.decisions)
            }
            for s in chunk_summaries.values()
        ]
        
        # ========== 9. ACTION EXTRACTION ==========
        logger.info("Step 9: Action Extraction")
        chunk_actions = extract_all_actions(chunk_graphs, self.config)
        all_tasks = [task for tasks in chunk_actions.values() for task in tasks]
        debug_artifacts['num_raw_tasks'] = len(all_tasks)
        
        # ========== 10. CONSOLIDATION ==========
        logger.info("Step 10: Task Consolidation & Deduplication")
        task_consolidator = TaskConsolidator(self.config)
        consolidated_tasks = task_consolidator.consolidate(all_tasks)
        debug_artifacts['num_consolidated_tasks'] = len(consolidated_tasks.tasks)
        debug_artifacts['num_duplicate_groups'] = len(consolidated_tasks.duplicate_groups)
        
        logger.info("Step 10b: Summary Consolidation")
        summary_consolidator = SummaryConsolidator(self.config)
        chunk_summary_list = [chunk_summaries[c.chunk_id] for c in chunks if c.chunk_id in chunk_summaries]
        combined_summary = summary_consolidator.consolidate(chunk_summary_list)
        
        # ========== 11. BUDGET GATES ==========
        logger.info("Step 11: Applying Budget Gates")
        budget_gate = BudgetGate(self.config)
        
        # Apply task budget
        filtered_tasks = budget_gate.apply_task_budget(consolidated_tasks.tasks)
        debug_artifacts['num_final_tasks'] = len(filtered_tasks)
        
        # Apply summary budget (simple check)
        budget_gate.apply_summary_budget(combined_summary)  # Just logs
        
        # ========== 12. HIERARCHICAL SUMMARIZATION ==========
        logger.info("Step 12: Hierarchical Summary Reduction")
        hierarchical_reducer = HierarchicalReducer(self.config)
        final_summary = hierarchical_reducer.reduce(combined_summary)
        debug_artifacts['final_summary_length'] = len(final_summary.split())
        
        # ========== 13. FINAL OUTPUT ==========
        logger.info("Step 13: Building Final Output")
        
        # Extract decisions and open questions
        all_decisions = []
        for summary in chunk_summary_list:
            all_decisions.extend(summary.decisions)
        
        all_issues = []
        for summary in chunk_summary_list:
            all_issues.extend(summary.issues)
        
        output = FinalOutput(
            meeting_id=transcript.meeting_id,
            final_summary=final_summary,
            structured_tasks=filtered_tasks,
            decisions=all_decisions[:10] if all_decisions else None,  # Top 10
            open_questions=all_issues[:5] if all_issues else None,  # Top 5
            debug=debug_artifacts if self.config.get('output.include_debug', True) else None
        )
        
        logger.info(f"Pipeline complete: {len(output.structured_tasks)} tasks, summary length: {len(output.final_summary.split())} words")
        logger.info(f"=" * 80)
        
        return output
    
    def process_from_file(self, input_path: str) -> FinalOutput:
        """
        Process a meeting transcript from JSON file.
        
        Args:
            input_path: Path to JSON file
            
        Returns:
            FinalOutput object
        """
        import json
        
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        transcript = load_transcript_from_json(data)
        return self.process(transcript)
    
    def save_output(self, output: FinalOutput, output_dir: str):
        """
        Save output to files (JSON + Markdown).
        
        Args:
            output: FinalOutput object
            output_dir: Directory to save outputs
        """
        import json
        from pathlib import Path
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save JSON
        json_path = output_path / f"{output.meeting_id}_output.json"
        with open(json_path, 'w') as f:
            # Convert to dict
            output_dict = {
                'meeting_id': output.meeting_id,
                'final_summary': output.final_summary,
                'structured_tasks': [
                    {
                        'task_id': t.task_id,
                        'task_text': t.task_text_canonical,
                        'owner': t.owner,
                        'due_date': t.due_date,
                        'status': t.status.value,
                        'confidence': t.confidence,
                        'source': t.source
                    }
                    for t in output.structured_tasks
                ],
                'decisions': output.decisions,
                'open_questions': output.open_questions,
                'debug': output.debug
            }
            json.dump(output_dict, f, indent=2)
        
        logger.info(f"Saved JSON output to {json_path}")
        
        # Save Markdown
        if self.config.get('output.markdown_output', True):
            md_path = output_path / f"{output.meeting_id}_output.md"
            md_content = self._format_markdown(output)
            with open(md_path, 'w') as f:
                f.write(md_content)
            logger.info(f"Saved Markdown output to {md_path}")
    
    def _format_markdown(self, output: FinalOutput) -> str:
        """Format output as Markdown"""
        lines = []
        
        lines.append(f"# Meeting Summary: {output.meeting_id}")
        lines.append("")
        lines.append("## Summary")
        lines.append("")
        lines.append(output.final_summary)
        lines.append("")
        
        if output.decisions:
            lines.append("## Decisions")
            lines.append("")
            for decision in output.decisions:
                lines.append(f"- {decision}")
            lines.append("")
        
        lines.append("## Action Items")
        lines.append("")
        for i, task in enumerate(output.structured_tasks, 1):
            lines.append(f"### {i}. {task.task_text_canonical}")
            if task.owner:
                lines.append(f"**Owner:** {task.owner}")
            if task.due_date:
                lines.append(f"**Due Date:** {task.due_date}")
            lines.append(f"**Status:** {task.status.value}")
            lines.append(f"**Confidence:** {task.confidence:.2f}")
            lines.append("")
        
        if output.open_questions:
            lines.append("## Open Questions / Issues")
            lines.append("")
            for issue in output.open_questions:
                lines.append(f"- {issue}")
            lines.append("")
        
        return "\n".join(lines)
