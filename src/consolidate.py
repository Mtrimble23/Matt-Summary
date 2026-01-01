"""
Consolidation module for normalizing, deduplicating, and merging tasks.
"""

import re
import logging
from typing import List, Dict, Tuple
import numpy as np
from models import ActionItem, ConsolidatedTasks, ChunkSummary, PipelineConfig

logger = logging.getLogger(__name__)

# Optional sentence transformer for task embedding
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class TaskConsolidator:
    """
    Consolidates tasks across chunks: normalize, deduplicate, merge updates, resolve conflicts.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.dedupe_method = config.get('consolidation.dedupe_method', 'embedding')
        self.similarity_threshold = config.get('consolidation.similarity_threshold', 0.85)
        self.normalize_text = config.get('consolidation.normalize_text', True)
        self.merge_strategy = config.get('consolidation.merge_strategy', 'most_specific')
        
        self.embedding_model = None
        if SENTENCE_TRANSFORMERS_AVAILABLE and self.dedupe_method in ['embedding', 'both']:
            model_name = config.get('encoding.embedding_model', 'sentence-transformers/all-MiniLM-L6-v2')
            self.embedding_model = SentenceTransformer(model_name)
    
    def consolidate(self, all_tasks: List[ActionItem]) -> ConsolidatedTasks:
        """
        Consolidate all tasks.
        
        Args:
            all_tasks: List of ActionItem objects from all chunks
            
        Returns:
            ConsolidatedTasks object with deduplicated tasks
        """
        if not all_tasks:
            return ConsolidatedTasks(tasks=[])
        
        logger.info(f"Consolidating {len(all_tasks)} total tasks")
        
        # Step 1: Normalize task texts
        if self.normalize_text:
            self._normalize_tasks(all_tasks)
        
        # Step 2: Compute embeddings if needed
        if self.embedding_model:
            self._compute_task_embeddings(all_tasks)
        
        # Step 3: Find duplicates
        duplicate_groups = self._find_duplicates(all_tasks)
        logger.debug(f"Found {len(duplicate_groups)} duplicate groups")
        
        # Step 4: Merge duplicates
        merged_tasks = self._merge_duplicates(all_tasks, duplicate_groups)
        logger.debug(f"After merging: {len(merged_tasks)} tasks")
        
        # Step 5: Resolve conflicts
        conflicts = self._resolve_conflicts(merged_tasks)
        
        return ConsolidatedTasks(
            tasks=merged_tasks,
            duplicate_groups=duplicate_groups,
            conflicts=conflicts
        )
    
    def _normalize_tasks(self, tasks: List[ActionItem]):
        """Normalize task text in place"""
        for task in tasks:
            # Lowercase for comparison (keep original for display)
            normalized = task.task_text_canonical.lower()
            
            # Remove punctuation
            normalized = re.sub(r'[^\w\s]', '', normalized)
            
            # Remove extra whitespace
            normalized = re.sub(r'\s+', ' ', normalized).strip()
            
            # Store normalized version in metadata for comparison
            if not hasattr(task, '_normalized_text'):
                task._normalized_text = normalized
    
    def _compute_task_embeddings(self, tasks: List[ActionItem]):
        """Compute embeddings for tasks"""
        texts = [task.task_text_canonical for task in tasks]
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        
        for task, emb in zip(tasks, embeddings):
            task.embedding = emb
    
    def _find_duplicates(self, tasks: List[ActionItem]) -> List[List[str]]:
        """
        Find duplicate task groups.
        
        Returns:
            List of duplicate groups (each group is list of task_ids)
        """
        if self.dedupe_method == 'exact':
            return self._find_duplicates_exact(tasks)
        elif self.dedupe_method == 'embedding':
            return self._find_duplicates_embedding(tasks)
        else:  # 'both'
            # First exact, then embedding within non-exact matches
            exact_groups = self._find_duplicates_exact(tasks)
            # For simplicity, just use exact for now
            return exact_groups
    
    def _find_duplicates_exact(self, tasks: List[ActionItem]) -> List[List[str]]:
        """Find duplicates by exact normalized text match"""
        text_to_tasks = {}
        
        for task in tasks:
            normalized = getattr(task, '_normalized_text', task.task_text_canonical.lower())
            if normalized not in text_to_tasks:
                text_to_tasks[normalized] = []
            text_to_tasks[normalized].append(task.task_id)
        
        # Return groups with > 1 task
        groups = [group for group in text_to_tasks.values() if len(group) > 1]
        return groups
    
    def _find_duplicates_embedding(self, tasks: List[ActionItem]) -> List[List[str]]:
        """Find duplicates by embedding similarity"""
        if not tasks or tasks[0].embedding is None:
            logger.warning("No embeddings available for similarity-based deduplication")
            return []
        
        # Compute pairwise similarities
        embeddings = np.array([task.embedding for task in tasks])
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embs = embeddings / (norms + 1e-10)
        similarity_matrix = np.dot(normalized_embs, normalized_embs.T)
        
        # Find connected components (tasks above threshold)
        n = len(tasks)
        visited = [False] * n
        groups = []
        
        for i in range(n):
            if visited[i]:
                continue
            
            # BFS to find connected component
            group = []
            queue = [i]
            visited[i] = True
            
            while queue:
                idx = queue.pop(0)
                group.append(tasks[idx].task_id)
                
                # Find neighbors above threshold
                for j in range(n):
                    if not visited[j] and similarity_matrix[idx][j] >= self.similarity_threshold:
                        visited[j] = True
                        queue.append(j)
            
            if len(group) > 1:
                groups.append(group)
        
        return groups
    
    def _merge_duplicates(
        self,
        tasks: List[ActionItem],
        duplicate_groups: List[List[str]]
    ) -> List[ActionItem]:
        """
        Merge duplicate tasks.
        Keep one representative from each group, merge info from others.
        """
        # Build task_id to task mapping
        task_map = {task.task_id: task for task in tasks}
        
        # Track which tasks to keep
        merged_ids = set()
        merged_tasks = []
        
        for group in duplicate_groups:
            # Get tasks in group
            group_tasks = [task_map[tid] for tid in group if tid in task_map]
            
            if not group_tasks:
                continue
            
            # Select best representative based on merge strategy
            representative = self._select_representative(group_tasks)
            
            # Merge information from other tasks
            self._merge_task_info(representative, group_tasks)
            
            merged_tasks.append(representative)
            merged_ids.update(group)
        
        # Add non-duplicate tasks
        for task in tasks:
            if task.task_id not in merged_ids:
                merged_tasks.append(task)
        
        return merged_tasks
    
    def _select_representative(self, group_tasks: List[ActionItem]) -> ActionItem:
        """Select best representative from duplicate group"""
        if self.merge_strategy == 'most_specific':
            # Choose task with most info (owner + due_date + highest confidence)
            def score_task(task):
                score = task.confidence
                if task.owner:
                    score += 0.3
                if task.due_date:
                    score += 0.2
                return score
            
            return max(group_tasks, key=score_task)
        
        elif self.merge_strategy == 'latest':
            # Choose task from latest chunk (assume task_id ordering)
            return max(group_tasks, key=lambda t: t.task_id)
        
        else:  # 'highest_confidence'
            return max(group_tasks, key=lambda t: t.confidence)
    
    def _merge_task_info(self, representative: ActionItem, group_tasks: List[ActionItem]):
        """Merge information from group tasks into representative"""
        # Use most specific owner
        if not representative.owner:
            for task in group_tasks:
                if task.owner:
                    representative.owner = task.owner
                    break
        
        # Use most specific due date
        if not representative.due_date:
            for task in group_tasks:
                if task.due_date:
                    representative.due_date = task.due_date
                    break
        
        # Take max confidence
        representative.confidence = max(task.confidence for task in group_tasks)
        
        # Merge dependencies
        all_deps = set(representative.dependencies)
        for task in group_tasks:
            all_deps.update(task.dependencies)
        representative.dependencies = list(all_deps)
    
    def _resolve_conflicts(self, tasks: List[ActionItem]) -> List[Dict]:
        """
        Identify and resolve conflicts (e.g., different owners for same task).
        """
        conflicts = []
        
        # For now, just log potential conflicts
        # More sophisticated conflict resolution can be added
        
        return conflicts


class SummaryConsolidator:
    """Consolidates chunk summaries into combined text"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
    
    def consolidate(self, chunk_summaries: List[ChunkSummary]) -> str:
        """
        Combine chunk summaries in order.
        
        Args:
            chunk_summaries: List of ChunkSummary objects in chunk order
            
        Returns:
            Combined summary text
        """
        sections = []
        
        for i, summary in enumerate(chunk_summaries):
            section = f"Section {i+1}:\n{summary.summary_text}"
            sections.append(section)
        
        combined = "\n\n".join(sections)
        logger.debug(f"Consolidated {len(chunk_summaries)} chunk summaries into combined text ({len(combined)} chars)")
        
        return combined
