"""
Budget gates module for enforcing size limits on summaries and tasks.
"""

import logging
from typing import List
from models import ActionItem, PipelineConfig

logger = logging.getLogger(__name__)

# Optional transformers for summarization
try:
    from transformers import pipeline, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class BudgetGate:
    """
    Enforces token/count budgets on summaries and tasks.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.summary_target_tokens = config.get('budget.summary_target_tokens', 500)
        self.task_target_k = config.get('budget.task_target_k', 10)
        self.task_target_tokens = config.get('budget.task_target_tokens', 300)
        
        # Task ranking weights
        self.ranking_weights = config.get('budget.task_ranking_weights', {
            'confidence': 0.25,
            'action_score': 0.20,
            'has_owner': 0.20,
            'has_deadline': 0.20,
            'repetition_count': 0.15
        })
    
    def apply_summary_budget(self, combined_summary: str) -> str:
        """
        Apply budget to summary text.
        If over budget, truncate intelligently.
        
        Args:
            combined_summary: Combined summary text
            
        Returns:
            Summary within budget
        """
        tokens = self._count_tokens(combined_summary)
        
        if tokens <= self.summary_target_tokens:
            logger.debug(f"Summary within budget: {tokens} / {self.summary_target_tokens} tokens")
            return combined_summary
        
        logger.info(f"Summary over budget ({tokens} tokens), applying reduction to {self.summary_target_tokens} tokens")
        
        # Simple truncation (hierarchical summarizer will do better reduction)
        words = combined_summary.split()
        target_words = int(self.summary_target_tokens * 0.75)  # Rough estimate
        
        if len(words) > target_words:
            truncated = " ".join(words[:target_words]) + "..."
            return truncated
        
        return combined_summary
    
    def apply_task_budget(self, tasks: List[ActionItem]) -> List[ActionItem]:
        """
        Apply budget to task list.
        Rank tasks and keep top-K or within token budget.
        
        Args:
            tasks: List of ActionItem objects
            
        Returns:
            Filtered list within budget
        """
        if not tasks:
            return tasks
        
        # Check if already within budget
        if len(tasks) <= self.task_target_k:
            total_tokens = sum(self._count_tokens(t.task_text_canonical) for t in tasks)
            if total_tokens <= self.task_target_tokens:
                logger.debug(f"Tasks within budget: {len(tasks)} tasks, {total_tokens} tokens")
                return tasks
        
        logger.info(f"Tasks over budget ({len(tasks)} tasks), applying reduction to {self.task_target_k} tasks")
        
        # Rank tasks
        ranked_tasks = self._rank_tasks(tasks)
        
        # Keep top-K
        filtered = ranked_tasks[:self.task_target_k]
        
        # Also check token budget
        result = []
        token_count = 0
        for task in filtered:
            task_tokens = self._count_tokens(task.task_text_canonical)
            if token_count + task_tokens > self.task_target_tokens:
                break
            result.append(task)
            token_count += task_tokens
        
        logger.debug(f"Task budget applied: {len(result)} / {len(tasks)} tasks kept ({token_count} tokens)")
        
        return result
    
    def _rank_tasks(self, tasks: List[ActionItem]) -> List[ActionItem]:
        """
        Rank tasks by importance score.
        
        Score combines:
        - confidence
        - action_score (from source)
        - has_owner
        - has_deadline
        - repetition_count (how many times mentioned across chunks)
        """
        scored_tasks = []
        
        for task in tasks:
            score = 0.0
            
            # Confidence
            score += task.confidence * self.ranking_weights.get('confidence', 0.25)
            
            # Action score (try to get from source metadata)
            action_score = task.source.get('action_score', 0.5) if task.source else 0.5
            score += action_score * self.ranking_weights.get('action_score', 0.20)
            
            # Has owner
            if task.owner:
                score += self.ranking_weights.get('has_owner', 0.20)
            
            # Has deadline
            if task.due_date:
                score += self.ranking_weights.get('has_deadline', 0.20)
            
            # Repetition count (stored in source metadata if available)
            repetition = task.source.get('repetition_count', 1) if task.source else 1
            score += (repetition / 5.0) * self.ranking_weights.get('repetition_count', 0.15)  # Normalize
            
            scored_tasks.append((score, task))
        
        # Sort by score descending
        scored_tasks.sort(key=lambda x: x[0], reverse=True)
        
        return [task for score, task in scored_tasks]
    
    def _count_tokens(self, text: str) -> int:
        """Rough token count (whitespace split)"""
        return len(text.split())


class HierarchicalReducer:
    """
    Hierarchically reduces summary text by batching and re-summarizing.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.target_tokens = config.get('budget.summary_target_tokens', 500)
        self.batch_limit_tokens = config.get('budget.summary_batch_limit_tokens', 1500)
        self.batch_size = config.get('hierarchical.batch_size', 3)
        self.max_iterations = config.get('hierarchical.max_iterations', 5)
        
        self.summarizer = None
        if TRANSFORMERS_AVAILABLE:
            try:
                model_name = config.get('summarization.model_name', 'facebook/bart-large-cnn')
                self.summarizer = pipeline('summarization', model=model_name)
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            except:
                pass
    
    def reduce(self, combined_summary: str) -> str:
        """
        Hierarchically reduce summary to target size.
        
        Args:
            combined_summary: Long combined summary text
            
        Returns:
            Reduced summary within target
        """
        tokens = self._count_tokens(combined_summary)
        
        if tokens <= self.target_tokens:
            return combined_summary
        
        if self.summarizer is None:
            logger.warning("No summarizer available for hierarchical reduction, using truncation")
            return self._truncate(combined_summary, self.target_tokens)
        
        logger.info(f"Hierarchical reduction: {tokens} tokens -> {self.target_tokens} tokens")
        
        # Split into sections
        sections = self._split_into_sections(combined_summary)
        
        # Iteratively reduce
        iteration = 0
        while tokens > self.target_tokens and iteration < self.max_iterations:
            iteration += 1
            
            # Batch sections and summarize each batch
            batches = self._create_batches(sections, self.batch_size)
            new_sections = []
            
            for batch in batches:
                batch_text = "\n\n".join(batch)
                if self._count_tokens(batch_text) > 50:  # Skip if too short
                    summary = self._summarize_text(batch_text, max_length=150)
                    new_sections.append(summary)
            
            sections = new_sections
            current_text = "\n\n".join(sections)
            tokens = self._count_tokens(current_text)
            
            logger.debug(f"Iteration {iteration}: {len(sections)} sections, {tokens} tokens")
        
        final_text = "\n\n".join(sections)
        
        # Final truncation if still over
        if self._count_tokens(final_text) > self.target_tokens:
            final_text = self._truncate(final_text, self.target_tokens)
        
        return final_text
    
    def _split_into_sections(self, text: str) -> List[str]:
        """Split text into sections (by double newline or paragraphs)"""
        sections = [s.strip() for s in text.split('\n\n') if s.strip()]
        return sections if sections else [text]
    
    def _create_batches(self, sections: List[str], batch_size: int) -> List[List[str]]:
        """Group sections into batches"""
        batches = []
        for i in range(0, len(sections), batch_size):
            batches.append(sections[i:i+batch_size])
        return batches
    
    def _summarize_text(self, text: str, max_length: int = 150) -> str:
        """Summarize text using transformer model"""
        try:
            summary = self.summarizer(text, max_length=max_length, min_length=30, do_sample=False)
            return summary[0]['summary_text']
        except:
            # Fallback: return first part
            return self._truncate(text, max_length * 5)
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens (whitespace split approximation)"""
        return len(text.split())
    
    def _truncate(self, text: str, target_tokens: int) -> str:
        """Truncate text to target token count"""
        words = text.split()
        if len(words) <= target_tokens:
            return text
        return " ".join(words[:target_tokens]) + "..."
