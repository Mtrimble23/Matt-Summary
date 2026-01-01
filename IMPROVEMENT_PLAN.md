# GNN Model Improvement Plan

## Current State
- **Model Performance**: All predictions ~0.5 (untrained)
- **Training Data**: 40 synthetic meetings, 10-12 utterances each
- **Loss**: Stuck at 1.40 (train) / 1.58 (dev) from epoch 2
- **Action F1**: 0.000 across all epochs
- **Salience F1**: 0.46-0.52 (barely above random)

## Root Causes
1. **Synthetic data too simple**: Generic patterns, short meetings
2. **Balanced labels**: ~50/50 split means model learns to predict 0.5
3. **Insufficient training examples**: Only 40 meetings
4. **No class weighting**: Rare action items not prioritized

---

## Implementation Plan

### Phase 1: Fix Data Generation (CRITICAL) 🔴
**Goal**: Create realistic, diverse training data

**Tasks**:
1. ✅ Analyze current synthetic data generator
2. ⬜ Increase meeting length (10-12 → 25-50 utterances)
3. ⬜ Add realistic dialogue patterns:
   - Small talk / greetings
   - Topic transitions
   - Questions and clarifications
   - Multiple speakers
4. ⬜ Improve commitment patterns:
   - Add more variations ("planning to", "going to", "need to")
   - Include deadlines in text ("by Friday", "next week")
   - Add assignee mentions ("John, can you...")
5. ⬜ Better label distribution:
   - Salience: 20-30% of utterances (not 50%)
   - Actions: 5-15% of utterances (not 50%)
6. ⬜ Generate 100 training meetings (up from 40)
7. ⬜ Add 20 dev meetings (up from 5)

**Files to modify**:
- `data/synthetic/generate_synthetic.py`

**Success criteria**:
- 100+ training meetings
- 25-50 utterances per meeting
- Realistic label distribution (20-30% salient, 5-15% action)
- Diverse vocabulary and patterns

---

### Phase 2: Add Class Weighting 🟡
**Goal**: Handle imbalanced labels

**Tasks**:
1. ⬜ Calculate label distribution in training data
2. ⬜ Implement weighted BCE loss:
   ```python
   # Weight positive class higher
   pos_weight_salience = torch.tensor([3.0])  # 1:3 ratio
   pos_weight_action = torch.tensor([10.0])   # 1:10 ratio
   
   salience_loss = F.binary_cross_entropy_with_logits(
       salience_logits, salience_targets,
       pos_weight=pos_weight_salience
   )
   ```
3. ⬜ OR implement focal loss (focuses on hard examples):
   ```python
   def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
       bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
       p_t = torch.exp(-bce)
       focal = alpha * (1 - p_t) ** gamma * bce
       return focal.mean()
   ```

**Files to modify**:
- `train_gnn.py` (loss computation)

**Success criteria**:
- Loss function prioritizes rare classes
- Action F1 > 0.0 during training

---

### Phase 3: Retrain with New Data 🟢
**Goal**: Train model with improved data and loss

**Tasks**:
1. ⬜ Generate new synthetic dataset (Phase 1)
2. ⬜ Update training config:
   - Batch size: 4 → 8
   - Epochs: 30 → 50
   - Learning rate: 0.001 → 0.0005 (with scheduler)
3. ⬜ Add learning rate scheduler:
   ```python
   scheduler = ReduceLROnPlateau(optimizer, mode='min', 
                                  factor=0.5, patience=5)
   ```
4. ⬜ Train model
5. ⬜ Monitor metrics carefully:
   - Both salience and action F1 should increase
   - Loss should decrease steadily
   - Dev metrics should improve

**Files to modify**:
- `train_gnn.py`
- `config.yaml`

**Success criteria**:
- Action F1 > 0.3 on dev set
- Salience F1 > 0.6 on dev set
- Loss decreases consistently
- Predictions vary (not all 0.5)

---

### Phase 4: Test and Validate 🔵
**Goal**: Verify improvements on real data

**Tasks**:
1. ⬜ Run `test_real_data.py` with new model
2. ⬜ Check score distributions:
   - Should see range 0.2-0.8 (not all 0.5)
   - High-confidence actions should be clear
3. ⬜ Manually review extracted actions:
   - Reduce false positives
   - Ensure key commitments captured
4. ⬜ Adjust thresholds if needed:
   - `gnn.action_threshold`: 0.45 → 0.6 (back to original)
   - `gnn.salience_threshold`: tune based on results

**Success criteria**:
- 10-20 meaningful action items (not 40+ noise)
- Scores show clear separation (actions > 0.6, non-actions < 0.4)
- Real commitments from meeting captured

---

### Phase 5: Advanced Improvements (Optional) ⚪
**Only if Phases 1-4 don't achieve targets**

**Tasks**:
1. ⬜ Use Relational GCN (RGCN) to leverage edge types
2. ⬜ Add residual connections in GNN
3. ⬜ Experiment with different architectures (GAT, GraphSAGE)
4. ⬜ Add data augmentation (synonym replacement, paraphrase)
5. ⬜ Use real meeting data (AMI/ICSI) if available

---

## Metrics to Track

### Training Metrics
- **Train Loss**: Should decrease to < 0.5
- **Dev Loss**: Should decrease to < 0.8
- **Salience F1**: Target > 0.65
- **Action F1**: Target > 0.30
- **Epochs until convergence**: Should be 15-30

### Inference Metrics (Real Data)
- **Score distribution**: Should span 0.2-0.8
- **Action items extracted**: 10-20 meaningful items
- **False positive rate**: < 30%
- **Key commitments captured**: > 80%

---

## Timeline Estimate

1. **Phase 1 (Data)**: 2-3 hours
2. **Phase 2 (Loss)**: 30 minutes
3. **Phase 3 (Training)**: 1 hour (+ training time)
4. **Phase 4 (Testing)**: 30 minutes
5. **Phase 5 (Advanced)**: 2-4 hours (if needed)

**Total**: 4-5 hours of work

---

## Next Steps

1. Start with Phase 1 - inspect and improve `generate_synthetic.py`
2. Run generation to create new dataset
3. Implement Phase 2 - add class weighting
4. Retrain model (Phase 3)
5. Test on real data (Phase 4)

**Current Priority**: Phase 1 - Fix synthetic data generation
