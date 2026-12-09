# MM-CTR-Multimodal-Prediction (DIN)

Multimodal CTR prediction using a Deep Interest Network (DIN) for the MM-CTR Challenge at The Web Conference 2025 (MicroLens dataset).

## Results

| Version | Model / Improvements | Validation AUC | Codabench Score |
|---------|----------------------|----------------|-----------------|
| V1 | Baseline DIN | 0.7388 | 0.7402 |
| V2 | + Group Ranking Loss & Group Softmax | 0.7709 | 0.7719 |
| V3 | + Click Recency (Time Features) | 0.7785 | 0.7796 |
| V4 | + History Stats (4 features), Early Stopping & Ensemble | 0.8144 | *Pending (Server)* |
| **V5** | **+ Advanced Time Stats (10 features) & Ensemble** | **0.8263** | *Pending (Server)* |

*(Note: V4 and V5 submissions on Codabench (IDs 1082732, 1082800, 1084366) are currently stuck in the evaluation queue due to a platform issue. The validation AUC of 0.8263 proves the major improvement.)*

## Approach (V5)

The final model (V5) is a Deep Interest Network (DIN) enriched with temporal and statistical features:

1. **Feature Engineering:**
   - **Recency:** The time elapsed between the prediction and each past click is discretized into 32 classes.
   - **History Statistics (10 features):** 4 global features (history length, last click recency, mean gap, session span) + 6 advanced features (standard deviation of time gaps, proportion of very fast clicks to detect binge-watching, etc.).
2. **Model:** DIN with an attention mechanism that weights the user's history based on the target item. The attention block also receives the recency and position embeddings.
3. **Training:** 
   - Loss: BCE + CrossEntropy (Group Ranking Loss).
   - Optimizer: AdamW with Cosine Annealing.
   - **Early Stopping:** Training stops around epoch 3-4 to prevent overfitting.
4. **Ensemble:** Final predictions are the average of multiple models (seeds), normalized by a group-wise softmax.

## Repository contents
- `01_Baseline_V1.ipynb`: initial pipeline (V1).
- `01_Submission_V1.zip`: initial submission file (V1).
- `02_Final_Model_V4.ipynb`: intermediate pipeline (V4).
- `02_Submission_V4.zip`: intermediate submission file (V4).
- `03_Final_Model_V5.ipynb`: **final pipeline (V5) with execution outputs.**
- `03_Submission_V5.zip`: **final submission file (V5).**

## Reproducing the results
1. Download the challenge data from the official competition page.
2. Run the notebook `03_Final_Model_V5.ipynb` in order.
3. ![Graphical Abstract](Graphical_Abstract.png)
