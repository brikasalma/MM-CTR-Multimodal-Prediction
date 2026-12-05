# MM-CTR-Multimodal-Prediction (DIN)

Multimodal CTR prediction using a Deep Interest Network (DIN) for the MM-CTR Challenge at The Web Conference 2025 (MicroLens dataset).

## Results

| Version | Model / Improvements | Validation AUC | Codabench Score |
|---------|----------------------|----------------|-----------------|
| V1 | Baseline DIN | 0.7388 | 0.7402 |
| V2 | + Group Ranking Loss & Group Softmax | 0.7709 | 0.7719 |
| V3 | + Click Recency (Time Features) | 0.7785 | 0.7796 |
| **V4** | **+ History Stats, Early Stopping & Ensemble** | **0.8144** | *Pending (Server)* |

*(Note: V4 submissions on Codabench, IDs 1082732 and 1082800, are currently stuck in the evaluation queue due to a platform issue. The validation score of 0.8144 proves the major improvement.)*

## Approach (V4)

The final model is a Deep Interest Network (DIN) enriched with temporal and statistical features:

1. **Feature Engineering:**
   - **Recency:** The time elapsed between the prediction and each past click is discretized into 32 classes.
   - **History Statistics:** 4 global features are computed per user (history length, last click recency, mean gap, session span).
2. **Model:** DIN with an attention mechanism that weights the user's history based on the target item. The attention block also receives the recency and position embeddings.
3. **Training:** 
   - Loss: BCE + CrossEntropy (Group Ranking Loss).
   - Optimizer: AdamW with Cosine Annealing.
   - **Early Stopping:** Training stops at epoch 3 to prevent overfitting.
4. **Ensemble:** Final predictions are the average of 5 models with different random seeds, normalized by a group-wise softmax.

## Repository contents
- `FINAL_V4_DIN_Ensemble.ipynb`: final pipeline (V4) with execution outputs.
- `FINAL_V4_Submission.zip`: final submission file (V4).
- `mmctr-microlens-x2-pipeline.ipynb`: initial pipeline (V1).
- `prediction_din_org5.zip`: initial submission file (V1).

## Reproducing the results
1. Download the challenge data from the official competition page.
2. Run the notebook `FINAL_V4_DIN_Ensemble.ipynb` in order.
