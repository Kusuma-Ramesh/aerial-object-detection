# Model comparison report

Ranking rule: highest test F1 -> accuracy -> lowest latency. Positive class = **drone**.

                 Model  Accuracy  Precision  Recall     F1  ROC-AUC  Train time (min)  Latency (ms/img)  Params (M)  Size (MB)  Gen. gap
MobileNetV2 (transfer)    0.9721     0.9783  0.9574 0.9677   0.9985            10.275             38.06      2.4272      23.75   -0.0115
            Custom CNN    0.8512     0.9429  0.7021 0.8049   0.9261           171.900             66.48      1.2422      15.05   -0.0480

**Best model: MobileNetV2 (transfer)** (F1 0.9677, accuracy 0.9721) -> saved as `models/best_model.keras` for the Streamlit app.