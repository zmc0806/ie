import torch
import torch.nn as nn
import torch.nn.functional as F

# Improve this model!
class SequenceClassifier(nn.Module):
    def __init__(
        self,
        num_classes,
        feat_dim=48,
    ):
        super().__init__()

        self.classifier = nn.Linear(feat_dim, num_classes)

    # -------------------------------------------------

    def forward(self, input_features):
        """
        input_ids: (B, T, D)
        """

        logits = self.classifier(input_features)

        return logits
