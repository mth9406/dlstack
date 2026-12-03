"""Language-model objectives."""

import torch.nn.functional as F

from .base import Objective, model_output


class NextTokenLoss(Objective):
    """Mean cross-entropy of each token given the tokens before it. The model is called as model(input_ids=...)."""

    def __call__(self, model, batch):
        ids = batch["input_ids"]
        logits = model_output(model(input_ids=ids))
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), ids[:, 1:].reshape(-1), ignore_index=-100)
        return loss, {"loss": loss.detach()}
