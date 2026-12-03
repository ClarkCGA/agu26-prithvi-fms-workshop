"""Training task variants used by the Prithvi-EO experiments."""

from __future__ import annotations

from typing import Any

import torch
from lightning.pytorch.callbacks import Callback

from terratorch.tasks import SemanticSegmentationTask
from terratorch.tasks.segmentation_tasks import to_segmentation_prediction


class EpochProgressCallback(Callback):
    """Print one concise progress line when each training epoch completes."""

    def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        if trainer.is_global_zero:
            print(f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs} complete", flush=True)



class EpochLoggingSemanticSegmentationTask(SemanticSegmentationTask):
    """Log the batch-size-weighted training loss once per epoch."""

    def training_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> torch.Tensor:
        x = batch["image"]
        y = self.squeeze_ground_truth(batch["mask"])
        other_keys = batch.keys() - {"image", "mask", "filename"}
        rest = {key: batch[key] for key in other_keys}
        model_output = self(x, **rest)
        losses = self.train_loss_handler.compute_loss(model_output, y, self.criterion, self.aux_loss)

        for name, value in losses.items():
            self.log(
                f"{self.train_loss_handler.loss_prefix}{name}",
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=y.shape[0],
            )

        self.train_metrics.update(to_segmentation_prediction(model_output), y)
        return losses["loss"]
