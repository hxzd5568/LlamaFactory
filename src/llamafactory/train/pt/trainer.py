# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import MethodType
from typing import TYPE_CHECKING, Optional

import torch
from transformers import Trainer
from typing_extensions import override

from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..trainer_utils import (
    CheckpointEngineFlushCallback,
    begin_checkpoint_engine_commit,
    create_custom_optimizer,
    create_custom_scheduler,
    flush_checkpoint_engine_persist,
)


if TYPE_CHECKING:
    from transformers import ProcessorMixin

    from ...hparams import FinetuningArguments


class CustomTrainer(Trainer):
    r"""
    Inherits Trainer for custom optimizer.
    """

    def __init__(
        self, finetuning_args: "FinetuningArguments", processor: Optional["ProcessorMixin"], **kwargs
    ) -> None:
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")

        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args
        self._ckpt_engine_pending = False
        self._ckpt_engine_drain_time = 0.0
        self._ckpt_engine_save_time = 0.0
        self._micro_count = 0
        self.add_callback(CheckpointEngineFlushCallback(self))

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

    @override
    def compare_trainer_and_checkpoint_args(self, training_args, trainer_state):
        super().compare_trainer_and_checkpoint_args(training_args, trainer_state)
        # transformers >= 4.51 stores save_steps/logging_steps/eval_steps in TrainerState, and the
        # save/log/eval conditions (trainer_callback.py) read `state.*_steps` instead of `args.*_steps`.
        # On resume, `_inner_training_loop` loads `self.state` from the checkpoint's trainer_state.json
        # (which restores the OLD *_steps) and then calls this method; re-derive them from the current
        # CLI config so a checkpoint saved with save_steps=2 does not keep saving every 2 steps when
        # the new config says save_steps=10.
        trainer_state.compute_steps(training_args, training_args.max_steps)

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler()

    @override
    def _save_checkpoint(self, model, trial):
        flush_checkpoint_engine_persist(self)  # flush a still-pending persist before the next save
        super()._save_checkpoint(model, trial)
        begin_checkpoint_engine_commit(self)

    @override
    def training_step(self, model, inputs, *args, **kwargs):
        self._micro_count = getattr(self, "_micro_count", 0) + 1
        if (
            getattr(self, "_ckpt_engine_pending", False)
            and self._micro_count % self.args.gradient_accumulation_steps == 0
        ):
            # tightly before the optimizer update (engine.step() runs inside backward)
            flush_checkpoint_engine_persist(self)

        return super().training_step(model, inputs, *args, **kwargs)
