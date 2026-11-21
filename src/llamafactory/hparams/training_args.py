import json
from dataclasses import dataclass, field
from typing import Literal, Optional, Union

from transformers import Seq2SeqTrainingArguments
from transformers.training_args import _convert_str_dict

from ..extras.misc import use_ray


@dataclass
class RayArguments:
    r"""
    Arguments pertaining to the Ray training.
    """

    ray_run_name: Optional[str] = field(
        default=None,
        metadata={"help": "The training results will be saved at `<ray_storage_path>/ray_run_name`."},
    )
    ray_storage_path: str = field(
        default="./saves",
        metadata={"help": "The storage path to save training results to"},
    )
    ray_num_workers: int = field(
        default=1,
        metadata={"help": "The number of workers for Ray training. Default is 1 worker."},
    )
    resources_per_worker: Union[dict, str] = field(
        default_factory=lambda: {"GPU": 1},
        metadata={"help": "The resources per worker for Ray training. Default is to use 1 GPU per worker."},
    )
    placement_strategy: Literal["SPREAD", "PACK", "STRICT_SPREAD", "STRICT_PACK"] = field(
        default="PACK",
        metadata={"help": "The placement strategy for Ray training. Default is PACK."},
    )

    def __post_init__(self):
        self.use_ray = use_ray()
        if isinstance(self.resources_per_worker, str) and self.resources_per_worker.startswith("{"):
            self.resources_per_worker = _convert_str_dict(json.loads(self.resources_per_worker))


@dataclass
class CheckpointEngineArguments:
    r"""Arguments pertaining to the DataStates-style checkpoint engines (compcheck/datastates)."""

    checkpoint_engine: Optional[str] = field(
        default=None,
        metadata={"help": "Checkpoint engine to use: compcheck (casync) or datastates. Default is None."},
    )
    async_load: bool = field(
        default=False,
        metadata={"help": "Whether to enable the two-stage asynchronous load layout in the checkpoint engine."},
    )
    hot_weights: bool = field(
        default=False,
        metadata={"help": "Whether to keep an in-memory hot backup of the weights after save."},
    )
    host_cache_size: int = field(
        default=10,
        metadata={"help": "Host cache size (GB) for the checkpoint engine."},
    )
    error_bound: float = field(
        default=0.001,
        metadata={"help": "Error bound of the lossy compression used by the checkpoint engine."},
    )
    overlap_reserve_mb: int = field(
        default=10000,
        metadata={"help": "GPU MB reserved for the fwd/bwd overlap window during async load."},
    )
    stage_requirement_mb: int = field(
        default=2850,
        metadata={"help": "MB of decompressed optimizer-state tensors staged back to pinned host memory."},
    )


@dataclass
class TrainingArguments(CheckpointEngineArguments, RayArguments, Seq2SeqTrainingArguments):
    r"""
    Arguments pertaining to the trainer.
    """

    def __post_init__(self):
        Seq2SeqTrainingArguments.__post_init__(self)
        RayArguments.__post_init__(self)
