# sr/ddp.py — DDP initialisation / teardown helpers.

import os

import torch
import torch.distributed as dist


def setup_ddp() -> None:
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def cleanup_ddp() -> None:
    dist.destroy_process_group()


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", 1)) > 1


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def is_main() -> bool:
    return local_rank() == 0
