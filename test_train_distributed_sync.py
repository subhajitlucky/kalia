"""Exercise rank-zero validation and checkpoint coordination with Gloo."""

import datetime
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from train import evaluate, rank_zero_call, rank_zero_flag


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 2)
        self.register_buffer('offset', torch.ones(1))

    def forward(self, x, y):
        result = self.layer(x) + self.offset
        return result, (result - y).square().mean()


class TinyDataset:
    def get_batch(self, batch_size, device):
        x = torch.ones((batch_size, 2), device=device)
        return x, x


def distributed_worker(rank, init_path, output_dir):
    dist.init_process_group('gloo', init_method=f'file://{init_path}',
                            rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=15))
    try:
        model = DistributedDataParallel(TinyModel())
        x = torch.ones((8, 2))
        model(x, x)[1].backward()
        model.zero_grad()
        loss, _ = rank_zero_call(rank == 0, 2,
                                 lambda: evaluate(model, TinyDataset(), 1))
        assert loss >= 0
        model(x, x)[1].backward()
        ran = rank_zero_call(rank == 0, 2, lambda: 'saved')
        assert ran == 'saved'
        assert rank_zero_flag(rank == 0, rank == 0, 2, torch.device('cpu'))
        def fail():
            raise OSError('upload failed')
        try:
            rank_zero_call(rank == 0, 2, fail)
        except RuntimeError as exc:
            assert 'upload failed' in str(exc)
        else:
            raise AssertionError('upload failure was not propagated')
        Path(output_dir, f'rank-{rank}').write_text('ok')
    finally:
        dist.destroy_process_group()


def test_two_ranks_coordinate_validation_and_checkpoint_errors(tmp_path):
    mp.spawn(distributed_worker, args=(str(tmp_path / 'rendezvous'), str(tmp_path)),
             nprocs=2, join=True)
    assert [(tmp_path / f'rank-{rank}').read_text() for rank in (0, 1)] == ['ok', 'ok']
