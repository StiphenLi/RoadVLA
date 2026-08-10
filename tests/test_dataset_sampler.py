from __future__ import annotations

from dataset.nuscenes_dataset import DistributedEvalSampler


def test_distributed_eval_sampler_has_no_duplicates_or_padding():
    dataset = list(range(7))
    shards = [list(DistributedEvalSampler(dataset, num_replicas=3, rank=rank)) for rank in range(3)]
    flattened = [index for shard in shards for index in shard]
    assert sorted(flattened) == list(range(len(dataset)))
    assert len(flattened) == len(set(flattened))
