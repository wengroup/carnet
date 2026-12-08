from carnet.data.sampler import ReplaySampler


def test_replay_sampler_draws_exact_source_quotas_without_replacement():
    sampler = ReplaySampler(
        primary_size=4,
        replay_size=10,
        primary_samples_per_epoch=None,
        replay_samples_per_epoch=6,
        seed=17,
    )

    indices = list(sampler)
    primary = [index for index in indices if index < 4]
    replay = [index for index in indices if index >= 4]

    assert len(indices) == len(sampler) == 10
    assert len(primary) == len(set(primary)) == 4
    assert len(replay) == len(set(replay)) == 6
    assert indices == list(ReplaySampler(4, 10, None, 6, seed=17))
