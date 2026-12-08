"""
Check that the `torch.utils.data` port of the LES benchmark pipeline
(`geodenoising.data.les_benchmark`) yields exactly what the original
`torchdata.datapipes` pipeline (`geodenoising.data.les_benchmark_datapipes`)
does, for the same random state.

These tests need the 2022 stack with `torchdata.datapipes` and go when the
datapipe pipeline is removed.
"""
import random
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch
import xarray as xr
from torchdata.datapipes.iter import IterableWrapper

from geodenoising.data import les_benchmark as new
from geodenoising.data import les_benchmark_datapipes as old

MODELS = "n2c n2n ssdn".split()
SEED = 2022

# small, non-square domains so that there are fewer y-z than x-z tiles, the
# last batch is incomplete, and xbatcher drops the remainder in each direction
TILE_SIZE = 8
BATCH_SIZE = 3


def _create_test_data(scale, offset):
    x_ = np.arange(0, 200, 10)
    y_ = np.arange(0, 120, 10)
    z_ = np.arange(0, 100, 10)
    ds = xr.Dataset(coords=dict(xt=x_, yt=y_, zt=z_))
    da = offset + scale * np.sin((ds.xt * ds.yt) * ds.zt)
    da.attrs["long_name"] = "fake water-vapour measurements"
    da.attrs["units"] = "g/kg"
    return da


@pytest.fixture(scope="module")
def filepaths():
    # two files with different mean and std, so that it matters which file
    # the normalisation statistics come from
    tfiles = []
    for scale, offset in [(1.0, 10.0), (3.0, 14.0)]:
        tfile = tempfile.NamedTemporaryFile(suffix=".nc")  # noqa
        _create_test_data(scale=scale, offset=offset).to_netcdf(tfile.name)
        tfiles.append(tfile)
    yield [tfile.name for tfile in tfiles]
    for tfile in tfiles:
        tfile.close()


def _seed_all(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _assert_batches_equal(batches_old, batches_new):
    assert len(batches_old) == len(batches_new)
    for batch_old, batch_new in zip(batches_old, batches_new):
        if torch.is_tensor(batch_old):
            batch_old, batch_new = [batch_old], [batch_new]
        else:
            assert isinstance(batch_new, tuple)
            assert len(batch_old) == len(batch_new)
        for t_old, t_new in zip(batch_old, batch_new):
            assert t_old.dtype == t_new.dtype == torch.float32
            assert t_old.shape == t_new.shape
            assert torch.equal(t_old, t_new)


def _assert_rng_states_equal(state_a, state_b):
    np_a, torch_a = state_a
    np_b, torch_b = state_b
    assert np_a[0] == np_b[0]
    np.testing.assert_array_equal(np_a[1], np_b[1])
    assert np_a[2:] == np_b[2:]
    assert torch.equal(torch_a, torch_b)


def _rng_state():
    return np.random.get_state(), torch.get_rng_state()


def test_port_does_not_import_torchdata():
    code = (
        "import sys; import geodenoising.benchmark; "
        "assert 'torchdata' not in sys.modules, 'torchdata imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_global_mean_and_std(filepaths):
    dp_src = IterableWrapper(filepaths).open_xarray_dataarray()
    mean_old = next(iter(dp_src.zip().map(old.aggregate_mean))).item()
    std_old = next(iter(dp_src.zip().map(old.aggregate_std))).item()

    mean_new, std_new = new.compute_global_mean_and_std(filepaths)

    assert mean_new == mean_old
    assert std_new == std_old
    # both take the statistics from the first file only
    da_first = xr.open_dataarray(filepaths[0])
    assert mean_new == pytest.approx(da_first.mean().item())


def test_source_chips(filepaths):
    # the chipping and shuffling part of the datapipe pipeline
    dp_src = IterableWrapper(filepaths).open_xarray_dataarray()
    dp_src_x, dp_src_y = dp_src.fork(num_instances=2)
    dp_x = dp_src_x.slice_with_xbatcher(
        input_dims=dict(xt=TILE_SIZE, yt=1, zt=TILE_SIZE)
    )
    dp_y = dp_src_y.slice_with_xbatcher(
        input_dims=dict(yt=TILE_SIZE, xt=1, zt=TILE_SIZE)
    )
    _seed_all()
    chips_old = list(dp_x.mux(dp_y).shuffle())

    _seed_all()
    chips_new = list(new._create_source_chips(filepaths, tile_size=TILE_SIZE))

    assert len(chips_old) == len(chips_new) > 0
    for chip_old, chip_new in zip(chips_old, chips_new):
        xr.testing.assert_identical(chip_old, chip_new)

    # both x-z and y-z slices are in there
    assert any(chip.yt.size == 1 for chip in chips_new)
    assert any(chip.xt.size == 1 for chip in chips_new)


@pytest.mark.parametrize("n_samples", [5, 1000])
@pytest.mark.parametrize("model_name", MODELS)
def test_benchmarking_pipeline(filepaths, model_name, n_samples):
    """
    Same batches (chips, noise, normalisation, shapes) in each pass. With
    `n_samples=5` the stream is cut short, with `n_samples=1000` it runs out
    and ends with an incomplete batch.

    The random state is reseeded before each pass: when the stream is cut
    short, the datapipe n2c and n2n pipelines go on drawing noise for all the
    remaining chips (torch's `zip()` drains its inputs when it is closed), so
    their random state after a pass differs from the port's, which draws
    noise only for the batches it reads.
    """
    kwargs = dict(
        filepaths=filepaths,
        model_name=model_name,
        n_samples=n_samples,
        noise_sigma=0.2,
        tile_size=TILE_SIZE,
        batch_size=BATCH_SIZE,
    )
    drains_when_cut_short = model_name in ["n2c", "n2n"] and n_samples == 5
    results = {}
    for name, module in [("old", old), ("new", new)]:
        pipeline = module.create_benchmarking_pipeline(**kwargs)
        batches, states = [], []
        # two passes over the same dataset object, each with its own seed
        for seed in [SEED, SEED + 1]:
            _seed_all(seed)
            batches += list(pipeline)
            states.append(_rng_state())
        results[name] = (batches, states)

    batches_old, states_old = results["old"]
    batches_new, states_new = results["new"]
    _assert_batches_equal(batches_old, batches_new)
    if not drains_when_cut_short:
        for state_old, state_new in zip(states_old, states_new):
            _assert_rng_states_equal(state_old, state_new)

    n_batches = len(batches_new) // 2
    if n_samples == 5:
        assert n_batches == 5
    else:
        assert n_batches < n_samples
        last_batch = batches_new[n_batches - 1]
        last_input = last_batch if model_name == "ssdn" else last_batch[0]
        assert 0 < last_input.shape[0] < BATCH_SIZE
    first_input = batches_new[0] if model_name == "ssdn" else batches_new[0][0]
    assert first_input.shape == (BATCH_SIZE, 1, TILE_SIZE, TILE_SIZE)


@pytest.mark.parametrize("model_name", MODELS)
def test_training_benchmark_pipeline(filepaths, model_name):
    kwargs = dict(
        filepaths=filepaths,
        model_name=model_name,
        n_samples=20,
        tile_size=TILE_SIZE,
        batch_size=BATCH_SIZE,
        train_val_split=0.8,
        seed=42,
    )
    results = {}
    for name, module in [("old", old), ("new", new)]:
        train, val = module.create_training_benchmark_pipeline(**kwargs)
        # as in training: an epoch of training, then validation, twice. Each
        # pass is reseeded, see `test_benchmarking_pipeline`
        batches = []
        for i, split in enumerate([train, val, train, val]):
            _seed_all(SEED + i)
            batches_split = list(split)
            assert len(batches_split) > 0
            batches += batches_split
        results[name] = batches

    _assert_batches_equal(results["old"], results["new"])


@pytest.mark.parametrize("buffer_size", [1, 7, 100])
def test_buffered_shuffle(buffer_size):
    items = list(range(50))
    shuffled_old = list(
        IterableWrapper(items).shuffle(buffer_size=buffer_size).set_seed(SEED)
    )
    shuffled_new = list(
        new._buffered_shuffle(items, rng=random.Random(SEED), buffer_size=buffer_size)
    )
    assert shuffled_new == shuffled_old
    assert sorted(shuffled_new) == items


def test_interleave():
    a, b, c = range(0, 7), range(100, 105), range(200, 206)
    assert list(new._interleave(a, b, c)) == list(
        IterableWrapper(a).mux(IterableWrapper(b), IterableWrapper(c))
    )


@pytest.mark.parametrize(
    "weights, total_length",
    [
        (dict(train=0.9, val=0.1), 100),
        (dict(a=1, b=2, c=3), 6),
        (dict(t=0.7, v=0.3), 13),
    ],
)
def test_random_split(weights, total_length):
    items = list(range(total_length))
    splits_old = IterableWrapper(items).random_split(
        weights=weights, seed=SEED, total_length=total_length
    )
    splits_new = [
        new.RandomSplitDataset(
            items, weights=weights, seed=SEED, total_length=total_length, target=k
        )
        for k in weights
    ]
    for split_old, split_new in zip(splits_old, splits_new):
        assert list(split_new) == list(split_old)
        # same assignment on a second pass
        assert list(split_new) == list(split_old)
