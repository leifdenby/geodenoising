"""
Data pipeline for benchmarking the denoisers on LES fields with added noise,
built on plain `torch.utils.data` and xbatcher.

This is a port of the original `torchdata.datapipes` pipeline. On the
2022-12 stack both yielded identical batches for the same torch and numpy
random states; that equivalence test was removed together with the datapipe
version (see the git history, PR #10). As in the datapipe version, each pass
over a dataset reshuffles the tiles (with a seed drawn from torch's global
RNG) and draws fresh noise (from numpy's global RNG).

The stream of batches is built as:

1. open each file and cut it into 2D tiles with xbatcher, x-z slices and y-z
   slices, interleaved;
2. shuffle the tiles through a buffer;
3. a per-model builder (`_create_<model>_benchmarking_pipeline`) adds noise,
   normalises with the global mean and std, batches, and stacks into tensors,
   giving a tensor (ssdn) or an `(input, target)` pair of tensors (n2c, n2n);
4. stop after `n_samples` batches.
"""
import random

import numpy as np
import torch
import xarray as xr
import xbatcher
from torch.utils.data import IterableDataset

# same buffer size as the default of torchdata's `shuffle()`
SHUFFLE_BUFFER_SIZE = 10000


def xr_collate_fn(samples) -> torch.Tensor:
    """
    Converts individual xarray.DataArray objects to a torch.Tensor (float32
    dtype), and stacks them all into a single torch.Tensor.
    """
    tensors = []

    for sample in samples:
        data = sample.squeeze().data.astype(dtype="float32")
        if len(data.shape) == 2:
            # add channel axis if we've only got one channel
            data = data[np.newaxis, ...]
        tensor = torch.as_tensor(data=data)
        tensors.append(tensor)

    return torch.stack(tensors=tensors)


def normalize(da, mean, std):
    """
    Normalize the data with a fixed mean and std
    """
    long_name = da.long_name
    da = da - mean
    da = da / std
    da.attrs["long_name"] = f"Normalized {long_name}"
    da.attrs["units"] = "1"
    return da


def add_noise(da, sigma):
    """
    Add normally distributed noise with mean zero and standard deviation
    `sigma`, drawn from numpy's global random state
    """
    noise = np.random.normal(scale=sigma, size=da.shape)
    da_noisy = da + noise
    da_noisy.attrs["long_name"] = f"{da.long_name} with added noise"
    da_noisy.attrs["units"] = da.units
    return da_noisy


def compute_global_mean_and_std(filepaths):
    """
    Mean and standard deviation used for normalisation. Like the datapipe
    pipeline, these are computed from the first file only.
    """
    da_all = xr.concat([xr.open_dataarray(filepaths[0])], dim="sample")
    return da_all.mean().item(), da_all.std().item()


def _open_dataarray(filepath):
    da = xr.open_dataarray(filepath)
    if da.name is None:
        # xbatcher can't convert an unnamed DataArray to a Dataset (the same
        # workaround as in zen3geo's `slice_with_xbatcher`)
        name = xr.backends.api.DATAARRAY_VARIABLE
        da = da.to_dataset(name=name)[name]
    return da


def _iter_tiles(filepaths, input_dims):
    for filepath in filepaths:
        da = _open_dataarray(filepath)
        yield from xbatcher.BatchGenerator(da, input_dims=input_dims)


def _interleave(*iterables):
    """
    Take one item from each iterable in turn and stop as soon as any of them
    is exhausted, dropping the incomplete round (like torch's `mux()`)
    """
    iterators = [iter(it) for it in iterables]
    while True:
        items = []
        for it in iterators:
            try:
                items.append(next(it))
            except StopIteration:
                return
        yield from items


def _buffered_shuffle(iterable, rng, buffer_size=SHUFFLE_BUFFER_SIZE):
    """
    Shuffle through a buffer of `buffer_size` items, the same algorithm as
    torch's `shuffle()`
    """
    buffer = []
    for x in iterable:
        if len(buffer) == buffer_size:
            idx = rng.randint(0, len(buffer) - 1)
            val, buffer[idx] = buffer[idx], x
            yield val
        else:
            buffer.append(x)
    while buffer:
        idx = rng.randint(0, len(buffer) - 1)
        yield buffer.pop(idx)


def _draw_shuffle_seed():
    # drawn from torch's global RNG, like torch's `shuffle()` does when it is
    # (re)started
    return int(torch.empty((), dtype=torch.int64).random_().item())


def _create_source_chips(filepaths, tile_size):
    """
    Shuffled stream of clean 2D tiles: x-z slices and y-z slices of each file,
    interleaved. Reshuffled every time this is called.
    """
    chips_x = _iter_tiles(filepaths, input_dims=dict(xt=tile_size, yt=1, zt=tile_size))
    chips_y = _iter_tiles(filepaths, input_dims=dict(yt=tile_size, xt=1, zt=tile_size))
    rng = random.Random(_draw_shuffle_seed())
    return _buffered_shuffle(_interleave(chips_x, chips_y), rng=rng)


def _batched(iterable, batch_size):
    """
    Group into lists of `batch_size` items, keeping the last incomplete one
    """
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if len(batch) > 0:
        yield batch


def _to_batch_tensor(chips, mean_global, std_global):
    return xr_collate_fn(
        [normalize(chip, mean=mean_global, std=std_global) for chip in chips]
    )


# Per-model builders: each takes the stream of clean chips and yields batches.
# For models trained on pairs, the pairs are ordered (input, target), matching
# `x, y = batch` in the models' training step. Within a batch, noise is drawn
# for the whole input batch before the target batch, the order in which the
# datapipe pipeline drew it.


def _create_n2c_benchmarking_pipeline(
    clean_chips, noise_sigma, batch_size, mean_global, std_global
):
    for chips in _batched(clean_chips, batch_size):
        noisy = [add_noise(chip, sigma=noise_sigma) for chip in chips]
        yield (
            _to_batch_tensor(noisy, mean_global, std_global),
            _to_batch_tensor(chips, mean_global, std_global),
        )


def _create_n2n_benchmarking_pipeline(
    clean_chips, noise_sigma, batch_size, mean_global, std_global
):
    for chips in _batched(clean_chips, batch_size):
        noisy1 = [add_noise(chip, sigma=noise_sigma) for chip in chips]
        noisy2 = [add_noise(chip, sigma=noise_sigma) for chip in chips]
        yield (
            _to_batch_tensor(noisy1, mean_global, std_global),
            _to_batch_tensor(noisy2, mean_global, std_global),
        )


def _create_ssdn_benchmarking_pipeline(
    clean_chips, noise_sigma, batch_size, mean_global, std_global
):
    for chips in _batched(clean_chips, batch_size):
        noisy = [add_noise(chip, sigma=noise_sigma) for chip in chips]
        yield _to_batch_tensor(noisy, mean_global, std_global)


MODEL_PIPELINE_BUILDERS = dict(
    n2c=_create_n2c_benchmarking_pipeline,
    n2n=_create_n2n_benchmarking_pipeline,
    ssdn=_create_ssdn_benchmarking_pipeline,
)


def _take(iterable, n):
    # written like torchdata's `header()`, which pulls one item past the
    # limit before stopping, so that the same amount of noise is drawn
    i = 0
    for value in iterable:
        i += 1
        if i <= n:
            yield value
        else:
            break


class LESBenchmarkDataset(IterableDataset):
    """
    Stream of `n_samples` batches of LES tiles with added noise for training
    the denoiser `model_name`. Batching is done here, so use it with
    `DataLoader(..., batch_size=None)`.
    """

    def __init__(
        self,
        filepaths,
        model_name,
        n_samples=100,
        noise_sigma=0.2,
        tile_size=128,
        batch_size=16,
    ):
        super().__init__()
        if model_name not in MODEL_PIPELINE_BUILDERS:
            raise NotImplementedError(model_name)
        self.filepaths = list(filepaths)
        self.model_name = model_name
        self.n_samples = n_samples
        self.noise_sigma = noise_sigma
        self.tile_size = tile_size
        self.batch_size = batch_size
        self.mean_global, self.std_global = compute_global_mean_and_std(self.filepaths)

    def __iter__(self):
        clean_chips = _create_source_chips(
            filepaths=self.filepaths, tile_size=self.tile_size
        )
        batches = MODEL_PIPELINE_BUILDERS[self.model_name](
            clean_chips=clean_chips,
            noise_sigma=self.noise_sigma,
            batch_size=self.batch_size,
            mean_global=self.mean_global,
            std_global=self.std_global,
        )
        yield from _take(batches, self.n_samples)


def _normalize_weights(weights, total_length):
    total_weight = sum(weights)
    return [float(w) * total_length / total_weight for w in weights]


def _iter_random_split_keys(weights, total_length, seed):
    """
    Assign items to the keys of `weights` at random, drawing without
    replacement from `total_length` items (the algorithm of torchdata's
    `random_split()`)
    """
    rng = random.Random(seed)
    keys = list(weights.keys())
    norm_weights = _normalize_weights([weights[k] for k in keys], total_length)
    remaining_length = total_length
    while True:
        selected_key = rng.choices(keys, norm_weights)[0]
        index = keys.index(selected_key)
        norm_weights[index] -= 1
        remaining_length -= 1
        if norm_weights[index] < 0:
            norm_weights[index] = 0
            norm_weights = _normalize_weights(norm_weights, remaining_length)
        yield selected_key


class RandomSplitDataset(IterableDataset):
    """
    The items of `source` assigned to `target` by a random split with
    `weights`. Like torchdata's `random_split()`, every pass iterates through
    all of `source` and the assignment is redrawn from `seed`, so it is the
    same in every pass (but `source` itself may yield different items).
    """

    def __init__(self, source, weights, seed, total_length, target):
        super().__init__()
        if target not in weights:
            raise KeyError(f"`target={target}` does not match any key in `weights`.")
        self.source = source
        self.weights = weights
        self.seed = seed
        self.total_length = total_length
        self.target = target

    def __iter__(self):
        keys = _iter_random_split_keys(
            weights=self.weights, total_length=self.total_length, seed=self.seed
        )
        for sample in self.source:
            if next(keys) == self.target:
                yield sample


def create_benchmarking_pipeline(
    filepaths, model_name, n_samples=100, noise_sigma=0.2, tile_size=128, batch_size=16
):
    return LESBenchmarkDataset(
        filepaths=filepaths,
        model_name=model_name,
        n_samples=n_samples,
        noise_sigma=noise_sigma,
        tile_size=tile_size,
        batch_size=batch_size,
    )


def create_training_benchmark_pipeline(
    filepaths,
    model_name,
    n_samples=100,
    train_val_split=0.9,
    tile_size=128,
    batch_size=16,
    seed=42,
    noise_sigma=0.2,
):
    """
    Returns `[train, val]` datasets, a random split of the batches
    """
    ds = create_benchmarking_pipeline(
        filepaths=filepaths,
        model_name=model_name,
        tile_size=tile_size,
        batch_size=batch_size,
        n_samples=n_samples,
        noise_sigma=noise_sigma,
    )
    weights = dict(train=train_val_split, val=1.0 - train_val_split)
    return [
        RandomSplitDataset(
            ds, weights=weights, seed=seed, total_length=n_samples, target=target
        )
        for target in weights
    ]
