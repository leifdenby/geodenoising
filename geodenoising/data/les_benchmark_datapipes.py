"""
The original LES benchmark pipeline built from `torchdata.datapipes`.

Kept unchanged only as the reference for the equivalence test against the
`torch.utils.data` port in `les_benchmark.py`
(`tests/test_les_benchmark_equivalence.py`). Current torchdata (>= 0.10) no
longer has datapipes, so this module goes when torch is upgraded.
"""
import numpy as np
import torch
import xarray as xr
from torchdata.datapipes.iter import IterableWrapper

from . import datapipes  # noqa, provide functional datapipe operations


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


def aggregate_mean(stream):
    # I'm sure there are better ways of doing this, but how?
    return xr.concat([item.file_obj for item in stream], dim="sample").mean()


def aggregate_std(stream):
    return xr.concat([item.file_obj for item in stream], dim="sample").std()


def create_benchmarking_pipeline(
    filepaths, model_name, n_samples=100, noise_sigma=0.2, tile_size=128, batch_size=16
):
    dp_src = IterableWrapper(filepaths).open_xarray_dataarray()

    dp_src_x, dp_src_y = dp_src.fork(num_instances=2)

    mean_global = next(iter(dp_src.zip().map(aggregate_mean))).item()
    std_global = next(iter(dp_src.zip().map(aggregate_std))).item()

    dp_chipped_input_x = dp_src_x.slice_with_xbatcher(
        input_dims=dict(xt=tile_size, yt=1, zt=tile_size)
    )
    dp_chipped_input_y = dp_src_y.slice_with_xbatcher(
        input_dims=dict(yt=tile_size, xt=1, zt=tile_size)
    )
    dp_chipped_input = dp_chipped_input_x.mux(dp_chipped_input_y).shuffle()

    # for models trained on pairs the streams are ordered (input, target),
    # matching `x, y = batch` in the models' training step
    if model_name == "n2c":
        dp_clean, dp_noisy = dp_chipped_input.fork(num_instances=2)
        dp_noisy = dp_noisy.xr_add_noise(sigma=noise_sigma)
        dps = [dp_noisy, dp_clean]
    elif model_name == "n2n":
        dp_noisy1, dp_noisy2 = dp_chipped_input.fork(num_instances=2)
        dp_noisy1 = dp_noisy1.xr_add_noise(sigma=noise_sigma)
        dp_noisy2 = dp_noisy2.xr_add_noise(sigma=noise_sigma)
        dps = [dp_noisy1, dp_noisy2]
    elif model_name == "ssdn":
        dp_noisy = dp_chipped_input.xr_add_noise(sigma=noise_sigma)
        dps = [dp_noisy]
    else:
        raise NotImplementedError(model_name)

    for i, _ in enumerate(dps):
        dps[i] = (
            dps[i]
            .normalize_xr(std=std_global, mean=mean_global)
            .batch(batch_size=batch_size)
            .map(xr_collate_fn)
        )

    if len(dps) > 1:
        dp = dps[0].zip(*dps[1:])
    else:
        dp = dps[0]

    return dp.header(n_samples)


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
    dp = create_benchmarking_pipeline(
        filepaths=filepaths,
        model_name=model_name,
        tile_size=tile_size,
        batch_size=batch_size,
        n_samples=n_samples,
        noise_sigma=noise_sigma,
    )
    return dp.random_split(
        weights=dict(train=train_val_split, val=1.0 - train_val_split),
        seed=seed,
        total_length=n_samples,
    )
