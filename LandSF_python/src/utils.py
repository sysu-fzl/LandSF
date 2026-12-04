import torch
import torch.distributed as dist
import numpy as np
from typing import Union, List
import os


def broadcast_scalar_int(scalar: Union[int, None], device: torch.device, src: int = 0) -> int:
    assert dist.is_initialized(), "need to call dist.init_process_group() before broadcasting"

    np_scalar = np.array([scalar], dtype=np.int32) if dist.get_rank() == src else np.array([0], dtype=np.int32)
    tensor = torch.from_numpy(np_scalar).to(dtype=torch.int32, device=device)
    dist.broadcast(tensor, src=src)
    scalar = tensor.cpu().numpy()[0]

    return scalar


def broadcast_array_int(arr: Union[np.ndarray, List[int], None], device: torch.device, src: int = 0) -> np.ndarray:
    assert dist.is_initialized(), "need to call dist.init_process_group() before broadcasting"

    arr_len = len(arr) if (dist.get_rank() == src) else 0
    arr_len = broadcast_scalar_int(arr_len, device=device, src=src)

    np_arr = np.array(arr, dtype=np.int32) if dist.get_rank() == src else np.zeros(arr_len, dtype=np.int32)
    tensor = torch.from_numpy(np_arr).to(dtype=torch.int32, device=device)
    dist.broadcast(tensor, src=src)
    arr = tensor.cpu().numpy()

    return arr


def broadcast_numpy_bool(arr: Union[np.ndarray, None], device: torch.device, src: int = 0) -> np.ndarray:
    rank = dist.get_rank()

    shape = arr.shape if rank == src else None
    shape_arr = broadcast_array_int(shape, device=device, src=src)
    shape = tuple(int(x) for x in shape_arr)

    arr_tensor = torch.from_numpy(arr.astype(np.int8)).to(device=device) if rank == src else torch.empty(shape, dtype=torch.int8, device=device)
    dist.broadcast(arr_tensor, src=src)
    arr = arr_tensor.cpu().numpy().astype(bool)

    return arr


def broadcast_numpy_int(arr: Union[np.ndarray, None], device: torch.device, src: int = 0) -> np.ndarray:
    rank = dist.get_rank()

    shape = arr.shape if rank == src else None
    shape_arr = broadcast_array_int(shape, device=device, src=src)
    shape = tuple(int(x) for x in shape_arr)

    arr_tensor = torch.from_numpy(arr).to(device=device) if rank == src else torch.empty(shape, dtype=torch.int32, device=device)
    dist.broadcast(arr_tensor, src=src)
    arr = arr_tensor.cpu().numpy()

    return arr


def broadcast_numpy_float(arr: Union[np.ndarray, None], device: torch.device, src: int = 0) -> np.ndarray:
    rank = dist.get_rank()

    shape = arr.shape if rank == src else None
    shape_arr = broadcast_array_int(shape, device=device, src=src)
    shape = tuple(int(x) for x in shape_arr)

    arr_tensor = torch.from_numpy(arr.astype(np.float64)).to(device=device) if rank == src else torch.empty(shape, dtype=torch.float64, device=device)
    dist.broadcast(arr_tensor, src=src)
    arr = arr_tensor.cpu().numpy()

    return arr
