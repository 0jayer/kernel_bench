from __future__ import annotations

import math
import torch
from kv_sched import _C

_SIMT_TASK_BYTES = 16  # sizeof(kv_sched::SimtTask)
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


def _validate_dtype(q_dtype: torch.dtype, k_dtype: torch.dtype | None = None,
                    v_dtype: torch.dtype | None = None) -> None:
    if q_dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"kv_sched supports float16 and bfloat16 only, got q_dtype={q_dtype}."
        )
    if k_dtype is not None and k_dtype != q_dtype:
        raise TypeError(f"kv_sched dtype mismatch: q={q_dtype}, k_cache={k_dtype}.")
    if v_dtype is not None and v_dtype != q_dtype:
        raise TypeError(f"kv_sched dtype mismatch: q={q_dtype}, v_cache={v_dtype}.")


def _copy_if_needed(src: torch.Tensor, dst: torch.Tensor | None,
                    device: torch.device) -> torch.Tensor:
    """Copy src into dst (if bound) unless src already aliases dst on device."""
    n = int(src.numel())
    if dst is None:
        return src.to(device=device, dtype=torch.int32, non_blocking=True)
    if n > int(dst.numel()):
        raise ValueError(
            f"Metadata tensor length ({n}) exceeds bound GPU buffer ({int(dst.numel())})."
        )
    same_storage = (
        src.device == dst.device
        and src.dtype == dst.dtype
        and src.data_ptr() == dst.data_ptr()
    )
    if not same_storage:
        dst[:n].copy_(src, non_blocking=True)
    return dst


class MergePathWorkspace:
    """Reusable CUDAGraph-safe device scratch buffers for Dev_MP_TC."""

    def __init__(self, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", dev_idx)
        self.tc_max_grid = int(_C.get_tc_max_grid(dev_idx))
        self.tasks = torch.empty(0, dtype=torch.uint8, device=self.device)
        self.slot_indptr = torch.empty(0, dtype=torch.int32, device=self.device)
        self.num_tasks = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.qo_indptr = torch.empty(0, dtype=torch.int32, device=self.device)
        self.tmp_v = torch.empty(0, dtype=torch.float16, device=self.device)
        self.tmp_s = torch.empty(0, dtype=torch.float32, device=self.device)

    def ensure(self, num_rows: int, num_qo_heads: int, num_kv_heads: int,
               head_dim: int, dtype: torch.dtype) -> None:
        _validate_dtype(dtype)
        ctas_per_head = max(1, self.tc_max_grid // num_kv_heads)
        max_tasks = num_rows + ctas_per_head + 16
        # 2D Merge-Path emits <= 2 * ctas_per_head split slots + safety margin
        max_slots = max(2 * ctas_per_head + 32, 256)

        if self.tasks.numel() < max_tasks * _SIMT_TASK_BYTES:
            self.tasks = torch.empty(
                max_tasks * _SIMT_TASK_BYTES, dtype=torch.uint8, device=self.device
            )
        if self.slot_indptr.numel() < num_rows + 1:
            self.slot_indptr = torch.empty(num_rows + 1, dtype=torch.int32, device=self.device)
        if self.qo_indptr.numel() < num_rows + 1:
            self.qo_indptr = torch.arange(num_rows + 1, dtype=torch.int32, device=self.device)
        tmp_v_elems = max_slots * num_qo_heads * head_dim
        if self.tmp_v.dtype != dtype or self.tmp_v.numel() < tmp_v_elems:
            self.tmp_v = torch.empty(tmp_v_elems, dtype=dtype, device=self.device)
        tmp_s_elems = max_slots * num_qo_heads
        if self.tmp_s.numel() < tmp_s_elems:
            self.tmp_s = torch.empty(tmp_s_elems, dtype=torch.float32, device=self.device)


_WORKSPACE_CACHE: dict[int, MergePathWorkspace] = {}


def _get_workspace(device: torch.device) -> MergePathWorkspace:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACE_CACHE.get(idx)
    if ws is None:
        ws = MergePathWorkspace(device)
        _WORKSPACE_CACHE[idx] = ws
    return ws


def paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    *,
    kv_layout: str = "HND",
    sm_scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: MergePathWorkspace | None = None,
) -> torch.Tensor:
    """Run Dev_MP_TC paged decode over FP16 or BF16 HND/NHD KV caches (CUDAGraph-safe)."""
    if kv_layout not in ("HND", "NHD"):
        raise ValueError(f"kv_layout must be 'HND' or 'NHD', got {kv_layout!r}")
    _validate_dtype(q.dtype, k_cache.dtype, v_cache.dtype)
    if out is not None and out.dtype != q.dtype:
        raise TypeError(f"kv_sched dtype mismatch: q={q.dtype}, out={out.dtype}.")

    is_nhd = kv_layout == "NHD"
    R, H_qo, D = q.shape
    page_size = int(k_cache.shape[1] if is_nhd else k_cache.shape[2])
    H_kv = int(k_cache.shape[2] if is_nhd else k_cache.shape[1])

    if out is None:
        out = torch.empty_like(q)
    ws = workspace if workspace is not None else _get_workspace(q.device)
    ws.ensure(R, H_qo, H_kv, D, q.dtype)

    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    _C.dev_mp_tc_decode_into(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len,
        ws.qo_indptr[:R + 1], out, ws.tasks, ws.slot_indptr, ws.num_tasks,
        ws.tmp_v, ws.tmp_s, page_size, is_nhd, scale,
    )
    return out


class MergePathDecodeWrapper:
    """Drop-in replacement for flashinfer.BatchDecodeWithPagedKVCacheWrapper.

    Supports both float16 and bfloat16 (HND or NHD) with zero CPU scheduling work
    in plan(); dynamic 2D Merge-Path planning runs on-device inside run().
    """

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        paged_kv_indptr_buffer: torch.Tensor | None = None,
        paged_kv_indices_buffer: torch.Tensor | None = None,
        paged_kv_last_page_len_buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        del kwargs
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout={kv_layout!r}")
        self.kv_layout = kv_layout
        self.use_cuda_graph = use_cuda_graph
        self.workspace = MergePathWorkspace(float_workspace_buffer.device)
        self._indptr_buf = paged_kv_indptr_buffer
        self._indices_buf = paged_kv_indices_buffer
        self._last_len_buf = paged_kv_last_page_len_buffer
        self._sm_scale: float | None = None
        self._page_size: int | None = None
        self._num_rows: int | None = None

    def plan(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        sm_scale: float | None = None,
        q_data_type: torch.dtype = torch.bfloat16,
        kv_data_type: torch.dtype = torch.bfloat16,
        **kwargs,
    ) -> None:
        del kwargs
        _validate_dtype(q_data_type, kv_data_type)
        self._num_rows = int(indptr.numel()) - 1
        self._page_size = int(page_size)
        self._sm_scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
        self.workspace.ensure(
            self._num_rows, int(num_qo_heads), int(num_kv_heads), int(head_dim), q_data_type
        )

        # Skip redundant copies when the caller already passed a view of the bound GPU buffer.
        self._indptr_buf = _copy_if_needed(indptr, self._indptr_buf, self.workspace.device)
        self._indices_buf = _copy_if_needed(indices, self._indices_buf, self.workspace.device)
        self._last_len_buf = _copy_if_needed(last_page_len, self._last_len_buf, self.workspace.device)

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor:
        if return_lse:
            raise NotImplementedError("MergePathDecodeWrapper currently supports return_lse=False.")
        if self._indptr_buf is None or self._indices_buf is None or self._last_len_buf is None:
            raise RuntimeError("MergePathDecodeWrapper.plan() must be called before run().")
        k_cache, v_cache = paged_kv_cache
        return paged_decode(
            q,
            k_cache,
            v_cache,
            self._indptr_buf,
            self._indices_buf,
            self._last_len_buf,
            kv_layout=self.kv_layout,
            sm_scale=self._sm_scale,
            out=out,
            workspace=self.workspace,
        )


__all__ = ["MergePathDecodeWrapper", "MergePathWorkspace", "SUPPORTED_DTYPES", "paged_decode"]