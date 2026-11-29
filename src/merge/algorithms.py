"""
Merge algorithm implementations for LoRA Power-Merger.

Contains all merge algorithm functions that operate on LoRA tensors:
- Task arithmetic methods (TIES, DARE, DELLA, etc.)
- Spherical interpolation methods (SLERP, NuSLERP, Karcher)
- Specialized methods (SCE, NearSwap)
- Linear merge

Each function follows the same signature expected by mergekit.
"""

import logging
from typing import Dict, Optional, Any

import torch
from mergekit.architecture import WeightInfo
from mergekit.common import ModelReference, ModelPath, ImmutableMap
from mergekit.io.tasks import GatherTensors
from mergekit.merge_methods import merge_tensors

from .utils import apply_weights_to_tensors, create_map, create_tensor_param
from .gta import sce_delta_merge, karcher_delta_merge, gta_merge


def _weights_of(tensor_parameters: ImmutableMap[ModelReference, Any], refs) -> list:
    """Веса входа из per-tensor параметров, которые строит process_key."""
    return [float(tensor_parameters[ref]["weight"]) for ref in refs]


def generalized_task_arithmetic_merge(
    tensors: Dict[ModelReference, torch.Tensor],
    gather_tensors: GatherTensors,
    weight_info: WeightInfo,
    tensor_parameters: Optional[ImmutableMap[ModelReference, Any]] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Merge LoRA tensors using Generalized Task Arithmetic (GTA) methods.

    Supports: TIES, DARE, DELLA, Breadcrumbs, Task Arithmetic variants.

    Args:
        tensors: Dictionary mapping model references to tensors
        gather_tensors: Mergekit GatherTensors object
        weight_info: Weight metadata
        tensor_parameters: Per-tensor parameters (weight, density, etc.)
        method_args: Method-specific arguments including:
            - mode: GTA mode (dare, ties, della, breadcrumbs, task_arithmetic)
            - sign_consensus_algorithm: Whether to use TIES consensus
            - int8_mask: Use int8 masking
            - normalize: Normalize weights
            - lambda_: Output scaling factor
            - rescale_norm: Norm rescaling strategy

    Returns:
        Merged tensor

    Считается нативно на дельтах (gta.gta_merge), без задачных классов mergekit:
    в mergekit 0.1.5 их больше нет, а gta.py повторяет ту же математику и не
    материализует [N, out, in].
    """
    method_args = method_args or {}

    refs = list(tensors.keys())
    deltas = [tensors[ref] for ref in refs]
    weights = torch.tensor(_weights_of(tensor_parameters, refs),
                           dtype=deltas[0].dtype, device=deltas[0].device)

    merged = gta_merge(
        deltas,
        weights,
        mode=method_args['mode'],
        normalize=method_args.get('normalize', False),
        density=method_args.get('density', 1.0),
        epsilon=method_args.get('epsilon', 0.0),
        gamma=method_args.get('gamma', 0.0),
        sign_consensus_algorithm=method_args.get('sign_consensus_algorithm', False),
        rescale_norm=method_args.get('rescale_norm', 'default'),
    )

    return merged * method_args.get('lambda_', 1.0)


def linear_merge(
    tensors: Dict[ModelReference, torch.Tensor],
    gather_tensors: GatherTensors,
    weight_info: WeightInfo,
    tensor_parameters: Optional[ImmutableMap[ModelReference, Any]] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Merge LoRA tensors using simple weighted linear combination.

    Args:
        tensors: Dictionary mapping model references to tensors
        gather_tensors: Mergekit GatherTensors object
        weight_info: Weight metadata
        tensor_parameters: Per-tensor parameters (weights)
        method_args: Method-specific arguments including:
            - normalize: Whether to normalize weights

    Returns:
        Merged tensor (weighted sum)
    """
    method_args = method_args or {}

    refs = list(tensors.keys())

    return merge_tensors(
        [tensors[ref] for ref in refs],
        "linear",
        parameters={
            "weight": _weights_of(tensor_parameters, refs),
            "normalize": method_args.get('normalize', False),
        },
    )


def sce_merge(
    tensors: Dict[ModelReference, torch.Tensor],
    gather_tensors: GatherTensors,
    weight_info: WeightInfo,
    tensor_parameters: Optional[ImmutableMap[ModelReference, Any]] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Merge LoRA tensors using SCE (Selective Channel Enhancement) method.

    Args:
        tensors: Dictionary mapping model references to tensors
        gather_tensors: Mergekit GatherTensors object
        weight_info: Weight metadata
        tensor_parameters: Per-tensor parameters (weights)
        method_args: Method-specific arguments including:
            - int8_mask: Use int8 masking
            - select_topk: Top-k selection ratio
            - lambda_: Output scaling factor

    Returns:
        Merged tensor

    Raises:
        RuntimeError: If output shape doesn't match input shape
    """
    method_args = method_args or {}

    first_tensor = next(iter(tensors.values()))
    input_shape = first_tensor.shape

    # Apply weights and collect into list
    weighted_tensors = []
    for ref in tensors.keys():
        weight = tensor_parameters[ref]["weight"]
        weighted_tensors.append(weight * tensors[ref])

    select_topk = method_args.get('select_topk', 1.0)

    logging.debug(
        f"SCE merge for {weight_info.name}: input shape = {input_shape}, "
        f"num_tensors = {len(weighted_tensors)}"
    )

    # select_topk=0 means retain no elements, so the result is the zero base tensor.
    # mergekit's sce_mask has a shape bug when density<=0 (returns tvs-shaped zeros
    # instead of single-tensor-shaped zeros), causing a cascade of wrong shapes.
    if select_topk <= 0:
        return torch.zeros_like(first_tensor)

    # Считается нативно (gta.sce_delta_merge) на нулевом базовом тензоре, как
    # mergekit's sce_merge: в mergekit 0.1.5 верхнеуровневый sce_merge принимает
    # TensorGroup-батчи, а не список тензоров. int8_mask принимается для
    # совместимости настроек и не меняет результат.
    try:
        # normalize=True -- нормированное среднее mergekit, а не сумма (см. gta.sce_delta_merge)
        result = sce_delta_merge(weighted_tensors, select_topk=select_topk, normalize=True)
    except Exception as e:
        logging.error(f"SCE merge failed for {weight_info.name}: {e}")
        raise

    # Apply lambda scaling
    result = result * method_args.get('lambda_', 1.0)

    # Verify output shape
    if result.shape != input_shape:
        error_msg = (
            f"SCE merge produced wrong output shape for {weight_info.name}: "
            f"expected {input_shape}, got {result.shape}"
        )
        logging.error(error_msg)
        raise RuntimeError(error_msg)

    return result


def sce_merge_deltas(
    deltas: list,
    weights: torch.Tensor,
    select_topk: float = 0.1,
    int8_mask: bool = False,
    normalize: bool = False,
) -> torch.Tensor:
    """
    Delta-space SCE merge.

    Runs mergekit's SCE directly on the full per-LoRA deltas (out x in), the same
    way the GTA family is merged in delta space, instead of merging the up/down
    factors separately. Merging the factors independently injects meaningless
    up_i @ down_j cross-terms and produces a near-noise result for SCE; operating
    on the reconstructed deltas fixes that.

    Args:
        deltas: List of dense LoRA delta tensors (all the same shape).
        weights: Per-LoRA strength weights (1-D tensor, aligned with `deltas`).
        select_topk: Fraction of highest-variance elements to retain.
        int8_mask: Use int8 masking inside mergekit's SCE.

    Args:
        normalize: False (default) -> additive SUM of the sign-agreeing selected
            contributions (strengths act as gains, full stacked magnitude). True ->
            mergekit's normalized weighted AVERAGE (strengths act as ratios; a
            blend). See :func:`sce_delta_merge`.

    Returns:
        Merged dense delta (to be refactored back into a LoRA via
        `merged_delta_to_lora`).

    Uses a streaming implementation (:func:`sce_delta_merge`) that never stacks the
    deltas into an ``[N, out, in]`` tensor, so peak VRAM stays bounded on large
    FLUX layers (the naive mergekit stack OOMs an 8 GB card). ``int8_mask`` is
    accepted for API parity but does not change the result and is ignored.
    """
    if not deltas:
        raise ValueError("sce_merge_deltas requires at least one delta")

    # Bake the per-LoRA strength into each delta (the task vectors SCE operates on).
    weighted = [float(w) * d for w, d in zip(weights.tolist(), deltas)]

    # A single contributing LoRA has zero cross-tensor variance, so SCE's
    # variance mask would zero the whole delta (no impact). Fall back to the
    # single weighted delta in that case.
    if len(weighted) == 1:
        return weighted[0]

    # select_topk<=0 retains no elements -> zero delta.
    if select_topk <= 0:
        return torch.zeros_like(deltas[0])

    return sce_delta_merge(weighted, select_topk=select_topk, normalize=normalize)


INTERP_MODES = ("slerp", "nuslerp", "karcher", "nearswap")


def interp_delta_merge(
    method,
    deltas: list,
    weights: torch.Tensor,
    method_args: Dict[str, Any],
    key: str = "merge",
    *,
    normalize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if not deltas:
        raise ValueError("interp_delta_merge requires at least one delta")

    mag = weights.abs().to(torch.float32)
    strength_scale = float(mag.sum()) if not normalize else float(mag.mean())

    if len(deltas) == 1:
        return deltas[0] * strength_scale

    tensor_map, weight_map = {}, {}
    weight_info = WeightInfo(name=f"{key}.merge")
    for i, d in enumerate(deltas):
        ref = ModelReference(model=ModelPath(path=f"{key}.{i}"))
        tensor_map[ref] = d
        weight_map[ref] = torch.tensor(1.0)
    gather = GatherTensors(weight_info=create_map(key, tensor_map, dtype))
    params = ImmutableMap(
        {r: ImmutableMap(create_tensor_param(weight_map[r], method_args))
         for r in tensor_map})
    blend = method(tensor_map, gather, weight_info, params, method_args)
    return blend * strength_scale


def karcher_merge(
    tensors: Dict[ModelReference, torch.Tensor],
    gather_tensors: GatherTensors,
    weight_info: WeightInfo,
    tensor_parameters: Optional[ImmutableMap[ModelReference, Any]] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Merge LoRA tensors using Karcher mean (Riemannian center of mass).

    Computes the geometric median of tensors on a Riemannian manifold.

    Args:
        tensors: Dictionary mapping model references to tensors
        gather_tensors: Mergekit GatherTensors object
        weight_info: Weight metadata
        tensor_parameters: Per-tensor parameters (weights)
        method_args: Method-specific arguments including:
            - max_iter: Maximum iterations for convergence
            - tol: Convergence tolerance
            - lambda_: Output scaling factor

    Returns:
        Merged tensor (Karcher mean scaled by lambda)
    """
    method_args = method_args or {}

    # Memory-frugal delta-space Karcher (see gta.karcher_delta_merge). The stock
    # mergekit path makes ~3N full-tensor copies and OOMs large FLUX layers; this
    # consumes the delta list in place instead. Karcher uses equal weights
    # internally, so per-LoRA strength (applied as a magnitude post-scale in
    # interp_delta_merge) does not enter here.
    deltas = list(tensors.values())
    out = karcher_delta_merge(
        deltas,
        max_iter=method_args.get("max_iter", 10),
        tol=method_args.get("tol", 1e-5),
    )
    return out * method_args.get('lambda_', 1.0)


def slerp_merge(
    tensors: Dict[ModelReference, torch.Tensor],
    gather_tensors: GatherTensors,
    weight_info: WeightInfo,
    tensor_parameters: Optional[ImmutableMap[ModelReference, Any]] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Merge LoRA tensors using SLERP (Spherical Linear Interpolation).

    Interpolates between exactly two models along a great circle.

    Args:
        tensors: Dictionary mapping model references to tensors (must have 2 entries)
        gather_tensors: Mergekit GatherTensors object
        weight_info: Weight metadata
        tensor_parameters: Per-tensor parameters (weights)
        method_args: Method-specific arguments including:
            - t: Interpolation parameter (0.0 to 1.0)
            - lambda_: Output scaling factor

    Returns:
        Merged tensor (SLERP interpolation scaled by lambda)
    """
    method_args = method_args or {}

    # Apply weights to tensors before interpolation
    weighted_tensors = apply_weights_to_tensors(tensors, tensor_parameters)

    # mergekit 0.1.5: slerp -- базовый тензор плюс ровно один вход, t задаёт долю
    # второго; старый SlerpTask брал базой первый вход, здесь то же самое.
    result = merge_tensors(
        list(weighted_tensors.values()),
        "slerp",
        parameters={"t": method_args.get('t', 0.5)},
        base_index=0,
    )

    return result * method_args.get('lambda_', 1.0)


def nuslerp_merge(
    tensors: Dict[ModelReference, torch.Tensor],
    gather_tensors: GatherTensors,
    weight_info: WeightInfo,
    tensor_parameters: Optional[ImmutableMap[ModelReference, Any]] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Merge LoRA tensors using NuSLERP (N-dimensional SLERP).

    Extended SLERP for more than two models with optional row-wise or flatten modes.

    Args:
        tensors: Dictionary mapping model references to tensors
        gather_tensors: Mergekit GatherTensors object
        weight_info: Weight metadata
        tensor_parameters: Per-tensor parameters (weights)
        method_args: Method-specific arguments including:
            - nuslerp_row_wise: Apply SLERP row-wise
            - nuslerp_flatten: Flatten tensors before SLERP
            - lambda_: Output scaling factor

    Returns:
        Merged tensor (NuSLERP result scaled by lambda)
    """
    method_args = method_args or {}

    refs = list(tensors.keys())
    # Ensure all tensors are contiguous (required for .view() operations)
    values = [tensors[ref].contiguous() for ref in refs]

    # mergekit 0.1.5 сделал NuSLERP парным: контракт max_non_base=2, t берётся из
    # весов как w1/(w0+w1). N-входового варианта в текущем mergekit нет.
    if len(values) != 2:
        raise ValueError(
            f"NuSLERP смешивает ровно два LoRA (в mergekit 0.1.5 это парный метод), получено {len(values)}. "
            "Для большего числа используйте SLERP попарно, Linear или Task Arithmetic."
        )

    result = merge_tensors(
        values,
        "nuslerp",
        parameters={
            "weight": _weights_of(tensor_parameters, refs),
            "nuslerp_row_wise": method_args.get('nuslerp_row_wise', False),
            "nuslerp_flatten": method_args.get('nuslerp_flatten', False),
        },
    )

    return result * method_args.get('lambda_', 1.0)


def nearswap_merge(
    tensors: Dict[ModelReference, torch.Tensor],
    gather_tensors: GatherTensors,
    weight_info: WeightInfo,
    tensor_parameters: Optional[ImmutableMap[ModelReference, Any]] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Merge LoRA tensors using NearSwap method.

    Swaps tensor values based on similarity threshold. Works with exactly two models.

    Args:
        tensors: Dictionary mapping model references to tensors (must have 2 entries)
        gather_tensors: Mergekit GatherTensors object
        weight_info: Weight metadata
        tensor_parameters: Per-tensor parameters (weights)
        method_args: Method-specific arguments including:
            - similarity_threshold: Threshold for swapping (default 0.001)
            - lambda_: Output scaling factor

    Returns:
        Merged tensor (NearSwap result scaled by lambda)

    Raises:
        RuntimeError: If not exactly two models are provided
    """
    method_args = method_args or {}

    # Apply weights to tensors
    weighted_tensors = apply_weights_to_tensors(tensors, tensor_parameters)

    # Ensure exactly two models
    if len(weighted_tensors) != 2:
        raise RuntimeError("NearSwap merge expects exactly two models")

    # mergekit 0.1.5: nearswap -- базовый тензор и один вход, t = порог сходства
    result = merge_tensors(
        list(weighted_tensors.values()),
        "nearswap",
        parameters={"t": method_args.get('similarity_threshold', 0.001)},
        base_index=0,
    )

    return result * method_args.get('lambda_', 1.0)


# ============================================================================
# Algorithm Registry
# ============================================================================

MERGE_ALGORITHMS = {
    "linear": linear_merge,
    "generalized_task_arithmetic": generalized_task_arithmetic_merge,
    "sce": sce_merge,
    "karcher": karcher_merge,
    "slerp": slerp_merge,
    "nuslerp": nuslerp_merge,
    "nearswap": nearswap_merge,
}


def get_merge_algorithm(name: str):
    """
    Get merge algorithm function by name.

    Args:
        name: Algorithm name

    Returns:
        Merge algorithm function

    Raises:
        ValueError: If algorithm name is unknown
    """
    algorithm = MERGE_ALGORITHMS.get(name)
    if not algorithm:
        raise ValueError(
            f"Unknown merge algorithm: {name}. "
            f"Available: {', '.join(MERGE_ALGORITHMS.keys())}"
        )
    return algorithm
