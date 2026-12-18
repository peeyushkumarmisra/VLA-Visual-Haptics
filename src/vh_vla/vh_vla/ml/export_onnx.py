"""
export_onnx.py
What:  Exports trained RT1Lite checkpoints to FP32 and CUDA FP16 ONNX graphs using params.yaml
       tensor shapes, opset version and parity tolerance, then benchmarks p50/p95 latency.
Core:  create_ort_session, Fp16GraphWrapper, export_onnx_graph, audit_and_benchmark
Shell: main (CLI parsing, params.yaml loading, model loading and ONNX file generation)
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from vh_vla.core.contracts import MlSpec, SystemConfig, invariant
from vh_vla.ml.train import load_trained_run

LOGGER = logging.getLogger(__name__)
DEFAULT_INTRA_THREADS = 2
INTER_OP_THREADS = 1
DEFAULT_AUDIT_TRIALS = 30
AUDIT_WARMUP_TRIALS = 5
AUDIT_RNG_SEED = 42
SEC_TO_MS = 1.0e3
PCT_P50 = 50
PCT_P95 = 95


def _default_params_yaml() -> Path:
    """
    Purpose:    Resolves the default params.yaml path from repository root or installed vh_vla.
    Input:      None.
    Output:     Path to params.yaml.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    Returns a fallback path if params.yaml is absent before CLI validation.
    """
    for parent in Path(__file__).resolve().parents:
        for candidate in (parent / "params.yaml", parent / "config" / "params.yaml"):
            if candidate.is_file():
                return candidate
    return Path("params.yaml")


def create_ort_session(
    onnx_path: Path, providers: list[str] | None = None, intra_threads: int = DEFAULT_INTRA_THREADS
) -> ort.InferenceSession:
    """
    Purpose:    Creates a bounded-thread ONNX Runtime session preferring CUDA when available.
    Input:      onnx_path Path, optional provider priority list and intra_threads int.
    Output:     ort.InferenceSession.
    Complexity: O(model size) session initialization.
    Hazards:    Raises RuntimeError if onnx_path is unreadable or invalid.
    """
    wanted = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
    avail = ort.get_available_providers()
    active = [p for p in wanted if p in avail] or ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = INTER_OP_THREADS
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=active)


class Fp16GraphWrapper(nn.Module):
    """Accepts FP32 I/O tensors while running the internal RT1Lite network in FP16."""

    def __init__(self, fp32_model: nn.Module) -> None:
        """
        Purpose:    Deep-copies fp32_model, casts parameters to FP16 and switches to eval mode.
        Input:      fp32_model nn.Module.
        Output:     Initialized Fp16GraphWrapper.
        Complexity: O(model parameters) copy.
        Hazards:    None.
        """
        super().__init__()
        self.net = copy.deepcopy(fp32_model).half().eval()

    def forward(
        self, frames: torch.Tensor, states: torch.Tensor, prompt_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Purpose:    Casts FP32 inputs to FP16, runs forward pass and casts logits back to FP32.
        Input:      frames, states and prompt_embedding FP32 tensors.
        Output:     FP32 action logits tensor.
        Complexity: O(net forward).
        Hazards:    None.
        """
        return self.net(frames.half(), states.half(), prompt_embedding.half()).float()


def export_onnx_graph(module: nn.Module, out_path: Path, device: torch.device, ml: MlSpec) -> None:
    """
    Purpose:    Traces module with params.yaml tensor dimensions, exports to ONNX and validates
                graph structure with onnx.checker.check_model.
    Input:      module nn.Module, out_path Path, device torch.device and ml MlSpec.
    Output:     None (writes out_path ONNX protobuf).
    Complexity: O(model trace + serialization).
    Hazards:    Raises onnx.checker.ValidationError if the exported graph is malformed.
    """
    dummy_frames = torch.zeros(
        1, ml.num_frames, ml.image_channels, ml.image_size, ml.image_size, device=device
    )
    dummy_states = torch.zeros(1, ml.num_frames, ml.state_dim, device=device)
    dummy_prompt = torch.zeros(1, ml.embed_dim, device=device)
    torch.onnx.export(
        module,
        (dummy_frames, dummy_states, dummy_prompt),
        str(out_path),
        opset_version=ml.onnx_opset,
        input_names=["frames", "states", "prompt_embedding"],
        output_names=["logits"],
        do_constant_folding=True,
    )
    onnx.checker.check_model(str(out_path))


def audit_and_benchmark(
    torch_model: nn.Module,
    onnx_path: Path,
    device: torch.device,
    ml: MlSpec,
    num_trials: int = DEFAULT_AUDIT_TRIALS,
) -> None:
    """
    Purpose:    Verifies PyTorch-vs-ONNX numerical logit parity against ml.onnx_atol and reports
                argmax bin agreement plus p50/p95 inference latency in milliseconds.
    Input:      torch_model, onnx_path, device, ml MlSpec and num_trials int.
    Output:     None (prints parity and latency summary).
    Complexity: O(num_trials * forward).
    Hazards:    ContractViolationError if FP32 ONNX logit drift exceeds ml.onnx_atol.
    """
    sess = create_ort_session(onnx_path)
    rng = np.random.default_rng(AUDIT_RNG_SEED)
    max_diff = 0.0
    exact_bins = 0
    latencies_ms: list[float] = []

    for trial in range(num_trials):
        f_np = rng.standard_normal(
            (1, ml.num_frames, ml.image_channels, ml.image_size, ml.image_size)
        ).astype(np.float32)
        s_np = rng.standard_normal((1, ml.num_frames, ml.state_dim)).astype(np.float32)
        p_np = rng.standard_normal((1, ml.embed_dim)).astype(np.float32)

        with torch.no_grad():
            ref = (
                torch_model(
                    torch.from_numpy(f_np).to(device),
                    torch.from_numpy(s_np).to(device),
                    torch.from_numpy(p_np).to(device),
                )
                .cpu()
                .numpy()
            )

        t0 = time.perf_counter()
        out = sess.run(None, {"frames": f_np, "states": s_np, "prompt_embedding": p_np})[0]
        if trial >= AUDIT_WARMUP_TRIALS:
            latencies_ms.append((time.perf_counter() - t0) * SEC_TO_MS)

        max_diff = max(max_diff, float(np.max(np.abs(ref - out))))
        exact_bins += int(np.array_equal(ref.argmax(-1), out.argmax(-1)))

    p50 = float(np.percentile(latencies_ms, PCT_P50)) if latencies_ms else 0.0
    p95 = float(np.percentile(latencies_ms, PCT_P95)) if latencies_ms else 0.0
    LOGGER.info(
        "  [%s] provider=%s | max_diff=%.5f | bin_match=%d/%d | p50=%.1f ms | p95=%.1f ms",
        onnx_path.name,
        sess.get_providers()[0],
        max_diff,
        exact_bins,
        num_trials,
        p50,
        p95,
    )
    # CONTRACT
    if "fp32" in onnx_path.name:
        invariant(max_diff < ml.onnx_atol, f"FP32 ONNX logit drift too large: {max_diff}")


def main() -> None:
    """
    Purpose:    CLI entry point exporting best.pt in --run-dir to FP32 (and CUDA FP16 when GPU is
                present) ONNX graphs and benchmarking both.
    Input:      None (reads sys.argv).
    Output:     None.
    Complexity: O(export + audit_trials * forward).
    Hazards:    ContractViolationError if FP32 parity check fails.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--params", default=str(_default_params_yaml()))
    args = parser.parse_args()

    cfg = SystemConfig.from_yaml(Path(args.params))
    run_dir = Path(args.run_dir)
    cpu_dev = torch.device("cpu")
    model_cpu, _, _ = load_trained_run(run_dir, "best.pt", device="cpu")

    fp32_path = run_dir / "model_fp32.onnx"
    export_onnx_graph(model_cpu, fp32_path, cpu_dev, cfg.ml)
    audit_and_benchmark(model_cpu, fp32_path, cpu_dev, cfg.ml)

    if torch.cuda.is_available():
        cuda_dev = torch.device("cuda")
        model_cuda, _, _ = load_trained_run(run_dir, "best.pt", device="cuda")
        fp16_path = run_dir / "model_fp16.onnx"
        export_onnx_graph(Fp16GraphWrapper(model_cuda), fp16_path, cuda_dev, cfg.ml)
        audit_and_benchmark(model_cuda, fp16_path, cuda_dev, cfg.ml)


if __name__ == "__main__":
    main()
