"""Loading the query encoder, on PyTorch or ONNX Runtime.

Both kinds offer the `encode()` call and `device` attribute the app uses, so the
rest of the code does not care which one it has.
"""

import logging
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

BACKENDS = ("torch", "onnx")
# The model's own limit; a different one would change the vectors of long texts.
MAX_TOKENS = 256
# O4 is the fp16 graph, which only pays off on a GPU.
DEFAULT_ONNX_FILES = {"cuda": "model_O4.onnx", "cpu": "model_O3.onnx"}


def resolve_device(device: str) -> str:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "DEVICE=cuda but torch.cuda.is_available() is False — "
            "check your CUDA build of torch, or set DEVICE=cpu in .env"
        )
    return device


def load_encoder(
    model_name: str, backend: str, device: str, fp16: bool, onnx_file: str = ""
):
    if backend not in BACKENDS:
        raise RuntimeError(f"ENCODER_BACKEND must be one of {list(BACKENDS)}")
    device = resolve_device(device)
    if backend == "onnx":
        kind = "cuda" if device.startswith("cuda") else "cpu"
        onnx_file = onnx_file or DEFAULT_ONNX_FILES[kind]
        encoder = OnnxEncoder(model_name, onnx_file, device, torch.get_num_threads())
        log.info(f"Encoder backend=onnx device={device} file={onnx_file}")
        return encoder

    model = SentenceTransformer(model_name, device=device)
    if fp16:
        if device.startswith("cuda"):
            model.half()
        else:
            log.warning("USE_FP16 ignored: fp16 only applies when DEVICE=cuda")
            fp16 = False
    log.info(f"Encoder backend=torch device={device} fp16={fp16}")
    return model


class OnnxEncoder:
    """Runs an exported ONNX graph of a mean-pooled sentence-transformers model."""

    def __init__(self, model_name: str, onnx_file: str, device: str, threads: int):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "ENCODER_BACKEND=onnx needs ONNX Runtime: uv sync --locked --extra onnx"
            ) from e
        from transformers import AutoTokenizer

        if os.path.isdir(model_name):
            source = model_name
            path = os.path.join(model_name, "onnx", onnx_file)
        else:
            from huggingface_hub import hf_hub_download

            source = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
            path = hf_hub_download(source, f"onnx/{onnx_file}")

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(source)

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        providers: list = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            # Picks up the CUDA libraries installed alongside torch.
            ort.preload_dlls()
            providers.insert(
                0,
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": int(device.partition(":")[2] or 0),
                        # Several workers share one GPU, so take only what is needed.
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                ),
            )
        self.session = ort.InferenceSession(path, options, providers=providers)
        # ONNX Runtime falls back to the CPU with only a warning when CUDA fails.
        if device.startswith("cuda") and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(
                "ONNX Runtime could not use CUDA; see its warnings above, or set DEVICE=cpu"
            )
        self._inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], **_) -> np.ndarray:
        """(n, dim) normalised float32. Extra SentenceTransformer options are ignored."""
        tokens = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="np",
        )
        feed = {k: v.astype("int64") for k, v in tokens.items() if k in self._inputs}
        hidden = self.session.run(None, feed)[0].astype("float32")
        mask = tokens["attention_mask"][:, :, None].astype("float32")
        pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.clip(norms, 1e-12, None)
