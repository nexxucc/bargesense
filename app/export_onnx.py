"""Export artifacts/bargesense.pt to one ONNX file (log-mel front end included) for the web demo.

Usage: PYTHONPATH=src uv run --no-sync --with onnx --with onnxruntime --with onnxscript \
       python app/export_onnx.py [checkpoint] [out_dir]
"""

import json
import sys
from pathlib import Path

import torch

from bargesense.features import log_mel
from bargesense.model import build_model

ckpt_path = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/bargesense.pt")
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "site/model")
out_dir.mkdir(parents=True, exist_ok=True)

ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
cfg = ck["config"]
model = build_model(cfg)
model.load_state_dict(ck["state_dict"])
model.eval()


class Full(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, wave):  # [1, samples] float32, 8 kHz
        return torch.sigmoid(self.m(log_mel(wave, cfg)[:, None]))


full = Full().eval()
n = 8000 * int(ck["window_ms"]) // 1000
x = torch.randn(1, n) * 0.05
with torch.no_grad():
    ref = full(x).item()

import onnx
import onnxruntime as ort

tmp = out_dir / "_tmp.onnx"
torch.onnx.export(
    full, (x,), str(tmp), input_names=["wave"], output_names=["p_interrupt"],
    opset_version=18, dynamo=True,
)
target = out_dir / "bargesense.onnx"
onnx.save(onnx.load(str(tmp), load_external_data=True), str(target), save_as_external_data=False)
for f in out_dir.glob("_tmp*"):
    f.unlink()
p = ort.InferenceSession(str(target)).run(None, {"wave": x.numpy()})[0].item()
(out_dir / "meta.json").write_text(
    json.dumps({"threshold": float(ck["threshold"]), "window_ms": int(ck["window_ms"])}) + "\n"
)
print("torch", ref, "onnx", p, "diff", abs(ref - p), "n", n, "bytes", target.stat().st_size)
