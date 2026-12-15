"""Export a fine-tuned run to ONNX, quantise it to int8, and bundle it for serving.

    python -m complaintrouter.export_onnx --run runs/modernbert --out models/router

Needs <run>/final (from complaintrouter.train) and <run>/metrics.json (from
complaintrouter.evaluate, which holds the temperature and routing threshold).
The output folder is all the server needs:
    model.onnx            int8 model (the fp32 one is kept as model_fp32.onnx unless --drop-fp32)
    tokenizer.json        fast tokenizer, used without transformers/torch
    router_config.json    labels, max length, temperature, threshold
    export_report.json    fp32-vs-torch and int8-vs-fp32 checks on validation complaints
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from complaintrouter.labels import DISPLAY_NAMES, LABELS


def export(run: Path, out: Path, opset: int = 17) -> Path:
    final = run / "final"
    tok = AutoTokenizer.from_pretrained(final)
    # Eager attention exports to plain ONNX ops on every model type.
    model = AutoModelForSequenceClassification.from_pretrained(final, attn_implementation="eager").eval()
    enc = tok(["example complaint about my credit card", "a second, longer example complaint text"],
              padding=True, return_tensors="pt")
    out.mkdir(parents=True, exist_ok=True)
    fp32 = out / "model_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model, (enc["input_ids"], enc["attention_mask"]), str(fp32),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                          "logits": {0: "batch"}},
            opset_version=opset, do_constant_folding=True, dynamo=False,
        )
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    return fp32


def quantize(fp32: Path, int8: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)


def write_config(run: Path, out: Path) -> dict:
    tok = AutoTokenizer.from_pretrained(run / "final")
    metrics_path = run / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(f"{metrics_path} missing: run `python -m complaintrouter.evaluate {run}` first")
    metrics = json.loads(metrics_path.read_text())
    train_cfg = json.loads((run / "final" / "router_train.json").read_text())
    cfg = {
        "labels": LABELS,
        "display_names": DISPLAY_NAMES,
        "max_length": train_cfg["max_length"],
        "base_model": train_cfg["base_model"],
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "temperature": metrics["temperature"],
        "threshold": metrics["threshold"],
        "target_precision": metrics["target_precision"],
        "source_run": str(run),
    }
    (out / "router_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def check(run: Path, out: Path, data: Path, n: int) -> dict:
    """Compare ONNX fp32 to torch, and int8 to fp32, on n validation complaints."""
    from complaintrouter.inference import ComplaintRouter
    from complaintrouter.io import load_split

    df = load_split(data, "val", limit=n)
    texts, labels = df["text"].tolist(), df["label_id"].to_numpy()
    r32 = ComplaintRouter(out, model_file="model_fp32.onnx")
    r8 = ComplaintRouter(out, model_file="model.onnx")
    l32, l8 = r32.logits(texts), r8.logits(texts)

    tok = AutoTokenizer.from_pretrained(run / "final")
    model = AutoModelForSequenceClassification.from_pretrained(run / "final").eval()
    lt = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], truncation=True, max_length=r32.max_length, padding=True, return_tensors="pt")
            lt.append(model(**enc).logits.float().numpy())
    lt = np.concatenate(lt)
    report = {
        "n": len(texts),
        "fp32_vs_torch_max_abs_diff": float(np.abs(l32 - lt).max()),
        "fp32_vs_torch_argmax_agreement": float((l32.argmax(1) == lt.argmax(1)).mean()),
        "int8_vs_fp32_argmax_agreement": float((l8.argmax(1) == l32.argmax(1)).mean()),
        "accuracy_torch": float((lt.argmax(1) == labels).mean()),
        "accuracy_fp32": float((l32.argmax(1) == labels).mean()),
        "accuracy_int8": float((l8.argmax(1) == labels).mean()),
        "size_mb_fp32": (out / "model_fp32.onnx").stat().st_size / 1e6,
        "size_mb_int8": (out / "model.onnx").stat().st_size / 1e6,
    }
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("models/router"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--check-n", type=int, default=1000, help="validation complaints to check (0 = skip)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--drop-fp32", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = write_config(args.run, args.out)
    fp32 = export(args.run, args.out, args.opset)
    quantize(fp32, args.out / "model.onnx")
    print(f"exported {cfg['base_model']} -> {args.out} (T={cfg['temperature']:.3f}, threshold={cfg['threshold']:.3f})")
    if args.check_n:
        print(json.dumps(check(args.run, args.out, args.data, args.check_n), indent=2))
    if args.drop_fp32:
        fp32.unlink()
    shutil.copy(args.run / "metrics.json", args.out / "metrics.json")


if __name__ == "__main__":
    main()
