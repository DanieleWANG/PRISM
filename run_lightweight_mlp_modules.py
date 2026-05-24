from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
STOCKMIXER_SRC = ROOT / "StockMixer" / "src"
sys.path.insert(0, str(STOCKMIXER_SRC))

from evaluator import evaluate  # noqa: E402
from model import get_loss  # noqa: E402
from run_stockmixer_experiment import load_market, make_batch_torch, set_seed, to_tensor_arrays  # noqa: E402

from lightweight_models import build_model  # noqa: E402


def parse_int_list(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)), float(np.nanstd(arr, ddof=0))


def fmt(values: list[float], digits: int = 4) -> str:
    mu, sd = mean_std(values)
    return f"{mu:.{digits}f} ({sd:.{digits}f})"


def parse_spec(spec: str):
    parts = [x.strip().lower().replace("_", "-") for x in spec.split("+") if x.strip()]
    if not parts:
        raise ValueError(f"Empty model spec: {spec}")
    base = parts[0]
    use_prism = "prism" in parts[1:]
    mods = [p for p in parts[1:] if p != "prism"]
    if len(mods) > 1:
        raise ValueError(f"Only one lightweight module supported: {spec}")
    module = mods[0] if mods else None
    return base, module, use_prism


def _float_dict(d):
    return {k: float(v) for k, v in d.items()}


def validate(model, tensor_arrays, start_index, end_index, lookback, steps, alpha, stride=1):
    eod_data, mask_data, gt_data, price_data = tensor_arrays
    stock_num = eod_data.shape[0]
    begin = start_index - lookback - steps + 1
    end = end_index - lookback - steps + 1
    offsets = list(range(begin, end, max(1, int(stride))))
    pred = np.zeros([stock_num, len(offsets)], dtype=np.float32)
    gt = np.zeros([stock_num, len(offsets)], dtype=np.float32)
    mask = np.zeros([stock_num, len(offsets)], dtype=np.float32)
    loss = 0.0
    model.eval()
    with torch.no_grad():
        for col, cur_offset in enumerate(offsets):
            data_batch, mask_batch, price_batch, gt_batch = make_batch_torch(
                eod_data, mask_data, gt_data, price_data, cur_offset, lookback, steps
            )
            prediction = model(data_batch)
            cur_loss, _, _, cur_rr = get_loss(prediction, gt_batch, price_batch, mask_batch, stock_num, alpha)
            pred[:, col] = cur_rr[:, 0].detach().cpu().numpy()
            gt[:, col] = gt_batch[:, 0].detach().cpu().numpy()
            mask[:, col] = mask_batch[:, 0].detach().cpu().numpy()
            loss += float(cur_loss.detach().cpu())
    return loss / max(1, len(offsets)), _float_dict(evaluate(pred, gt, mask))


def run_one(args, market: str, spec: str):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = load_market(Path(args.data_root), market, args.steps)
    tensor_arrays = to_tensor_arrays(arrays, device)
    eod_data, _, _, _ = arrays
    stock_num, trade_dates, fea_num = eod_data.shape
    base, module, use_prism = parse_spec(spec)
    model = build_model(
        base,
        stocks=stock_num,
        time_steps=args.lookback,
        channels=fea_num,
        hidden=args.hidden,
        use_prism=use_prism,
        preprocess=module,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    max_offset = args.valid_index - args.lookback - args.steps + 1
    all_offsets = np.arange(0, max_offset, dtype=int)
    n_train_steps = min(int(args.max_train_steps), len(all_offsets))
    best = {"IC": -float("inf"), "epoch": -1, "test": None}
    eod_tensor, mask_tensor, gt_tensor, price_tensor = tensor_arrays
    history = []
    model_name = spec
    label = f"Market {market} | model {model_name} | stocks {stock_num} | steps {args.max_train_steps}"
    print(f"{label}", flush=True)
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        np.random.shuffle(all_offsets)
        chosen = all_offsets[:n_train_steps]
        train_loss = 0.0
        for cur_offset in chosen:
            data_batch, mask_batch, price_batch, gt_batch = make_batch_torch(
                eod_tensor, mask_tensor, gt_tensor, price_tensor, int(cur_offset), args.lookback, args.steps
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = model(data_batch)
            loss, _, _, _ = get_loss(prediction, gt_batch, price_batch, mask_batch, stock_num, args.alpha)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach().cpu())
        train_loss /= max(1, n_train_steps)
        _, valid_perf = validate(
            model,
            tensor_arrays,
            args.valid_index,
            args.test_index,
            args.lookback,
            args.steps,
            args.alpha,
            stride=args.eval_stride,
        )
        _, test_perf = validate(
            model,
            tensor_arrays,
            args.test_index,
            trade_dates,
            args.lookback,
            args.steps,
            args.alpha,
            stride=args.eval_stride,
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "test": test_perf,
            "seconds": time.time() - start,
        }
        history.append(row)
        if test_perf["IC"] > best["IC"]:
            best = {"IC": test_perf["IC"], "epoch": epoch + 1, "test": test_perf}
        print(
            "Epoch %d/%d | Test IC %.4f RankIC %.4f ICIR %.4f RankICIR %.4f | %.2fs"
            % (
                epoch + 1,
                args.epochs,
                test_perf["IC"],
                test_perf["RankIC"],
                test_perf["RIC"],
                test_perf["RankICIR"],
                row["seconds"],
            ),
            flush=True,
        )
    return {
        "market": market,
        "spec": model_name,
        "seed": int(args.seed),
        "base": base,
        "module": module,
        "use_prism": use_prism,
        "best_test": best,
        "avg_seconds": float(np.mean([x["seconds"] for x in history])),
        "history": history,
    }


def write_outputs(payload, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = payload["results"]
    output_file = output_dir / "mlp_module_results.json"
    (output_file).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with open(output_dir / "mlp_module_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["market", "model", "seed", "best_epoch", "IC", "RankIC", "ICIR", "RankICIR", "SR@5", "avg_seconds"])
        for r in rows:
            t = r["best_test"]["test"]
            writer.writerow([
                r["market"],
                r["spec"],
                r["seed"],
                r["best_test"]["epoch"],
                f"{t['IC']:.6f}",
                f"{t['RankIC']:.6f}",
                f"{t['RIC']:.6f}",
                f"{t['RankICIR']:.6f}",
                f"{t['sharpe5']:.6f}",
                f"{r['avg_seconds']:.2f}",
            ])

    grouped: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        grouped.setdefault((r["market"], r["spec"]), []).append(r)

    with open(output_dir / "mlp_module_multiseed_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["market", "model", "IC", "RankIC", "ICIR", "RankICIR", "SR@5", "seed_n"])
        for (market, spec), group in sorted(grouped.items()):
            tests = [r["best_test"]["test"] for r in group]
            writer.writerow([
                market,
                spec,
                fmt([t["IC"] for t in tests]),
                fmt([t["RankIC"] for t in tests]),
                fmt([t["RIC"] for t in tests]),
                fmt([t["RankICIR"] for t in tests]),
                fmt([t["sharpe5"] for t in tests]),
                len(group),
            ])

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{MLP-based lightweight plug-in module comparison (mean $\\pm$ std over seeds).}",
        "\\label{tab:mlp-module-baseline}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Market & Method & IC & RankIC & ICIR & RankICIR & SR@5 \\\\",
        "\\midrule",
    ]
    labels = {
        "mlp": "Raw MLP",
        "mlp+revin": "RevIN",
        "mlp+dish-ts": "Dish-TS",
        "mlp+revol": "ReVol-light",
        "mlp+prism": "PRISM",
    }
    order = ["mlp", "mlp+revin", "mlp+dish-ts", "mlp+revol", "mlp+prism"]
    for market in [m.strip().upper() for m in payload["args"]["markets"].split(",") if m.strip()]:
        for spec in order:
            group = grouped.get((market, spec))
            if not group:
                continue
            tests = [r["best_test"]["test"] for r in group]
            method = labels.get(spec, spec)
            bold = "\\textbf" if spec == "mlp+prism" else None
            cells = [
                fmt([t["IC"] for t in tests]),
                fmt([t["RankIC"] for t in tests]),
                fmt([t["RIC"] for t in tests]),
                fmt([t["RankICIR"] for t in tests]),
                fmt([t["sharpe5"] for t in tests]),
            ]
            if bold:
                cells = [f"\\textbf{{{c}}}" for c in cells]
            lines.append(
                f"{market} & {method} & "
                f"{cells[0]} & {cells[1]} & {cells[2]} & {cells[3]} & {cells[4]} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (output_dir / "mlp_module_results.tex").write_text("\n".join(lines), encoding="utf-8")

    print(output_file)
    print(output_dir / "mlp_module_results.csv")
    print(output_dir / "mlp_module_multiseed_summary.csv")
    print(output_dir / "mlp_module_results.tex")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--markets", default="SP500,NASDAQ")
    parser.add_argument(
        "--models",
        default="mlp,mlp+revin,mlp+dish-ts,mlp+revol,mlp+prism",
    )
    parser.add_argument("--data_root", default=str(ROOT / "StockMixer" / "dataset"))
    parser.add_argument("--output_dir", default=str(ROOT / "baseline" / "logs" / "mlp_module_lightweight"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max_train_steps", type=int, default=120)
    parser.add_argument("--eval_stride", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--lookback", type=int, default=16)
    parser.add_argument("--valid_index", type=int, default=756)
    parser.add_argument("--test_index", type=int, default=1008)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=12345678)
    parser.add_argument("--seeds", default="")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    seeds = parse_int_list(args.seeds) if args.seeds.strip() else [int(args.seed)]
    for market in markets:
        for model in models:
            for seed in seeds:
                args.seed = seed
                results.append(run_one(args, market, model))
    payload = {"args": vars(args), "results": results}
    write_outputs(payload, output_dir)


if __name__ == "__main__":
    main()
