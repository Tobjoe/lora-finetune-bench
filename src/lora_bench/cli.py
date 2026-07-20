"""lora-bench command line interface (torch-free)."""

from __future__ import annotations

import argparse

from lora_bench.data.build import build_dataset
from lora_bench.report.benchmark import run_offline_benchmark, write_reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lora-bench")
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("build-data", help="Generate the dataset into data/")
    p_data.add_argument("--out-dir", default="data")
    p_data.add_argument("--n-per-intent", type=int, default=50)

    p_report = sub.add_parser("report", help="Run offline benchmark and write reports")
    p_report.add_argument("--eval-file", default="data/test.cls.jsonl")
    p_report.add_argument("--out-dir", default="reports")
    p_report.add_argument("--monthly-tickets", type=int, default=50_000)

    args = parser.parse_args(argv)
    if args.command == "build-data":
        counts = build_dataset(args.out_dir, n_per_intent=args.n_per_intent)
        print(f"Wrote dataset to {args.out_dir}: {counts}")
    elif args.command == "report":
        results = run_offline_benchmark(args.eval_file)
        md, js = write_reports(results, args.out_dir, monthly_tickets=args.monthly_tickets)
        print(f"Wrote {md} and {js} (ILLUSTRATIVE stub numbers)")


if __name__ == "__main__":
    main()
