"""Command line entry point: `python -m zonepulse <command>`."""
from __future__ import annotations

import argparse
import json

from . import settings


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="zonepulse", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="rebuild the hourly demand mart from the public TLC files")
    ing.add_argument("--months", required=True, help="YYYY-MM or YYYY-MM:YYYY-MM")
    ing.add_argument("--out", default=None, help="output folder (default: the demand folder of the config)")
    sub.add_parser("tune", help="pick the objective on the tuning fold")
    sub.add_parser("backtest", help="rolling-origin evaluation for every horizon")
    sub.add_parser("recalibrate", help="recompute prediction intervals from the stored backtest (no retraining)")
    sub.add_parser("personas", help="cluster zones by weekly demand shape")
    sub.add_parser("anomalies", help="flag unusual days")
    sub.add_parser("export", help="write the CSV extracts for Power BI / Excel")
    sub.add_parser("report", help="pooled headline tables from the stored backtest")
    sub.add_parser("check", help="validate the demand grid")
    args = ap.parse_args(argv)
    cfg = settings.load()

    if args.cmd == "ingest":
        from . import ingest
        report = ingest.run(args.months, cfg, args.out)
        print(json.dumps(report, indent=2, default=str))
    elif args.cmd == "tune":
        from . import backtest, store
        print(json.dumps(backtest.tune(store.connect(cfg, cfg["model"]["n_jobs"]), cfg)["selected"]))
    elif args.cmd == "backtest":
        from . import backtest
        backtest.run(cfg)
    elif args.cmd == "recalibrate":
        from . import backtest
        backtest.recalibrate(cfg)
    elif args.cmd == "personas":
        from . import personas
        personas.run(cfg)
    elif args.cmd == "anomalies":
        from . import anomalies
        anomalies.run(cfg)
    elif args.cmd == "export":
        from . import export
        export.run(cfg)
    elif args.cmd == "report":
        from . import report
        for name, df in report.run(cfg).items():
            print(f"\n== {name}\n{df.round(3).to_string(index=False)}")
    elif args.cmd == "check":
        from . import store
        print(json.dumps(store.check_grid(store.connect(cfg)), indent=2))
