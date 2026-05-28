"""Run the full federated experiment suite from the command line.

Usage:
    python -m scripts.run_experiments            # synthetic data
    python -m scripts.run_experiments --csv heart.csv
"""

from __future__ import annotations

import argparse

import fedhealth as fh


def main() -> None:
    ap = argparse.ArgumentParser(description="FedHealth experiments")
    ap.add_argument("--csv", default=None, help="Path to a real heart.csv")
    ap.add_argument("--n", type=int, default=2000, help="Synthetic sample size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=15)
    args = ap.parse_args()

    df = fh.load_heart(csv_path=args.csv, n=args.n, seed=args.seed)
    s = fh.prepare_splits(df, seed=args.seed)
    print(f"Dataset: {len(df)} patients | prevalence {df['target'].mean():.1%}\n")

    # 1) Two hospitals: local vs federated vs centralized
    print("=== Experiment 1: 2 hospitals (IID) ===")
    parts = fh.split_iid(s.X_train, s.y_train, 2, seed=args.seed)
    for i, (Xa, ya) in enumerate(parts):
        a, au = fh.run_local(Xa, ya, s.X_test, s.y_test, seed=args.seed)
        print(f"  Hospital {i+1} local : acc={a:.3f} auc={au:.3f}")
    res = fh.run_federated(parts, s.X_test, s.y_test,
                           fh.FLConfig(rounds=args.rounds, seed=args.seed))
    print(f"  Federated          : acc={res.final_acc:.3f} auc={res.final_auc:.3f}")
    ca, cau = fh.run_local(s.X_train, s.y_train, s.X_test, s.y_test, seed=args.seed)
    print(f"  Centralized (pool) : acc={ca:.3f} auc={cau:.3f}\n")

    # 2) Scaling hospitals
    print("=== Experiment 2: scaling hospitals (IID) ===")
    for k in [2, 3, 5, 10, 20]:
        p = fh.split_iid(s.X_train, s.y_train, k, seed=args.seed)
        r = fh.run_federated(p, s.X_test, s.y_test,
                             fh.FLConfig(rounds=args.rounds, seed=args.seed))
        print(f"  {k:2d} hospitals: acc={r.final_acc:.3f} auc={r.final_auc:.3f}")
    print()

    # 3) IID vs non-IID
    print("=== Experiment 3: data distribution (IID vs non-IID) ===")
    for k in [2, 5]:
        riid = fh.run_federated(fh.split_iid(s.X_train, s.y_train, k, seed=args.seed),
                                s.X_test, s.y_test, fh.FLConfig(rounds=args.rounds, seed=args.seed))
        rno = fh.run_federated(fh.split_noniid(s.X_train, s.y_train, k),
                               s.X_test, s.y_test, fh.FLConfig(rounds=args.rounds, seed=args.seed))
        print(f"  {k} hospitals  IID auc={riid.final_auc:.3f} | "
              f"non-IID auc={rno.final_auc:.3f} (skew {rno.hospital_pos_rates})")


if __name__ == "__main__":
    main()
