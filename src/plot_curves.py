import argparse
from pathlib import Path
import pandas as pd

from plotting import save_train_val_curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.metrics_csv)
    history = df.to_dict(orient='list')
    save_train_val_curves(history, args.out)


if __name__ == "__main__":
    main()
