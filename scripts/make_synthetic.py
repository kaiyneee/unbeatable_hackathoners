"""Генератор синтетических задач для локальной отладки.

Делает папку задачи ровно в том формате, который приходит на платформе
(train/test/sample_submission/data_dictionary + task.md), чтобы прогнать всё
решение end-to-end, не имея настоящих данных кейса.

Запуск:
    python scripts/make_synthetic.py regression tasks/reg
    python scripts/make_synthetic.py multiclass tasks/cls
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)


def make(kind: str, out_dir: Path, n_train=4000, n_test=1500, n_num=12, n_cat=4):
    out_dir.mkdir(parents=True, exist_ok=True)
    n = n_train + n_test

    num = {f"num_{i}": rng.normal(size=n) for i in range(n_num)}
    # Префикс обязателен: иначе pandas прочитает "3" как число и категорий в задаче не будет.
    cat = {f"cat_{i}": np.char.add("c", rng.integers(0, rng.integers(3, 25), size=n).astype(str))
           for i in range(n_cat)}
    X = pd.DataFrame({**num, **cat})

    # Немного пропусков, как в реальных данных
    for c in list(num)[:3]:
        mask = rng.random(n) < 0.08
        X.loc[mask, c] = np.nan

    signal = sum(X[f"num_{i}"].fillna(0) * w for i, w in enumerate(rng.normal(size=n_num)))
    signal += pd.Series(pd.factorize(X["cat_0"])[0], index=X.index) * 0.3

    if kind == "regression":
        y = (signal * 5 + 50 + rng.normal(scale=2, size=n)).round(3)
        target = "site_eui"
    else:
        # Четыре класса по порогам сигнала
        q = np.quantile(signal, [0.25, 0.5, 0.75])
        labels = np.array(["Generic", "Exploits", "Fuzzers", "DoS"])
        y = labels[np.digitize(signal, q)]
        target = "attack_cat"

    X.insert(0, "id", np.arange(n))
    X[target] = y

    train = X.iloc[:n_train].copy()
    test = X.iloc[n_train:].copy()
    sample = pd.DataFrame({"id": test["id"].values,
                           target: [train[target].iloc[0]] * len(test)})
    test = test.drop(columns=[target])

    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    sample.to_csv(out_dir / "sample_submission.csv", index=False)

    ddict = pd.DataFrame({
        "feature": [c for c in train.columns],
        "role": ["id" if c == "id" else "target" if c == target else "feature" for c in train.columns],
        "dtype": [str(train[c].dtype) for c in train.columns],
        "description_ru": [f"синтетический признак {c}" for c in train.columns],
    })
    ddict.to_csv(out_dir / "data_dictionary.csv", index=False)

    kind_ru = "регрессия" if kind == "regression" else "многоклассовая классификация"
    (out_dir / "task.md").write_text(
        f"# Синтетическая задача ({kind_ru})\n\n"
        f"Предскажите `{target}` для строк из test.csv. "
        f"Ответ сохраните в submission.csv в формате sample_submission.csv.\n",
        encoding="utf-8",
    )
    print(f"[{kind}] задача готова в {out_dir} (train={n_train}, test={n_test}, target={target})")


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "regression"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else f"tasks/{kind}")
    make(kind, out)
