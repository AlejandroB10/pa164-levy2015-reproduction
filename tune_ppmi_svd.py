"""Tune PPMI and SVD on Recipe1MSubs val, then report on test once.

    python tune_ppmi_svd.py grid    # every config on val -> results/recipes/ppmi_svd_val.csv
    python tune_ppmi_svd.py test    # vanilla vs val-best on test, per method
                                    # -> results/recipes/ppmi_svd_test.csv + embeddings

Both methods are deterministic, so test uses one run. `test` refuses to run a second time;
--force is there to recompute the same numbers, not to try again after changing the grid
because of what test said.
"""
import argparse
import csv
import sys
from pathlib import Path

from recipes.embeddings import save_embeddings
from recipes.evaluate import evaluate_substitutions
from recipes.ppmi_svd import VANILLA, cooccurrence, ppmi_vectors, svd_spaces, vocabulary
from recipes.sgns import read_recipes
from recipes.vocabulary import load_substitutions, load_vocabulary

DATA = Path("data")
CORPUS = DATA / "recipes/ingredients.txt"
RESULTS = Path("results/recipes")
EMBEDDINGS = DATA / "recipes/embeddings"
MIN_COUNT = 5  # same threshold as SGNS: 4,337 ingredients
KNOBS = ["method", "dim", "cds", "neg", "eig", "w+c"]
GRID = dict(cds=[1.0, 0.75], neg=[1, 5, 15], dim=[50, 100, 300, 500], eig=[0.0, 0.5, 1.0])
METRICS = ["mrr", "hit@1", "hit@3", "hit@10", "mrr_covered", "coverage", "n"]


def pairs(split):
    vocab = load_vocabulary(DATA / "recipe1msubs/vocab_ingrs.pkl")
    return load_substitutions(DATA / f"recipe1msubs/{split}_comments_subs.pkl", vocab)


def counts():
    recipes = read_recipes(CORPUS)
    names = vocabulary(recipes, MIN_COUNT)
    return names, cooccurrence(recipes, names)


def spaces(cooc, grid, seed=1):
    """Yield (config, vectors) for every PPMI and SVD config in `grid`. PPMI has no dim/eig/w+c."""
    for cds in grid["cds"]:
        for neg in grid["neg"]:
            yield dict(method="ppmi", dim="", cds=cds, neg=neg, eig="", w_plus_c=False), \
                ppmi_vectors(cooc, cds, neg)
            for dim, eig, wc, vectors in svd_spaces(cooc, cds, neg, grid["dim"], grid["eig"], seed):
                yield dict(method="svd", dim=dim, cds=cds, neg=neg, eig=eig, w_plus_c=wc), vectors


def build(cooc, config):
    """Vectors of one config, built exactly as in the grid (SVD truncated from max(GRID dim))."""
    if config["method"] == "ppmi":
        return ppmi_vectors(cooc, config["cds"], config["neg"])
    return next(v for dim, _, wc, v in svd_spaces(cooc, config["cds"], config["neg"], GRID["dim"], [config["eig"]])
                if dim == config["dim"] and wc == config["w_plus_c"])


def row(config, metrics):
    return {**{k: config["w_plus_c" if k == "w+c" else k] for k in KNOBS}, **metrics}


def grid():
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "ppmi_svd_val.csv"
    names, cooc = counts()
    print(f"{len(names)} ingredients, {cooc.nnz} non-zero counts", flush=True)
    val = pairs("val")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, KNOBS + METRICS)
        writer.writeheader()
        for config, vectors in spaces(cooc, GRID):
            r = row(config, evaluate_substitutions(names, vectors, val))
            writer.writerow(r)
            f.flush()
            print({k: r[k] for k in KNOBS}, f"mrr={r['mrr']:.4f}", flush=True)


def best_val_configs():
    """Val-best config of each method, as {method: config}."""
    path = RESULTS / "ppmi_svd_val.csv"
    if not path.exists():
        sys.exit("no val results: run `python tune_ppmi_svd.py grid` first")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    best = {}
    for method in ("ppmi", "svd"):
        r = max((r for r in rows if r["method"] == method), key=lambda r: float(r["mrr"]))
        best[method] = dict(method=method, dim=int(r["dim"]) if r["dim"] else "", cds=float(r["cds"]),
                            neg=int(r["neg"]), eig=float(r["eig"]) if r["eig"] else "",
                            w_plus_c=r["w+c"] == "True", val_mrr=float(r["mrr"]))
    return best


def vanilla_configs():
    v = VANILLA
    return {"ppmi": dict(method="ppmi", dim="", cds=v["cds"], neg=v["neg"], eig="", w_plus_c=False),
            "svd": dict(method="svd", **v)}


def test(force):
    out = RESULTS / "ppmi_svd_test.csv"
    if out.exists() and not force:
        sys.exit(f"{out} exists: the test split is reported once")
    best = best_val_configs()
    for method, config in best.items():
        print(f"{method} val-best: {config}")
    names, cooc = counts()
    test_pairs = pairs("test")
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, configs in (("vanilla", vanilla_configs()), ("tuned", best)):
        for method, config in configs.items():
            vectors = build(cooc, config)
            save_embeddings(EMBEDDINGS / f"{method}-{label}.txt", names, vectors)
            r = {"model": f"{method}-{label}", **row(config, evaluate_substitutions(names, vectors, test_pairs))}
            rows.append(r)
            print(f"{method}-{label}: test mrr={r['mrr']:.4f}", flush=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, ["model"] + KNOBS + METRICS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("grid", help="every config on val")
    t = sub.add_parser("test", help="vanilla vs val-best on test, once")
    t.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.cmd == "grid":
        grid()
    else:
        test(args.force)


if __name__ == "__main__":
    main()
