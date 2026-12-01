"""PPMI and SVD trained on recipes.

A recipe is a set of ingredients, so the context of an ingredient is the rest of its recipe:
#(w, c) is the number of recipes that contain both w and c. PPMI, cds, shifted PMI (neg), SVD,
eig and w+c come from repro/ppmi_svd.py, the same code as the text8 reproduction.
"""
from collections import Counter

import numpy as np
import scipy.sparse as sp

from repro.ppmi_svd import ppmi, svd_factors, svd_vectors

# The paper's vanilla setting (Table 2). SVD gets 100 dims, the same as vanilla SGNS.
VANILLA = dict(cds=1.0, neg=1, eig=0.0, dim=100, w_plus_c=False)


def vocabulary(recipes, min_count=5):
    """Ingredients in >= min_count recipes, most frequent first (ties by name).

    Each ingredient appears once per recipe, so this keeps the same ingredients as gensim's
    min_count in SGNS, and both models rank the same candidates.
    """
    counts = Counter(ing for recipe in recipes for ing in recipe)
    kept = [(ing, n) for ing, n in counts.items() if n >= min_count]
    return [ing for ing, _ in sorted(kept, key=lambda x: (-x[1], x[0]))]


def cooccurrence(recipes, names):
    """Symmetric ingredient x ingredient counts, #(w, c) = recipes containing both, w != c.

    Ingredients outside `names` are dropped before counting.
    """
    index = {name: i for i, name in enumerate(names)}
    rows, cols = [], []
    for r, recipe in enumerate(recipes):
        ids = [index[ing] for ing in recipe if ing in index]
        rows += [r] * len(ids)
        cols += ids
    x = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(recipes), len(names)))
    cooc = (x.T @ x).tolil()
    cooc.setdiag(0)
    cooc = cooc.tocsr()
    cooc.eliminate_zeros()
    return cooc


def ppmi_vectors(cooc, cds, neg):
    """Each ingredient's row of the (shifted, smoothed) PPMI matrix, as a dense matrix."""
    return ppmi(cooc, cds=cds, neg=neg).toarray()


def svd_spaces(cooc, cds, neg, dims, eigs, seed=1):
    """Yield (dim, eig, w_plus_c, vectors) for every combination, from one SVD.

    The SVD is computed once at max(dims); a smaller dim keeps its leading components, which
    are the truncated SVD of that size.
    """
    u, s, vt = svd_factors(ppmi(cooc, cds=cds, neg=neg), max(dims), seed=seed)
    for dim in dims:
        for eig in eigs:
            for wc in (False, True):
                yield dim, eig, wc, svd_vectors(u[:, :dim], s[:dim], vt[:dim], eig=eig, w_plus_c=wc)
