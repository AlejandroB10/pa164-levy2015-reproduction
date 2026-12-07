import numpy as np
import scipy.sparse as sp

from recipes.ppmi_svd import cooccurrence, svd_spaces, vocabulary
from recipes.sgns import train_sgns
from repro.ppmi_svd import ppmi, svd_factors, svd_vectors

CORPUS = ["butter flour sugar egg", "margarine flour sugar egg", "garlic olive_oil onion",
          "garlic olive_oil tomato onion basil"] * 5 + ["saffron rice"] * 4


def test_vocabulary_keeps_the_same_ingredients_as_sgns(tmp_path):
    path = tmp_path / "ingredients.txt"
    path.write_text("\n".join(CORPUS) + "\n")
    names = vocabulary([line.split() for line in CORPUS], min_count=5)
    assert "saffron" not in names and "rice" not in names  # only in 4 recipes
    assert set(names) == set(train_sgns(path, vector_size=8, epochs=1, min_count=5).wv.index_to_key)


def test_cooccurrence_counts_recipes_that_share_two_ingredients():
    names = ["a", "b", "c"]
    c = cooccurrence([["a", "b"], ["a", "b", "c", "unknown"], ["c"]], names).toarray()
    assert c[0, 1] == 2 and c[1, 2] == 1 and c[0, 2] == 1
    assert (np.diag(c) == 0).all() and (c == c.T).all()


def test_truncating_a_bigger_svd_gives_the_same_space_as_a_direct_one():
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, (40, 40)).astype(float)
    cooc = sp.csr_matrix(counts + counts.T)
    spaces = {(dim, eig, wc): v for dim, eig, wc, v in svd_spaces(cooc, 1.0, 1, [5, 20], [0.5])}
    direct = svd_vectors(*svd_factors(ppmi(cooc), 5), eig=0.5)

    def cosines(v):
        unit = v / np.linalg.norm(v, axis=1, keepdims=True)
        return unit @ unit.T

    # Singular vectors can flip sign, cosines between rows cannot.
    np.testing.assert_allclose(cosines(spaces[(5, 0.5, False)]), cosines(direct), atol=1e-4)
    assert spaces[(20, 0.5, True)].shape == (40, 20)
