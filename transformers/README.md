# Transformers and evaluation (Grégoire's part)

This folder holds the transformer embeddings and the Recipe1MSubs evaluation for the recipe
project. Run everything from inside `transformers/`. The data comes from `../download_recipes.sh`,
which puts Recipe1MSubs in `../data/recipe1msubs`.

| What | File |
|---|---|
| Transformer vectors in the shared format, scored with `recipes/evaluate.py` | `export_shared.py` → `../results/recipes/transformers_test_val.csv` |
| BGE and averaged BERT, context-free | `embed_hf.py`, tuned on val with `tune_hf.py` → `../results/recipes/transformers_val_grid.csv` |
| BGE and BERT averaged over recipe ingredient lists | `embed_context.py` |
| Evaluation with a shared candidate set, GISMo baselines, back-off | `run_eval.py`, `subeval/` |
| Popularity prior, ensembles, back-off hybrid | `tune_combo.py`, `subeval/combine.py` |
| Bootstrap CIs, seen/unseen pairs, neighbours | `analyze.py` |
| Pipeline test only, no reported numbers (see below) | `classic_recipes.py` |

`run_eval.py --mode own` follows the same protocol as `recipes/evaluate.py`: the model's own
vocabulary is the candidate set, the source is excluded, ties count against the model, and an
uncovered pair scores 0. On the same vectors the two give the same MRR. `--mode common`
additionally gives every model the same candidates.

`classic_recipes.py` trains PPMI/SVD/SGNS on the Recipe1MSubs *train* ingredient lists. It was
only used to test the pipeline before the team's models existed. Recipe1MSubs is for evaluation
only, so none of its numbers are reported here. The team's models are Alejandro's SGNS and
Stanislav's PPMI/SVD, both trained on Open Recipes.

Commands below use paths relative to `transformers/`. Heavy outputs (`vectors/`, `results/`,
`shared/`) are git-ignored.

---

Ingredient-substitution evaluation for the PA164 recipe project. For each pair
(source → target) in Recipe1MSubs, the model ranks every candidate ingredient by how good a
substitute for the source it is. The target's rank gives **MRR** and **Hit@1/3/10**, in %,
as in the GISMo paper (Fatemi et al., 2023, [arXiv:2302.07960](https://arxiv.org/abs/2302.07960)).

## Data

Put these four files from `https://dl.fbaipublicfiles.com/gismo/` in one folder, for example
`../data/recipe1msubs/` (about 6 MB in total):

```
train_comments_subs.pkl   val_comments_subs.pkl   test_comments_subs.pkl   vocab_ingrs.pkl
```

The pickles are read with a restricted unpickler. It only accepts plain containers and the
vocabulary class, so a tampered file cannot run code.

GISMo's candidate set is the list of FlavorGraph ingredient nodes, `nodes_191120.csv`
(343 KB, https://github.com/lamypark/FlavorGraph/tree/master/input). Put it in
`../data/flavorgraph/` and pass it with `--candidates`. It has 6,653 ingredients: the 6,632
canonical names of the vocabulary, plus 21 that are never a target, so the numbers are the same
either way.

## Shared vector format (ingredient → vector)

Each method exports one file:

- **`.txt`**: word2vec text format, one line per ingredient: `olive_oil 0.12 -0.03 ...`,
  with an optional `n_words dim` header line. Names must not contain spaces: use `_`.
- **`.npz`**: arrays `words` (strings) and `vectors` (n × d), e.g.
  `np.savez("sbert.npz", words=np.array(names), vectors=mat)`.

Names are normalized on load: lower case, with spaces and hyphens turned into `_`. The
evaluation looks names up by the canonical Recipe1M name (`butter` for `unsalted_butter`,
`oil` for `vegetable_oil`). Name each vector by that canonical name, or by a synonym that maps
to it. A vector that is all zeros counts as missing.

## Run

Use Python 3.12 or later, with numpy.

```bash
# tuning: validation split only
python run_eval.py --data-dir ../data/recipe1msubs --candidates ../data/flavorgraph/nodes_191120.csv \
    --split val --model sgns=vectors/sgns_w5_neg15.txt

# final table: test split, every method on the same candidates and pairs
python run_eval.py --data-dir ../data/recipe1msubs --candidates ../data/flavorgraph/nodes_191120.csv \
    --split test --model sgns=vectors/sgns.txt --model ppmi_svd=vectors/svd.npz \
    --model sbert=vectors/sbert.npz --model bert_avg=vectors/bert_avg.npz \
    --baselines freq pair-freq pmi gismo-ltfreq --out results/test.csv --ranks results/test_ranks.csv

# sanity check: reproduces GISMo's Table 1 baselines
python run_eval.py --data-dir ../data/recipe1msubs --candidates ../data/flavorgraph/nodes_191120.csv \
    --split test --keep-source --baselines gismo-freq gismo-lt gismo-ltfreq

python -m unittest discover -s tests
```

## Protocol choices (these go in the report)

| Choice | What the script does | Why |
|---|---|---|
| Candidate set | By default, every canonical ingredient in `vocab_ingrs.pkl`. With `--candidates`, the FlavorGraph ingredient nodes, as in GISMo | Ranking against the full ingredient list, as GISMo does |
| `--mode common` (default) | Candidates are limited to the ingredients that **every** model knows. Pairs are kept only if both ingredients are in that set | All methods face the same task, so the numbers can be compared |
| `--mode own` | Each model ranks its own vocabulary. A pair it cannot score counts as a miss (reciprocal rank 0) | Low coverage is penalized instead of hidden. Report it alongside the coverage column |
| Source ingredient | Not a candidate. `--keep-source` keeps it, as GISMo's code does | A cosine scorer would always rank the source first. The paper ranks $D_{ing}\setminus\{s\}$ |
| Ties | Counted against the target (`>=`, as in GISMo) | A constant scorer gets the worst rank, not a lucky one |
| Filtering | Off by default. `--filtered` removes the other gold targets of the same (recipe, source) | The paper's text says it accepts "all valid target ingredients as correct answers", but its Table 1 numbers can only be reproduced unfiltered (`filter=False` in its README). Filtering adds about 1 MRR point |
| Recipe context | Not used | Our embeddings are context-free. Compare with GISMo's context-free numbers |

Baselines (context-free, fitted on the **train** split only). `freq`, `pair-freq` and the
`gismo-*` baselines read the train *substitution pairs*, so they are supervised: report them
apart from the embeddings, which use no substitution data.

- `freq`: how often each ingredient is a substitution target (popularity).
- `pair-freq`: count of (source → candidate) in train, with ties broken by `freq`. This is
  GISMo's LT+Freq with a tie-breaker, and the strongest baseline.
- `gismo-freq`, `gismo-lt`, `gismo-ltfreq`: GISMo's baselines, copied exactly from
  `gismo/models.py`. Note that their `Freq` sums the lookup table over dimension 1, so it
  counts how often a candidate is a **source**, although the paper says "target". Use these
  to quote the paper's baselines; use `freq` and `pair-freq` in our own table.
- `pmi`: PMI between two ingredients that appear in the same recipe. It uses the recipes of
  the train split, or the file given with `--pmi-recipes` (one recipe per line, ingredients
  separated by tabs). Ingredients that appear together are complements more than
  substitutes, which makes this a useful weak baseline.

## Supervised baselines and the GISMo check (FlavorGraph candidates, 6,653)

The split sizes match the paper exactly: 49,044 / 10,729 / 10,747 pairs.

**Reproduction of GISMo's Table 1** (test, `--keep-source`, unfiltered). MRR / H@1 / H@3 / H@10:

| Baseline | Ours | Paper |
|---|---|---|
| gismo-freq | 3.80 / 1.61 / 2.77 / 6.41 | Freq 3.81 / 1.61 / 2.77 / 6.41 |
| gismo-lt | 2.55 / 0.15 / 0.89 / 5.96 | LT 2.53 / 0.15 / 0.88 / 5.80 |
| gismo-ltfreq | 27.62 / 18.00 / 32.19 / 47.71 | LT+Freq 27.66 / 18.10 / 32.26 / 47.50 |

The match is within 0.1 MRR, so the evaluation computes the same thing as GISMo's.

**Our protocol** (default flags: source excluded, unfiltered):

| Baseline | Val | Test |
|---|---|---|
| freq | 5.71 / 2.56 / 4.92 / 11.81 | 5.68 / 2.45 / 4.93 / 11.98 |
| pair-freq | 29.35 / 19.41 / 33.84 / 50.13 | 29.56 / 19.10 / 34.28 / 51.16 |
| gismo-ltfreq | 27.47 / 18.26 / 31.64 / 47.05 | 27.62 / 18.00 / 32.19 / 47.71 |
| pmi (train recipes) | 0.29 / 0.01 / 0.07 / 0.21 | 0.28 / 0.01 / 0.07 / 0.25 |

Why our `freq` is higher than the paper's: it counts targets, as the paper describes, and it
excludes the source. Under GISMo's code, `butter` is the most frequent source in train (1,740
pairs), so their `Freq` ranks butter first for every pair, even when butter is the source
itself. Water (1,732) and sugar (1,156) come next, which are poor substitutes. `pair-freq`
gains 2 points over `gismo-ltfreq` because of its tie-breaker.

For comparison, the paper's other test MRRs: Random 0.15, Food2Vec 9.65, FoodBERT 9.32,
R-FoodBERT 10.09, and GISMo, which uses the recipe context, 31.51. PMI over co-occurring
ingredients is barely better than random: ingredients that appear together are complements,
not substitutes.

## Hugging Face embeddings (transformers part)

`embed_hf.py` encodes every FlavorGraph ingredient name on its own (`olive_oil` →
"olive oil"), so the vector does not depend on the recipe, like the team's SGNS and PPMI/SVD. It writes
the shared `.npz` format. It runs on CPU, offline from the Hugging Face cache, in about 90 s
per model.

- **Sentence-embedding model**: `BAAI/bge-base-en-v1.5`, [CLS] pooling (its own setting).
- **Averaged BERT**: `bert-base-cased`, mean of the word-piece vectors of the name only
  (template words, [CLS] and [SEP] are left out).

`tune_hf.py` picks the settings on **val only**. The grid is 2 models × 3 templates
(`{}`, `{} (an ingredient)`, `a recipe with {}`) × 2 poolings (cls, mean) × 10 layer sets,
120 settings in total. Each (model, template) pair needs one forward pass, about 15 min for
the whole grid. Results: `results/val_hf_grid.csv`.

```bash
python embed_hf.py --model BAAI/bge-base-en-v1.5 --pooling cls --layers 1 2 3 4 5 6 7 8 9 10 11 12 \
    --template "{} (an ingredient)" --candidates ../data/flavorgraph/nodes_191120.csv --out vectors/bge.npz
python embed_hf.py --model bert-base-cased --pooling mean --layers -4 -3 -2 -1 \
    --template "{} (an ingredient)" --candidates ../data/flavorgraph/nodes_191120.csv --out vectors/bert_avg.npz
```

Results (MRR / H@1 / H@3 / H@10). "Vanilla" means no template: [CLS] of the last layer for
BGE, mean of the last layer for BERT.

| Model | Val | Test |
|---|---|---|
| bge vanilla | 3.70 / 0.73 / 2.74 / 8.61 | 3.57 / 0.85 / 2.59 / 7.73 |
| bge tuned (template, cls, all layers) | 4.39 / 1.13 / 3.57 / 10.54 | 4.08 / 1.03 / 3.51 / 9.55 |
| bert_avg vanilla | 3.35 / 1.32 / 3.42 / 7.76 | 3.16 / 1.24 / 3.08 / 7.33 |
| bert_avg tuned (template, mean, last 4) | 5.67 / 3.41 / 5.22 / 11.06 | 5.29 / 3.10 / 4.86 / 10.30 |
| *freq (supervised baseline)* | *5.71 / 2.56 / 4.92 / 11.81* | *5.68 / 2.45 / 4.93 / 11.98* |

What the grid and the neighbours show:

- **Tuning matters more than the model.** Picking the template, pooling and layers is worth
  +0.7 MRR for BGE and +2.1 for BERT, while the gap between the two vanilla models is 0.4.
  This is the same lesson as Levy et al.
- **The sentence model loses to plain BERT.** BGE's neighbours are surface variants: for
  `butter` it returns `apple_butter`, `honey_butter`, `garlic_butter`. Retrieval training
  rewards matching names, not interchangeable ingredients. Averaged BERT groups by category
  instead: oils with oils, creams with creams.
- **The template "(an ingredient)" helps both models.** It pushes the name towards its food
  sense. "a recipe with {}" helps less.
- **Context-free transformers do not beat popularity.** Tuned BERT is level with `freq` at
  Hit@1, higher on val (3.41 vs 2.56), but below it on MRR and Hit@10. All of them are far
  from the paper's Food2Vec and FoodBERT (about 9.5), which were adapted to recipe text. Our
  models were not.

`--ranks` writes one row per pair with every model's rank (0 = not covered). Use it for error
analysis and for significance tests between models, such as a paired bootstrap on the
reciprocal ranks (`analyze.py`, below).

## Results with the team's evaluation (`recipes/evaluate.py`)

`export_shared.py` writes the vectors with `recipes.embeddings.save_embeddings`, keeping the
6,632 canonical Recipe1MSubs names, and scores them with `recipes.evaluate`. Coverage is 100 %,
and the numbers are fractions, as in `results/recipes/sgns_test.csv`. Full table:
`../results/recipes/transformers_test_val.csv`.

| Model | Val MRR | Test MRR | Test Hit@1 | Test Hit@10 |
|---|---|---|---|---|
| BGE vanilla | 0.037 | 0.036 | 0.008 | 0.077 |
| BGE tuned | 0.044 | 0.041 | 0.010 | 0.095 |
| Averaged BERT vanilla | 0.033 | 0.032 | 0.012 | 0.073 |
| Averaged BERT tuned | 0.057 | **0.053** | **0.031** | 0.103 |
| Contextual BERT, layer 8 † | 0.052 | 0.049 | 0.023 | 0.100 |
| Contextual BGE, layer 12 † | 0.050 | 0.048 | 0.012 | **0.128** |

† `embed_context.py` averages each ingredient's contextual vector over up to 30 ingredient lists.
These lists come from the Recipe1MSubs *train* recipes. They contain no substitution pairs, but
the corpus is Recipe1MSubs, so these two rows should be rebuilt from Open Recipes
(`../data/recipes/ingredients.txt`) before they go in the report.

For reference, the team's models score as follows on test, ranking their own 4,337
ingredients (`min_count=5`): SGNS tuned 0.101 (Alejandro), SVD tuned 0.068 and PPMI tuned
0.062 (Stanislav). These numbers are not directly comparable with the table above, which ranks
6,632 ingredients. Fewer candidates make the task easier, so the final table puts every model on
one candidate set (`run_eval.py --mode common`).

## Final table: every model on the same candidates

This table uses `run_eval.py --mode common` on test. All models rank the same 4,337 candidates,
the ingredients every model has a vector for, on the same 10,135 pairs (94.3 % of test). Numbers
are in %. They match `mrr_covered` of `recipes/evaluate.py`, for example SGNS 10.68 against
0.1068. Files: `../results/recipes/final_test_common.csv`, and for confidence intervals, paired
bootstrap and neighbours, `../results/recipes/final_analysis_test.md`.

The vectors used:
- PPMI and SVD: Stanislav's release `vectors-ppmi-svd`.
- SGNS: retrained with `recipes/sgns.py` and Alejandro's settings (seed 1, `PYTHONHASHSEED=0`,
  one worker). It reproduces `results/recipes/sgns_test.csv` exactly: test MRR 0.100695 tuned
  and 0.058082 vanilla.
- Transformers: release `vectors-transformers`.

| Model | Family | Vanilla MRR | Tuned MRR | Tuned 95 % CI | Tuned Hit@1 | Tuned Hit@10 |
|---|---|---|---|---|---|---|
| **SGNS** | prediction | 6.16 | **10.68** | [10.16, 11.14] | **5.83** | **21.28** |
| SVD | count | 6.19 | 7.21 | [6.82, 7.62] | 3.96 | 12.89 |
| PPMI | count | 5.80 | 6.62 | [6.24, 7.04] | 3.69 | 11.89 |
| Averaged BERT | transformer | 3.66 | 6.07 | [5.71, 6.45] | 3.44 | 11.76 |
| BGE | transformer | 4.47 | 4.83 | [4.55, 5.10] | 1.26 | 11.62 |
| *freq (supervised)* | | | *5.90* | *[5.56, 6.22]* | *2.53* | *12.52* |
| *pair-freq (supervised)* | | | *30.95* | *[30.22, 31.65]* | *20.07* | *53.45* |

Paired bootstrap (2,000 resamples), with p < 0.001 unless noted:
- SGNS beats every other embedding, by 3.5 to 5.9 MRR.
- SVD beats PPMI (+0.58) and averaged BERT (+1.14). PPMI beats averaged BERT (+0.56, p = 0.03).
- Averaged BERT and freq are not distinguishable (+0.17, p = 0.51).
- BGE is below freq (−1.07).
- Vanilla SGNS and vanilla SVD are tied (−0.03, p = 0.83).

What this says about the project question:
- **An in-domain neural model wins, an off-the-shelf transformer does not.** Tuned SGNS is the
  best embedding by a wide margin. Both count models beat both transformers, and the
  transformers do no better than popularity.
- **Before tuning, the choice of algorithm hardly matters.** Vanilla SGNS, SVD and PPMI are
  within 0.4 MRR of each other. Tuning then separates them: SGNS gains +4.5, mostly from 100
  epochs, while SVD gains +1.0 and PPMI +0.8. Here the hyperparameters decide which algorithm
  wins, which echoes Levy et al.
- **On the 3,341 pairs never seen in train,** pair-freq drops to 0.77 MRR. SGNS keeps 2.81, and
  every embedding stays at or above 1.56.
- **Neighbours.** SGNS returns substitutes (butter → margarine, chicken broth → chicken stock,
  vegetable broth, beef broth; walnut → pecan). PPMI and SVD return complements from the same
  recipes (chicken broth → celery, garlic; sour cream → cheddar, salsa). BGE matches look-alike
  names and BERT the food category.

## Supervised signals: popularity prior and back-off (`tune_combo.py`)

Everything in this section reads the train substitution pairs, so it belongs in its own
"supervised" block of the report, apart from the embeddings.

- `logfreq` is log(1 + how often the candidate is a target in train), a popularity prior.
- `pair-backoff` ranks the (source, target) pairs seen in train first, so the other components
  only order the rest.
- For one source, each component's scores are standardized over the candidates and then summed
  with weights. Weights are chosen on val, and test is scored once.

Test results on 6,653 candidates, using the transformers only, in %:

| Setting (best on val) | MRR | H@1 | H@10 |
|---|---|---|---|
| freq (popularity alone) | 5.68 | 2.45 | 11.98 |
| bert_avg + 0.75·logfreq | 9.21 | 4.53 | 17.01 |
| bge + 0.5·logfreq | 10.57 | 5.40 | 21.65 |
| bge + 0.25·bert_avg + 1·logfreq | 10.99 | 5.79 | 21.88 |
| pair-freq (pair-backoff + logfreq) | 29.56 | 19.10 | 51.16 |
| pair-backoff + bge + 0.5·logfreq | 30.02 | 19.34 | 52.17 |

The prior helps any embedding a lot. These combinations should be rerun with the team's SGNS
and PPMI/SVD vectors once all models are on one candidate set. For context, the GISMo paper
reports Food2Vec 9.65, FoodBERT 9.32 and GISMo 31.51. Their language-model baselines use no
popularity prior, so they compare with the embeddings alone, not with this block.

## Analysis (`analyze.py`)

The analysis reports bootstrap confidence intervals, paired tests between every pair of models,
results split into seen and unseen pairs and by source frequency, and top-5 neighbours. Results
below are on test, 6,653 candidates, transformers and baselines only.

- **pair-freq is strong because most test pairs were already seen in train.** 64.5 % of the
  test pairs (6,932 of 10,747) appear in train. pair-freq scores 45.4 MRR on those and 0.81 on
  the 3,815 unseen ones. On unseen pairs the embeddings do better than any count of train
  pairs: BGE 2.20, averaged BERT 1.93, freq 1.62.
- **The transformers find look-alike names and food categories, not substitutes.** For
  `butter`, BGE returns `apple_butter` and `honey_butter`, and averaged BERT returns milk and
  cream. The train substitutes for butter are olive oil and margarine.
- **Recipe context hurts BERT and helps BGE** (rows marked † above). Contextual BERT scores
  0.049 against 0.053 for BERT encoding the name alone with a template: the words next to an
  ingredient in a list are its complements. Contextual BGE improves on BGE alone, 0.048 against
  0.041, and has the best Hit@10 of the transformers, 0.128. Encoding takes 25 to 40 min per
  model on CPU.
