# Analysis of `final_test_common_ranks.csv`

10135 pairs, 12 models. MRR, Hit@k in %. 95% CI: bootstrap over pairs (1000 resamples).

## Overall

| Model | MRR | 95% CI | Hit@1 | Hit@10 |
|---|---|---|---|---|
| pair-freq | 30.95 | [30.22, 31.65] | 20.07 | 53.45 |
| sgns | 10.68 | [10.16, 11.14] | 5.83 | 21.28 |
| svd | 7.21 | [6.82, 7.62] | 3.96 | 12.89 |
| ppmi | 6.62 | [6.24, 7.04] | 3.69 | 11.89 |
| svd_vanilla | 6.19 | [5.79, 6.58] | 3.40 | 10.39 |
| sgns_vanilla | 6.16 | [5.76, 6.55] | 3.92 | 10.45 |
| bert_avg | 6.07 | [5.71, 6.45] | 3.44 | 11.76 |
| freq | 5.90 | [5.56, 6.22] | 2.53 | 12.52 |
| ppmi_vanilla | 5.80 | [5.46, 6.14] | 2.33 | 12.00 |
| bge | 4.83 | [4.55, 5.10] | 1.26 | 11.62 |
| bge_vanilla | 4.47 | [4.25, 4.71] | 1.01 | 10.55 |
| bert_vanilla | 3.66 | [3.39, 3.93] | 1.49 | 8.18 |

## Paired comparison with `sgns`

| Model | ΔMRR (model − ref) | p (paired bootstrap) |
|---|---|---|
| pair-freq | +20.28 | < 0.001 |
| svd | -3.47 | < 0.001 |
| ppmi | -4.05 | < 0.001 |
| svd_vanilla | -4.49 | < 0.001 |
| sgns_vanilla | -4.52 | < 0.001 |
| bert_avg | -4.61 | < 0.001 |
| freq | -4.78 | < 0.001 |
| ppmi_vanilla | -4.87 | < 0.001 |
| bge | -5.85 | < 0.001 |
| bge_vanilla | -6.20 | < 0.001 |
| bert_vanilla | -7.02 | < 0.001 |

### All pairs of models (ΔMRR row − column, * = p < 0.05)

| | pair-freq | sgns | svd | ppmi | svd_vanilla | sgns_vanilla | bert_avg | freq | ppmi_vanilla | bge | bge_vanilla | bert_vanilla |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pair-freq | · | +20.28* | +23.75* | +24.33* | +24.76* | +24.80* | +24.89* | +25.05* | +25.15* | +26.13* | +26.48* | +27.30* |
| sgns | -20.28* | · | +3.47* | +4.05* | +4.49* | +4.52* | +4.61* | +4.78* | +4.87* | +5.85* | +6.20* | +7.02* |
| svd | -23.75* | -3.47* | · | +0.58* | +1.01* | +1.05* | +1.14* | +1.31* | +1.40* | +2.38* | +2.73* | +3.55* |
| ppmi | -24.33* | -4.05* | -0.58* | · | +0.43* | +0.46* | +0.56* | +0.72* | +0.82* | +1.80* | +2.15* | +2.97* |
| svd_vanilla | -24.76* | -4.49* | -1.01* | -0.43* | · | +0.03 | +0.13 | +0.29 | +0.39* | +1.37* | +1.72* | +2.53* |
| sgns_vanilla | -24.80* | -4.52* | -1.05* | -0.46* | -0.03 | · | +0.09 | +0.26 | +0.35 | +1.33* | +1.69* | +2.50* |
| bert_avg | -24.89* | -4.61* | -1.14* | -0.56* | -0.13 | -0.09 | · | +0.17 | +0.26 | +1.24* | +1.59* | +2.41* |
| freq | -25.05* | -4.78* | -1.31* | -0.72* | -0.29 | -0.26 | -0.17 | · | +0.10 | +1.07* | +1.43* | +2.24* |
| ppmi_vanilla | -25.15* | -4.87* | -1.40* | -0.82* | -0.39* | -0.35 | -0.26 | -0.10 | · | +0.98* | +1.33* | +2.15* |
| bge | -26.13* | -5.85* | -2.38* | -1.80* | -1.37* | -1.33* | -1.24* | -1.07* | -0.98* | · | +0.35* | +1.17* |
| bge_vanilla | -26.48* | -6.20* | -2.73* | -2.15* | -1.72* | -1.69* | -1.59* | -1.43* | -1.33* | -0.35* | · | +0.82* |
| bert_vanilla | -27.30* | -7.02* | -3.55* | -2.97* | -2.53* | -2.50* | -2.41* | -2.24* | -2.15* | -1.17* | -0.82* | · |

## Seen vs unseen pairs

A pair is *seen* when the same (source, target) appears in train: 6794 seen (67.0%), 3341 unseen.

| Model | Seen MRR | Seen H@1 | Seen H@10 | n | Unseen MRR | Unseen H@1 | Unseen H@10 | n |
|---|---|---|---|---|---|---|---|---|
| pair-freq | 45.80 | 29.94 | 79.20 | 6794 | 0.77 | 0.00 | 1.08 | 3341 |
| sgns | 14.55 | 8.35 | 28.67 | 6794 | 2.81 | 0.72 | 6.26 | 3341 |
| svd | 9.67 | 5.62 | 17.07 | 6794 | 2.20 | 0.57 | 4.37 | 3341 |
| ppmi | 8.79 | 5.25 | 15.50 | 6794 | 2.22 | 0.51 | 4.55 | 3341 |
| svd_vanilla | 8.33 | 4.86 | 13.69 | 6794 | 1.84 | 0.45 | 3.68 | 3341 |
| sgns_vanilla | 8.42 | 5.65 | 13.73 | 6794 | 1.56 | 0.39 | 3.77 | 3341 |
| bert_avg | 7.95 | 4.83 | 14.81 | 6794 | 2.24 | 0.63 | 5.57 | 3341 |
| freq | 8.01 | 3.64 | 17.06 | 6794 | 1.61 | 0.27 | 3.29 | 3341 |
| ppmi_vanilla | 7.55 | 3.18 | 15.66 | 6794 | 2.26 | 0.60 | 4.55 | 3341 |
| bge | 5.98 | 1.56 | 14.56 | 6794 | 2.48 | 0.66 | 5.66 | 3341 |
| bge_vanilla | 5.40 | 1.13 | 12.95 | 6794 | 2.60 | 0.75 | 5.66 | 3341 |
| bert_vanilla | 4.53 | 1.96 | 10.01 | 6794 | 1.89 | 0.54 | 4.46 | 3341 |

## By source frequency in train (MRR)

| Model | never a source in train (n=171) | 1–9 (n=1197) | 10–99 (n=3644) | ≥ 100 (n=5123) |
|---|---|---|---|---|
| pair-freq | 1.37 | 17.13 | 30.36 | 35.59 |
| sgns | 4.13 | 6.41 | 9.89 | 12.45 |
| svd | 3.11 | 3.74 | 7.32 | 8.07 |
| ppmi | 4.13 | 4.16 | 6.92 | 7.07 |
| svd_vanilla | 2.84 | 3.05 | 5.46 | 7.56 |
| sgns_vanilla | 1.87 | 2.40 | 4.79 | 8.16 |
| bert_avg | 4.80 | 3.48 | 6.09 | 6.70 |
| freq | 1.37 | 2.47 | 2.95 | 8.95 |
| ppmi_vanilla | 3.52 | 4.11 | 6.54 | 5.75 |
| bge | 6.05 | 4.25 | 5.83 | 4.21 |
| bge_vanilla | 6.29 | 4.79 | 5.21 | 3.82 |
| bert_vanilla | 3.26 | 3.35 | 4.89 | 2.87 |

## Examples: top-5 suggestions

Bold = suggestion that appears as a substitution of this source in train.

| Source | sgns | svd | ppmi | bge | bert_avg | most frequent targets in train |
|---|---|---|---|---|---|---|
| butter | **margarine**, **unsalted_butter**, **milk**, **salted_butter**, **egg** | **milk**, **egg**, **margarine**, vanilla_extract, **pecan** | **egg**, vanilla_extract, **salt**, **milk**, **all_purpose_flour** | **buttermilk**, **fat**, sweet_butter, **cheese**, apple_butter | **milk**, sugar, **cream**, **honey**, lemon_butter | olive_oil, margarine, oil, coconut_oil, canola_oil |
| sugar | **granulated_sugar**, **powdered_sugar**, **white_sugar**, superfine_sugar, **light_brown_sugar** | **granulated_sugar**, **powdered_sugar**, egg_yolk, vanilla_extract, **egg_white** | vanilla_extract, unsalted_butter, **granulated_sugar**, egg_yolk, **powdered_sugar** | **fructose**, fine_sugar, **raw_sugar**, **salt**, **ice** | **honey**, **butter**, sugar_syrup, candy, chocolate | honey, stevia, brown_sugar, maple_syrup, agave_nectar |
| milk | **whole_milk**, **butter**, **egg**, **evaporated_milk**, **skim_milk** | **butter**, **egg**, margarine, **cream_cheese**, **vanilla_extract** | **egg**, **butter**, salt, **vanilla_extract**, **baking_powder** | cheese, **whole_milk**, **sweet_milk**, **meat**, **yoghurt** | **cream**, **butter**, **rice_milk**, juice, **sweet_milk** | buttermilk, water, heavy_cream, cream, half_and_half |
| egg | **egg_white**, **milk**, **egg_yolk**, **baking_powder**, **vanilla_extract** | **vanilla_extract**, **baking_powder**, all_purpose_flour, baking_soda, **milk** | **baking_powder**, all_purpose_flour, **vanilla_extract**, baking_soda, **salt** | **egg_yolk**, **chicken**, **egg_white**, fish, eggplant | egg_wash, egg_bread, **egg_substitute**, **seed**, **milk** | egg_white, egg_substitute, applesauce, water, banana |
| sour_cream | **low_fat_sour_cream**, **cream_cheese**, small_curd_cottage_cheese, shredded_cheddar_cheese, cooking_spray | shredded_cheddar_cheese, **cream_cheese**, monterey_jack_cheese, **salsa**, flour_tortilla | shredded_cheddar_cheese, monterey_jack_cheese, **salsa**, taco_seasoning_mix, refried_bean | **sour_milk**, sweet_cream, sour_cherry, fresh_cream, whipping_cream | **whipped_cream**, **sour_milk**, sweet_cream, fresh_cream, chocolate_whipped_cream | yogurt, plain_yogurt, greek_yogurt, yoghurt, cream_cheese |
| chicken_broth | low_sodium_chicken_broth, **chicken_stock**, **vegetable_broth**, **beef_broth**, **chicken_bouillon** | salt_and_pepper, celery, garlic, dried_thyme, ground_black_pepper | celery, salt_and_pepper, **onion**, dry_parsley_flake, **diced_tomato** | hot_chicken_broth, **meat_broth**, **beef_broth**, canned_chicken_broth, **turkey_broth** | hot_chicken_broth, **turkey_broth**, rich_chicken_broth, **pork_broth**, instant_chicken_broth | vegetable_broth, water, beef_broth, vegetable_stock, chicken_stock |
| white_wine | dry_white_wine, **red_wine**, dry_red_wine, dry_vermouth, wine | parsley, dry_white_wine, leek, shallot, olive_oil | parsley, shallot, fish_stock, dry_white_wine, **chicken_stock** | sweet_white_wine, wine, sparkling_white_wine, **red_wine**, sparkling_wine | **red_wine**, dry_white_wine, sparkling_white_wine, sweet_white_wine, sparkling_wine | chicken_broth, apple_juice, chicken_stock, water, vermouth |
| walnut | **pecan**, nut, **black_walnut**, walnut_half, walnut_piece | **pecan**, ground_cinnamon, white_sugar, vanilla_extract, baking_soda | **pecan**, white_sugar, ground_cinnamon, baking_soda, vanilla_extract | **black_walnut**, ground_walnut, walnut_oil, walnut_meat, california_walnut | walnut_oil, walnut_piece, **black_walnut**, walnut_half, walnut_meat | pecan, almond, raisin, chocolate_chip, sunflower_seed |
