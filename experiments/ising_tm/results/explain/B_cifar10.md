# Explanations of test predictions: B_cifar10

cifar10, 500 clauses per class, path B, 30 epochs, seed 0. Coupled: diversity at strength 1. Test accuracy at the last epoch: uncoupled 44.94 %, coupled 46.06 %; they disagree on 5091 of 10000 test examples. The last two examples below are the first two disagreements.

Class sums are listed in class order. A clause votes for its class (positive polarity) or against it (negative polarity). Literal names: `p<row>_<column>` with a channel prefix; `NOT` means the bit must be off. Figure: `figures/explain/B_cifar10.png`.

## Test example 0, true class: cat

**uncoupled** predicts **bird** (wrong). Class sums: [-2, -2, 0, 0, 0, 0, -3, -2, -1, 0]. 18 clauses fire in total; for the predicted class 0 vote for it and 0 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.


**coupled** predicts **dog** (wrong). Class sums: [-1, -6, 0, 0, 0, 2, -1, -4, -2, -1]. 19 clauses fire in total; for the predicted class 2 vote for it and 0 against. The clauses voting for it rest on 38 bits that are on and 86 bits that are off.

- clause 2606 (+1): `IF c0_p6_16 AND c0_p7_17 AND c0_p10_15 AND c0_p11_14 AND c0_p11_19 AND c0_p18_10 AND c0_p19_9 AND c0_p22_13 AND ... (54 literals)`
- clause 2672 (+1): `IF c0_p8_19 AND c0_p13_1 AND c0_p14_2 AND c0_p17_1 AND c3_p28_11 AND c3_p30_6 AND c6_p18_14 AND c6_p20_1 AND ... (70 literals)`

## Test example 1, true class: ship

**uncoupled** predicts **truck** (wrong). Class sums: [0, -1, -5, -9, -6, -5, -6, -1, 2, 3]. 40 clauses fire in total; for the predicted class 3 vote for it and 0 against. The clauses voting for it rest on 29 bits that are on and 12 bits that are off.

- clause 4544 (+1): `IF c0_p16_15 AND c0_p17_15 AND c0_p31_22 AND c0_p31_23 AND c0_p31_26 AND c0_p31_27 AND c0_p31_28 AND c3_p31_22 AND ... (18 literals)`
- clause 4548 (+1): `IF c0_p17_16 AND c0_p28_0 AND c0_p31_31 AND c6_p28_0 AND NOT c0_p26_8 AND NOT c3_p26_8`
- clause 4742 (+1): `IF c3_p0_21 AND c6_p0_2 AND c6_p12_7 AND c6_p14_5 AND c6_p14_12 AND c6_p15_12 AND c7_p0_19 AND c7_p12_4 AND ... (17 literals)`

**coupled** predicts **truck** (wrong). Class sums: [-1, 0, -4, -7, -7, -8, -7, -6, 1, 2]. 51 clauses fire in total; for the predicted class 2 vote for it and 0 against. The clauses voting for it rest on 55 bits that are on and 15 bits that are off.

- clause 4661 (+1): `IF c0_p31_28 AND c0_p31_29 AND c0_p31_30 AND c3_p0_18 AND c3_p1_29 AND c3_p31_31 AND c6_p8_23 AND c6_p31_28 AND ... (14 literals)`
- clause 4724 (+1): `IF c0_p0_22 AND c0_p2_14 AND c0_p6_1 AND c0_p9_6 AND c0_p10_4 AND c0_p11_29 AND c0_p19_4 AND c1_p6_6 AND ... (56 literals)`

## Test example 2, true class: ship

**uncoupled** predicts **airplane** (wrong). Class sums: [3, 1, -4, -3, -4, -4, -6, -3, 2, 2]. 38 clauses fire in total; for the predicted class 3 vote for it and 0 against. The clauses voting for it rest on 244 bits that are on and 284 bits that are off.

- clause 139 (+1): `IF c0_p6_12 AND c3_p0_5 AND c3_p0_6 AND c3_p1_5 AND c3_p1_6 AND c3_p1_7 AND c3_p1_10 AND c3_p1_12 AND ... (183 literals)`
- clause 181 (+1): `IF c3_p0_3 AND c3_p0_5 AND c3_p0_25 AND c3_p0_26 AND c3_p0_27 AND c3_p1_1 AND c3_p1_2 AND c3_p1_26 AND ... (177 literals)`
- clause 211 (+1): `IF c0_p0_4 AND c0_p0_5 AND c0_p0_6 AND c0_p0_7 AND c0_p0_8 AND c0_p0_10 AND c0_p0_11 AND c0_p0_15 AND ... (251 literals)`

**coupled** predicts **airplane** (wrong). Class sums: [4, -1, -4, -6, -6, -3, -8, -4, 2, 3]. 53 clauses fire in total; for the predicted class 5 vote for it and 1 against. The clauses voting for it rest on 217 bits that are on and 207 bits that are off.

- clause 11 (+1): `IF c0_p18_24 AND c0_p18_25 AND c3_p1_30 AND c3_p2_17 AND c3_p4_28 AND c3_p5_27 AND c3_p6_16 AND c3_p6_18 AND ... (83 literals)`
- clause 181 (+1): `IF c0_p9_19 AND c0_p10_17 AND c0_p10_21 AND c0_p18_26 AND c3_p1_2 AND c3_p2_14 AND c3_p3_1 AND c3_p3_10 AND ... (90 literals)`
- clause 203 (+1): `IF c0_p15_8 AND c3_p2_8 AND c3_p2_10 AND c3_p5_11 AND c3_p15_0 AND c3_p15_11 AND c3_p16_13 AND c3_p16_24 AND ... (65 literals)`

## Test example 3, true class: airplane

**uncoupled** predicts **airplane** (correct). Class sums: [0, -1, -3, -2, -1, -4, -3, -2, -1, 0]. 23 clauses fire in total; for the predicted class 0 vote for it and 0 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.


**coupled** predicts **airplane** (correct). Class sums: [0, 0, -4, -4, -3, -7, -6, -5, -1, -1]. 39 clauses fire in total; for the predicted class 0 vote for it and 0 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.


## Test example 4, true class: frog

**uncoupled** predicts **cat** (wrong). Class sums: [-8, -10, -3, 1, 0, -5, 0, -5, -6, -7]. 57 clauses fire in total; for the predicted class 2 vote for it and 1 against. The clauses voting for it rest on 71 bits that are on and 124 bits that are off.

- clause 1548 (+1): `IF c0_p10_16 AND c0_p11_11 AND c0_p11_14 AND c0_p11_16 AND c0_p11_18 AND c0_p12_11 AND c0_p12_12 AND c0_p12_13 AND ... (149 literals)`
- clause 1674 (+1): `IF c0_p13_14 AND c0_p16_14 AND c0_p17_12 AND c0_p17_14 AND c0_p18_17 AND c0_p19_16 AND c0_p19_17 AND c0_p19_18 AND ... (52 literals)`
- clause 1811 (-1): `IF c0_p22_0 AND c0_p24_11 AND c3_p9_18 AND c3_p10_16 AND c3_p11_6 AND c3_p11_13 AND c3_p11_16 AND c3_p18_0 AND ... (46 literals)`

**coupled** predicts **cat** (wrong). Class sums: [-7, -12, -3, 0, -1, -5, 0, -4, -7, -8]. 69 clauses fire in total; for the predicted class 0 vote for it and 0 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.


## Test example 5, true class: frog

**uncoupled** predicts **frog** (correct). Class sums: [-4, -3, -2, -3, 0, -7, 3, -5, -8, -1]. 58 clauses fire in total; for the predicted class 3 vote for it and 0 against. The clauses voting for it rest on 47 bits that are on and 613 bits that are off.

- clause 3008 (+1): `IF c0_p0_12 AND c0_p1_12 AND c0_p3_31 AND c0_p8_17 AND c0_p10_15 AND c0_p10_20 AND c0_p11_13 AND c0_p11_15 AND ... (315 literals)`
- clause 3011 (+1): `IF c0_p0_8 AND c0_p6_15 AND c0_p7_22 AND c0_p7_23 AND c0_p8_28 AND c3_p4_4 AND c3_p14_18 AND c3_p16_15 AND ... (99 literals)`
- clause 3032 (+1): `IF c0_p10_18 AND c0_p10_19 AND c0_p11_14 AND c0_p12_16 AND c0_p12_20 AND c0_p13_20 AND c0_p13_21 AND c0_p14_16 AND ... (300 literals)`

**coupled** predicts **frog** (correct). Class sums: [-6, -4, 1, 1, -4, -4, 5, -8, -9, -6]. 64 clauses fire in total; for the predicted class 6 vote for it and 1 against. The clauses voting for it rest on 99 bits that are on and 366 bits that are off.

- clause 3012 (+1): `IF c0_p8_14 AND c0_p12_25 AND c0_p16_13 AND c1_p8_19 AND c3_p6_21 AND c3_p9_13 AND c3_p12_11 AND c3_p19_28 AND ... (49 literals)`
- clause 3075 (+1): `IF c0_p7_16 AND c0_p8_16 AND c0_p10_17 AND c0_p11_13 AND c0_p11_14 AND c0_p11_18 AND c0_p11_22 AND c0_p12_13 AND ... (101 literals)`
- clause 3088 (+1): `IF c0_p11_15 AND c0_p12_12 AND c0_p13_19 AND c0_p14_18 AND c0_p15_16 AND c0_p18_12 AND c0_p18_13 AND c3_p12_13 AND ... (103 literals)`

## Test example 7, true class: frog

**uncoupled** predicts **cat** (wrong). Class sums: [-3, -9, -3, 1, 0, -6, 0, -3, -9, -7]. 49 clauses fire in total; for the predicted class 1 vote for it and 0 against. The clauses voting for it rest on 11 bits that are on and 86 bits that are off.

- clause 1696 (+1): `IF c0_p21_16 AND c0_p23_13 AND c0_p23_14 AND c0_p24_16 AND c0_p24_17 AND c0_p24_18 AND c0_p25_16 AND c0_p26_17 AND ... (97 literals)`

**coupled** predicts **deer** (wrong). Class sums: [-4, -3, -4, -1, 0, -5, -3, -4, -5, -9]. 60 clauses fire in total; for the predicted class 0 vote for it and 0 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.


## Test example 8, true class: cat

**uncoupled** predicts **cat** (correct). Class sums: [-6, -8, -1, 0, -2, -4, -6, -3, -5, -7]. 46 clauses fire in total; for the predicted class 0 vote for it and 0 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.


**coupled** predicts **bird** (wrong). Class sums: [-4, -12, -1, -1, -1, -4, -3, -6, -9, -7]. 50 clauses fire in total; for the predicted class 0 vote for it and 1 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.

- clause 1280 (-1): `IF c0_p16_27 AND c0_p17_26 AND c0_p17_27 AND c0_p19_18 AND c1_p16_13 AND c1_p16_14 AND c1_p16_17 AND c4_p16_13 AND ... (18 literals)`

