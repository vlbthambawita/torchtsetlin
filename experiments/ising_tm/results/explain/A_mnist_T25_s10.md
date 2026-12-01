# Explanations of test predictions: A_mnist_T25_s10

mnist, 200 clauses per class, path A, 30 epochs, seed 0. Coupled: diversity at strength 0.1. Test accuracy at the last epoch: uncoupled 93.09 %, coupled 94.55 %; they disagree on 579 of 10000 test examples. The last two examples below are the first two disagreements.

Class sums are listed in class order. A clause votes for its class (positive polarity) or against it (negative polarity). Literal names: `p<row>_<column>`; `NOT` means the bit must be off. Figure: `figures/explain/A_mnist_T25_s10.png`.

## Test example 0, true class: 7

**uncoupled** predicts **7** (correct). Class sums: [-27, -23, -22, -20, -28, -25, -29, 61, -22, -18]. 275 clauses fire in total; for the predicted class 61 vote for it and 0 against. The clauses voting for it rest on 26 bits that are on and 647 bits that are off.

- clause 1401 (+1): `IF p9_16 AND NOT p0_0 AND NOT p0_1 AND NOT p0_2 AND NOT p0_4 AND NOT p0_5 AND NOT p0_6 AND NOT p0_7 AND ... (340 literals)`
- clause 1402 (+1): `IF p16_17 AND NOT p0_1 AND NOT p0_3 AND NOT p0_4 AND NOT p0_6 AND NOT p0_9 AND NOT p0_12 AND NOT p0_13 AND ... (213 literals)`
- clause 1403 (+1): `IF p8_12 AND p8_13 AND p8_15 AND NOT p0_1 AND NOT p0_3 AND NOT p0_4 AND NOT p0_5 AND NOT p0_6 AND ... (246 literals)`

**coupled** predicts **7** (correct). Class sums: [-24, -22, -23, -24, -21, -20, -24, 18, -27, -15]. 226 clauses fire in total; for the predicted class 18 vote for it and 0 against. The clauses voting for it rest on 59 bits that are on and 644 bits that are off.

- clause 1406 (+1): `IF p8_8 AND p8_9 AND p8_10 AND p8_11 AND p8_12 AND p8_13 AND NOT p0_18 AND NOT p0_24 AND ... (106 literals)`
- clause 1415 (+1): `IF p9_19 AND p9_20 AND NOT p0_2 AND NOT p0_3 AND NOT p0_6 AND NOT p0_9 AND NOT p0_12 AND NOT p0_13 AND ... (297 literals)`
- clause 1427 (+1): `IF p8_13 AND p8_14 AND p9_16 AND p9_17 AND NOT p0_4 AND NOT p0_6 AND NOT p0_8 AND NOT p0_17 AND ... (129 literals)`

## Test example 1, true class: 2

**uncoupled** predicts **2** (correct). Class sums: [-1, -1, 4, 0, -2, -4, -1, -5, -2, -3]. 23 clauses fire in total; for the predicted class 4 vote for it and 0 against. The clauses voting for it rest on 7 bits that are on and 454 bits that are off.

- clause 448 (+1): `IF p5_12 AND p5_13 AND p5_14 AND p17_11 AND NOT p0_1 AND NOT p0_2 AND NOT p0_5 AND NOT p0_7 AND ... (200 literals)`
- clause 449 (+1): `IF p20_11 AND p20_12 AND NOT p0_1 AND NOT p0_2 AND NOT p0_3 AND NOT p0_4 AND NOT p0_6 AND NOT p0_7 AND ... (314 literals)`
- clause 454 (+1): `IF NOT p0_1 AND NOT p0_2 AND NOT p0_3 AND NOT p0_4 AND NOT p0_8 AND NOT p0_9 AND NOT p0_10 AND NOT p0_11 AND ... (218 literals)`

**coupled** predicts **2** (correct). Class sums: [-1, -4, 6, -1, -8, 1, 4, -11, -8, -10]. 74 clauses fire in total; for the predicted class 8 vote for it and 2 against. The clauses voting for it rest on 21 bits that are on and 213 bits that are off.

- clause 428 (+1): `IF p5_14 AND p5_15 AND NOT p0_8 AND NOT p1_3 AND NOT p2_20 AND NOT p3_19 AND NOT p3_21 AND NOT p5_4 AND ... (54 literals)`
- clause 429 (+1): `IF p4_12 AND NOT p0_8 AND NOT p0_15 AND NOT p1_15 AND NOT p1_17 AND NOT p1_23 AND NOT p1_25 AND NOT p2_7 AND ... (109 literals)`
- clause 450 (+1): `IF p14_13 AND p21_16 AND NOT p12_19 AND NOT p13_18 AND NOT p14_18 AND NOT p15_17 AND NOT p15_18 AND NOT p16_16 AND ... (12 literals)`

## Test example 2, true class: 1

**uncoupled** predicts **1** (correct). Class sums: [-56, 51, -29, -34, -25, -34, -32, -35, -29, -42]. 493 clauses fire in total; for the predicted class 56 vote for it and 5 against. The clauses voting for it rest on 27 bits that are on and 711 bits that are off.

- clause 200 (+1): `IF p17_13 AND p18_13 AND p19_13 AND NOT p0_10 AND NOT p0_12 AND NOT p0_13 AND NOT p0_14 AND NOT p0_15 AND ... (223 literals)`
- clause 205 (+1): `IF p15_14 AND p16_14 AND NOT p0_0 AND NOT p0_4 AND NOT p0_17 AND NOT p0_21 AND NOT p0_22 AND NOT p0_25 AND ... (153 literals)`
- clause 206 (+1): `IF NOT p0_6 AND NOT p0_8 AND NOT p0_9 AND NOT p0_12 AND NOT p0_13 AND NOT p0_14 AND NOT p0_15 AND NOT p0_18 AND ... (296 literals)`

**coupled** predicts **1** (correct). Class sums: [-44, 18, -23, -30, -24, -24, -29, -24, -20, -22]. 292 clauses fire in total; for the predicted class 18 vote for it and 0 against. The clauses voting for it rest on 37 bits that are on and 703 bits that are off.

- clause 201 (+1): `IF p5_16 AND p6_16 AND p7_16 AND p8_15 AND p8_16 AND p9_15 AND p10_16 AND p11_15 AND ... (52 literals)`
- clause 204 (+1): `IF p13_15 AND p15_14 AND p16_14 AND NOT p0_1 AND NOT p0_2 AND NOT p0_3 AND NOT p0_5 AND NOT p0_7 AND ... (438 literals)`
- clause 206 (+1): `IF p6_16 AND p7_16 AND p8_15 AND p8_16 AND p9_15 AND p10_15 AND p11_15 AND p12_14 AND ... (576 literals)`

## Test example 3, true class: 0

**uncoupled** predicts **0** (correct). Class sums: [48, -46, -23, -27, -33, -24, -23, -35, -32, -34]. 333 clauses fire in total; for the predicted class 48 vote for it and 0 against. The clauses voting for it rest on 55 bits that are on and 574 bits that are off.

- clause 1 (+1): `IF p21_9 AND p22_10 AND NOT p0_0 AND NOT p0_1 AND NOT p0_4 AND NOT p0_8 AND NOT p0_9 AND NOT p0_10 AND ... (295 literals)`
- clause 2 (+1): `IF p6_12 AND NOT p0_0 AND NOT p0_1 AND NOT p0_2 AND NOT p0_3 AND NOT p0_4 AND NOT p0_5 AND NOT p0_6 AND ... (336 literals)`
- clause 3 (+1): `IF p12_9 AND p13_9 AND p14_8 AND p15_8 AND p16_7 AND p18_7 AND p19_7 AND NOT p0_1 AND ... (381 literals)`

**coupled** predicts **0** (correct). Class sums: [15, -23, -14, -13, -17, -11, -7, -16, -21, -24]. 167 clauses fire in total; for the predicted class 16 vote for it and 1 against. The clauses voting for it rest on 104 bits that are on and 546 bits that are off.

- clause 21 (+1): `IF p9_19 AND p10_19 AND p11_10 AND p11_20 AND p12_20 AND p13_9 AND p13_20 AND p14_9 AND ... (22 literals)`
- clause 25 (+1): `IF p7_12 AND p7_13 AND p7_14 AND p8_11 AND p8_12 AND p8_13 AND p9_10 AND p9_11 AND ... (28 literals)`
- clause 28 (+1): `IF p7_14 AND p7_15 AND p7_16 AND p8_17 AND p8_18 AND p12_21 AND p18_8 AND p19_8 AND ... (78 literals)`

## Test example 4, true class: 4

**uncoupled** predicts **4** (correct). Class sums: [-27, -37, -24, -45, 42, -28, -38, -21, -29, -15]. 324 clauses fire in total; for the predicted class 47 vote for it and 5 against. The clauses voting for it rest on 15 bits that are on and 604 bits that are off.

- clause 801 (+1): `IF p16_17 AND NOT p0_0 AND NOT p0_2 AND NOT p0_6 AND NOT p0_8 AND NOT p0_10 AND NOT p0_11 AND NOT p0_12 AND ... (289 literals)`
- clause 802 (+1): `IF NOT p0_2 AND NOT p0_3 AND NOT p0_5 AND NOT p0_8 AND NOT p0_9 AND NOT p0_10 AND NOT p0_11 AND NOT p0_12 AND ... (287 literals)`
- clause 806 (+1): `IF NOT p0_3 AND NOT p0_4 AND NOT p0_5 AND NOT p0_8 AND NOT p0_9 AND NOT p0_10 AND NOT p0_11 AND NOT p0_12 AND ... (315 literals)`

**coupled** predicts **4** (correct). Class sums: [-12, -22, -14, -26, 27, -14, -15, -10, -20, -4]. 178 clauses fire in total; for the predicted class 27 vote for it and 0 against. The clauses voting for it rest on 49 bits that are on and 637 bits that are off.

- clause 804 (+1): `IF p17_16 AND NOT p0_1 AND NOT p0_3 AND NOT p0_4 AND NOT p0_5 AND NOT p0_7 AND NOT p0_19 AND NOT p0_22 AND ... (156 literals)`
- clause 805 (+1): `IF p15_7 AND p15_8 AND p16_7 AND p16_8 AND p16_9 AND p16_10 AND p16_11 AND p16_12 AND ... (44 literals)`
- clause 812 (+1): `IF NOT p0_5 AND NOT p0_21 AND NOT p1_7 AND NOT p1_16 AND NOT p3_22 AND NOT p4_20 AND NOT p5_0 AND NOT p5_23 AND ... (88 literals)`

## Test example 5, true class: 1

**uncoupled** predicts **1** (correct). Class sums: [-58, 45, -35, -29, -29, -41, -50, -26, -19, -32]. 478 clauses fire in total; for the predicted class 50 vote for it and 5 against. The clauses voting for it rest on 37 bits that are on and 699 bits that are off.

- clause 200 (+1): `IF p17_13 AND p18_13 AND p19_13 AND NOT p0_10 AND NOT p0_12 AND NOT p0_13 AND NOT p0_14 AND NOT p0_15 AND ... (223 literals)`
- clause 206 (+1): `IF NOT p0_6 AND NOT p0_8 AND NOT p0_9 AND NOT p0_12 AND NOT p0_13 AND NOT p0_14 AND NOT p0_15 AND NOT p0_18 AND ... (296 literals)`
- clause 208 (+1): `IF p11_14 AND p12_14 AND p14_14 AND p15_14 AND NOT p0_0 AND NOT p0_6 AND NOT p0_7 AND NOT p0_8 AND ... (218 literals)`

**coupled** predicts **1** (correct). Class sums: [-43, 25, -26, -27, -23, -30, -37, -24, -21, -25]. 303 clauses fire in total; for the predicted class 25 vote for it and 0 against. The clauses voting for it rest on 55 bits that are on and 691 bits that are off.

- clause 201 (+1): `IF p5_16 AND p6_16 AND p7_16 AND p8_15 AND p8_16 AND p9_15 AND p10_16 AND p11_15 AND ... (52 literals)`
- clause 204 (+1): `IF p13_15 AND p15_14 AND p16_14 AND NOT p0_1 AND NOT p0_2 AND NOT p0_3 AND NOT p0_5 AND NOT p0_7 AND ... (438 literals)`
- clause 206 (+1): `IF p6_16 AND p7_16 AND p8_15 AND p8_16 AND p9_15 AND p10_15 AND p11_15 AND p12_14 AND ... (576 literals)`

## Test example 8, true class: 5

**uncoupled** predicts **5** (correct). Class sums: [-6, -8, -2, -7, -1, 1, -3, -6, 0, -4]. 42 clauses fire in total; for the predicted class 3 vote for it and 2 against. The clauses voting for it rest on 5 bits that are on and 279 bits that are off.

- clause 1037 (+1): `IF p6_16 AND p10_9 AND NOT p0_2 AND NOT p0_6 AND NOT p0_12 AND NOT p0_17 AND NOT p0_18 AND NOT p0_22 AND ... (129 literals)`
- clause 1073 (+1): `IF p7_19 AND p20_15 AND NOT p0_1 AND NOT p0_3 AND NOT p0_6 AND NOT p0_7 AND NOT p0_8 AND NOT p0_9 AND ... (147 literals)`
- clause 1092 (+1): `IF p19_16 AND NOT p0_4 AND NOT p1_18 AND NOT p1_19 AND NOT p2_15 AND NOT p2_19 AND NOT p3_3 AND NOT p3_9 AND ... (70 literals)`

**coupled** predicts **2** (wrong). Class sums: [-3, -5, 1, -4, 0, 0, -4, -3, -3, -3]. 42 clauses fire in total; for the predicted class 1 vote for it and 0 against. The clauses voting for it rest on 2 bits that are on and 22 bits that are off.

- clause 412 (+1): `IF p5_17 AND p17_13 AND NOT p2_17 AND NOT p3_12 AND NOT p4_9 AND NOT p4_11 AND NOT p5_8 AND NOT p5_9 AND ... (24 literals)`

## Test example 18, true class: 3

**uncoupled** predicts **2** (wrong). Class sums: [-4, -3, 0, -1, 0, -2, -2, -1, 0, -3]. 16 clauses fire in total; for the predicted class 0 vote for it and 0 against. The clauses voting for it rest on 0 bits that are on and 0 bits that are off.


**coupled** predicts **3** (correct). Class sums: [-7, -7, 0, 6, -1, -2, -1, -4, 0, -7]. 37 clauses fire in total; for the predicted class 6 vote for it and 0 against. The clauses voting for it rest on 19 bits that are on and 172 bits that are off.

- clause 601 (+1): `IF p12_13 AND p12_14 AND p13_11 AND p13_12 AND p22_14 AND NOT p0_0 AND NOT p0_7 AND NOT p0_20 AND ... (114 literals)`
- clause 616 (+1): `IF NOT p0_3 AND NOT p1_12 AND NOT p3_0 AND NOT p5_18 AND NOT p5_19 AND NOT p6_19 AND NOT p7_19 AND NOT p7_20 AND ... (37 literals)`
- clause 621 (+1): `IF p7_8 AND p7_9 AND p7_10 AND p7_11 AND p7_12 AND p7_13 AND NOT p4_11 AND NOT p4_13 AND ... (19 literals)`

