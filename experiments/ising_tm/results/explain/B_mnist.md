# Explanations of test predictions: B_mnist

mnist, 200 clauses per class, path B, 30 epochs, seed 0. Coupled: diversity at strength 0.1. Test accuracy at the last epoch: uncoupled 97.55 %, coupled 97.51 %; they disagree on 253 of 10000 test examples. The last two examples below are the first two disagreements.

Class sums are listed in class order. A clause votes for its class (positive polarity) or against it (negative polarity). Literal names: `p<row>_<column>`; `NOT` means the bit must be off. Figure: `figures/explain/B_mnist.png`.

## Test example 0, true class: 7

**uncoupled** predicts **7** (correct). Class sums: [-10, -8, -8, 0, -15, -6, -23, 20, -14, -5]. 115 clauses fire in total; for the predicted class 20 vote for it and 0 against. The clauses voting for it rest on 22 bits that are on and 237 bits that are off.

- clause 1403 (+1): `IF p8_10 AND p9_11 AND NOT p4_12 AND NOT p4_14 AND NOT p5_10 AND NOT p5_13 AND NOT p5_14 AND NOT p5_15 AND ... (36 literals)`
- clause 1413 (+1): `IF p15_17 AND p15_18 AND NOT p3_12 AND NOT p3_13 AND NOT p4_8 AND NOT p4_9 AND NOT p4_10 AND NOT p4_11 AND ... (55 literals)`
- clause 1414 (+1): `IF p11_18 AND p11_19 AND p12_18 AND NOT p3_11 AND NOT p3_13 AND NOT p4_11 AND NOT p4_12 AND NOT p5_6 AND ... (37 literals)`

**coupled** predicts **7** (correct). Class sums: [-13, -8, -5, -1, -14, -9, -22, 15, -11, -9]. 109 clauses fire in total; for the predicted class 16 vote for it and 1 against. The clauses voting for it rest on 22 bits that are on and 193 bits that are off.

- clause 1407 (+1): `IF p8_11 AND p8_13 AND p8_14 AND p8_15 AND NOT p5_18 AND NOT p6_14 AND NOT p9_23 AND NOT p11_13 AND ... (18 literals)`
- clause 1413 (+1): `IF p15_18 AND NOT p3_10 AND NOT p4_12 AND NOT p4_13 AND NOT p4_14 AND NOT p5_19 AND NOT p7_14 AND NOT p12_23 AND ... (19 literals)`
- clause 1419 (+1): `IF p9_11 AND p9_12 AND NOT p5_5 AND NOT p5_8 AND NOT p5_10 AND NOT p6_13 AND NOT p12_13 AND NOT p13_13 AND ... (19 literals)`

## Test example 1, true class: 2

**uncoupled** predicts **2** (correct). Class sums: [-6, -1, 11, -2, -7, 0, 0, -9, -2, -12]. 50 clauses fire in total; for the predicted class 11 vote for it and 0 against. The clauses voting for it rest on 27 bits that are on and 146 bits that are off.

- clause 407 (+1): `IF p17_10 AND p19_9 AND p19_10 AND NOT p2_19 AND NOT p3_21 AND NOT p4_21 AND NOT p4_22 AND NOT p4_23 AND ... (37 literals)`
- clause 409 (+1): `IF NOT p2_18 AND NOT p2_19 AND NOT p3_23 AND NOT p8_2 AND NOT p8_25 AND NOT p9_24 AND NOT p10_23 AND NOT p11_22 AND ... (37 literals)`
- clause 415 (+1): `IF p17_9 AND p17_10 AND p20_18 AND NOT p2_19 AND NOT p4_22 AND NOT p4_23 AND NOT p6_24 AND NOT p9_24 AND ... (31 literals)`

**coupled** predicts **2** (correct). Class sums: [-5, 1, 11, 1, -7, -4, -1, -8, 0, -19]. 67 clauses fire in total; for the predicted class 11 vote for it and 0 against. The clauses voting for it rest on 23 bits that are on and 80 bits that are off.

- clause 407 (+1): `IF p19_9 AND NOT p6_4 AND NOT p11_21 AND NOT p12_20 AND NOT p13_19 AND NOT p13_20 AND NOT p13_21 AND NOT p14_18 AND ... (14 literals)`
- clause 409 (+1): `IF NOT p8_25 AND NOT p11_22 AND NOT p12_22 AND NOT p13_20 AND NOT p13_21 AND NOT p13_25 AND NOT p14_20 AND NOT p14_21 AND ... (20 literals)`
- clause 416 (+1): `IF p22_12 AND p22_15 AND p22_16 AND NOT p15_23 AND NOT p15_24 AND NOT p16_21 AND NOT p16_22 AND NOT p16_23 AND ... (14 literals)`

## Test example 2, true class: 1

**uncoupled** predicts **1** (correct). Class sums: [-20, 16, -12, -14, -10, -13, -9, -5, -4, -15]. 156 clauses fire in total; for the predicted class 18 vote for it and 2 against. The clauses voting for it rest on 27 bits that are on and 224 bits that are off.

- clause 200 (+1): `IF NOT p3_13 AND NOT p3_18 AND NOT p4_11 AND NOT p4_13 AND NOT p5_10 AND NOT p5_11 AND NOT p6_9 AND NOT p7_9 AND ... (37 literals)`
- clause 208 (+1): `IF p7_16 AND p8_16 AND p9_15 AND p9_16 AND p10_15 AND p10_16 AND p11_14 AND p11_15 AND ... (59 literals)`
- clause 210 (+1): `IF NOT p3_12 AND NOT p3_13 AND NOT p3_14 AND NOT p3_18 AND NOT p4_11 AND NOT p4_13 AND NOT p4_24 AND NOT p5_8 AND ... (50 literals)`

**coupled** predicts **1** (correct). Class sums: [-13, 7, -8, -12, -11, -5, -11, -3, -2, -10]. 118 clauses fire in total; for the predicted class 10 vote for it and 3 against. The clauses voting for it rest on 14 bits that are on and 138 bits that are off.

- clause 201 (+1): `IF p12_16 AND p17_12 AND NOT p6_15 AND NOT p8_14 AND NOT p10_11 AND NOT p10_13 AND NOT p14_20 AND NOT p16_7 AND ... (11 literals)`
- clause 203 (+1): `IF p6_16 AND p7_16 AND NOT p3_12 AND NOT p4_12 AND NOT p5_12 AND NOT p7_22 AND NOT p12_13 AND NOT p12_23 AND ... (20 literals)`
- clause 215 (+1): `IF p13_14 AND NOT p3_14 AND NOT p5_10 AND NOT p5_24 AND NOT p6_10 AND NOT p6_24 AND NOT p7_11 AND NOT p7_24 AND ... (23 literals)`

## Test example 3, true class: 0

**uncoupled** predicts **0** (correct). Class sums: [27, -13, -1, -6, -5, -8, -5, -9, -8, -5]. 91 clauses fire in total; for the predicted class 27 vote for it and 0 against. The clauses voting for it rest on 61 bits that are on and 218 bits that are off.

- clause 4 (+1): `IF p22_13 AND p22_14 AND NOT p5_7 AND NOT p9_25 AND NOT p11_15 AND NOT p11_16 AND NOT p14_16 AND NOT p15_16 AND ... (20 literals)`
- clause 12 (+1): `IF p19_7 AND NOT p3_10 AND NOT p3_11 AND NOT p4_7 AND NOT p4_10 AND NOT p6_5 AND NOT p7_25 AND NOT p10_4 AND ... (23 literals)`
- clause 13 (+1): `IF p14_19 AND p15_18 AND p18_8 AND NOT p2_19 AND NOT p2_20 AND NOT p4_10 AND NOT p5_10 AND NOT p6_9 AND ... (34 literals)`

**coupled** predicts **0** (correct). Class sums: [11, -14, -1, -3, -8, -3, -2, -8, -8, -4]. 84 clauses fire in total; for the predicted class 12 vote for it and 1 against. The clauses voting for it rest on 36 bits that are on and 102 bits that are off.

- clause 4 (+1): `IF p22_13 AND NOT p10_16 AND NOT p11_15 AND NOT p11_16 AND NOT p13_16 AND NOT p14_16 AND NOT p15_16 AND NOT p17_15 AND ... (11 literals)`
- clause 32 (+1): `IF p15_7 AND NOT p2_13 AND NOT p2_14 AND NOT p3_7 AND NOT p3_19 AND NOT p4_6 AND NOT p5_4 AND NOT p7_26 AND ... (27 literals)`
- clause 39 (+1): `IF p14_8 AND p15_8 AND p16_8 AND p18_8 AND p21_10 AND NOT p3_13 AND NOT p11_25`

## Test example 4, true class: 4

**uncoupled** predicts **4** (correct). Class sums: [-12, -6, -11, -11, 15, -10, -12, -7, -12, -2]. 106 clauses fire in total; for the predicted class 16 vote for it and 1 against. The clauses voting for it rest on 17 bits that are on and 245 bits that are off.

- clause 800 (+1): `IF p8_20 AND p9_20 AND p11_19 AND NOT p3_8 AND NOT p3_9 AND NOT p3_12 AND NOT p3_17 AND NOT p4_17 AND ... (22 literals)`
- clause 806 (+1): `IF NOT p2_10 AND NOT p2_11 AND NOT p2_12 AND NOT p2_13 AND NOT p2_23 AND NOT p3_6 AND NOT p3_7 AND NOT p3_8 AND ... (41 literals)`
- clause 811 (+1): `IF p12_19 AND p15_17 AND NOT p2_14 AND NOT p2_15 AND NOT p3_13 AND NOT p3_20 AND NOT p4_18 AND NOT p5_18 AND ... (32 literals)`

**coupled** predicts **4** (correct). Class sums: [-11, -13, -8, -15, 10, -9, -9, -6, -7, 1]. 107 clauses fire in total; for the predicted class 12 vote for it and 2 against. The clauses voting for it rest on 19 bits that are on and 147 bits that are off.

- clause 800 (+1): `IF p8_20 AND p9_20 AND p10_19 AND p11_19 AND p12_19 AND p13_19 AND NOT p4_17 AND NOT p5_17 AND ... (12 literals)`
- clause 806 (+1): `IF p11_9 AND NOT p1_7 AND NOT p3_8 AND NOT p3_9 AND NOT p3_12 AND NOT p4_9 AND NOT p4_16 AND NOT p5_14 AND ... (19 literals)`
- clause 826 (+1): `IF p15_17 AND NOT p2_8 AND NOT p2_22 AND NOT p3_20 AND NOT p4_11 AND NOT p5_12 AND NOT p5_13 AND NOT p6_13 AND ... (21 literals)`

## Test example 5, true class: 1

**uncoupled** predicts **1** (correct). Class sums: [-18, 12, -11, -10, -8, -18, -14, -1, -5, -18]. 159 clauses fire in total; for the predicted class 14 vote for it and 2 against. The clauses voting for it rest on 25 bits that are on and 194 bits that are off.

- clause 200 (+1): `IF NOT p3_13 AND NOT p3_18 AND NOT p4_11 AND NOT p4_13 AND NOT p5_10 AND NOT p5_11 AND NOT p6_9 AND NOT p7_9 AND ... (37 literals)`
- clause 208 (+1): `IF p7_16 AND p8_16 AND p9_15 AND p9_16 AND p10_15 AND p10_16 AND p11_14 AND p11_15 AND ... (59 literals)`
- clause 210 (+1): `IF NOT p3_12 AND NOT p3_13 AND NOT p3_14 AND NOT p3_18 AND NOT p4_11 AND NOT p4_13 AND NOT p4_24 AND NOT p5_8 AND ... (50 literals)`

**coupled** predicts **1** (correct). Class sums: [-13, 14, -6, -11, -9, -12, -12, -2, -5, -14]. 130 clauses fire in total; for the predicted class 15 vote for it and 1 against. The clauses voting for it rest on 26 bits that are on and 177 bits that are off.

- clause 201 (+1): `IF p12_16 AND p17_12 AND NOT p6_15 AND NOT p8_14 AND NOT p10_11 AND NOT p10_13 AND NOT p14_20 AND NOT p16_7 AND ... (11 literals)`
- clause 203 (+1): `IF p6_16 AND p7_16 AND NOT p3_12 AND NOT p4_12 AND NOT p5_12 AND NOT p7_22 AND NOT p12_13 AND NOT p12_23 AND ... (20 literals)`
- clause 215 (+1): `IF p13_14 AND NOT p3_14 AND NOT p5_10 AND NOT p5_24 AND NOT p6_10 AND NOT p6_24 AND NOT p7_11 AND NOT p7_24 AND ... (23 literals)`

## Test example 18, true class: 3

**uncoupled** predicts **8** (wrong). Class sums: [-6, -6, -2, 0, -6, -2, -5, -3, 1, -1]. 34 clauses fire in total; for the predicted class 1 vote for it and 0 against. The clauses voting for it rest on 3 bits that are on and 33 bits that are off.

- clause 1648 (+1): `IF p12_12 AND p13_16 AND p22_17 AND NOT p3_8 AND NOT p3_9 AND NOT p3_10 AND NOT p3_11 AND NOT p3_12 AND ... (36 literals)`

**coupled** predicts **3** (correct). Class sums: [-6, -8, -2, 4, -4, -2, -9, -7, 2, -3]. 51 clauses fire in total; for the predicted class 4 vote for it and 0 against. The clauses voting for it rest on 18 bits that are on and 19 bits that are off.

- clause 607 (+1): `IF p9_14 AND p14_21 AND p15_22 AND p18_22 AND NOT p3_10 AND NOT p13_7 AND NOT p17_18 AND NOT p21_10`
- clause 644 (+1): `IF p8_12 AND p13_12 AND p14_20 AND p15_21 AND p16_22 AND p17_22 AND NOT p3_12 AND NOT p14_7 AND ... (9 literals)`
- clause 661 (+1): `IF p6_8 AND p11_13 AND p12_12 AND p16_20 AND p16_21 AND p17_21 AND NOT p10_22 AND NOT p16_8`

## Test example 151, true class: 9

**uncoupled** predicts **9** (correct). Class sums: [-10, -12, -4, 1, -10, -5, -12, -4, 1, 2]. 65 clauses fire in total; for the predicted class 2 vote for it and 0 against. The clauses voting for it rest on 7 bits that are on and 62 bits that are off.

- clause 1845 (+1): `IF p16_11 AND NOT p4_11 AND NOT p4_12 AND NOT p4_13 AND NOT p4_14 AND NOT p4_15 AND NOT p4_16 AND NOT p4_17 AND ... (47 literals)`
- clause 1869 (+1): `IF p7_10 AND p8_8 AND p9_7 AND p15_10 AND p15_11 AND p15_12 AND NOT p3_15 AND NOT p3_16 AND ... (33 literals)`

**coupled** predicts **8** (wrong). Class sums: [-2, -12, -4, -6, -9, -5, -12, -5, 4, 0]. 61 clauses fire in total; for the predicted class 4 vote for it and 0 against. The clauses voting for it rest on 16 bits that are on and 36 bits that are off.

- clause 1613 (+1): `IF p6_12 AND p6_13 AND p10_19 AND NOT p3_14 AND NOT p4_8 AND NOT p6_25 AND NOT p8_24 AND NOT p9_12 AND ... (21 literals)`
- clause 1623 (+1): `IF p7_11 AND p10_7 AND p11_7 AND p13_8 AND p14_18 AND p16_12 AND p16_16 AND p17_13 AND ... (14 literals)`
- clause 1685 (+1): `IF p12_7 AND p15_15 AND NOT p5_6 AND NOT p5_22 AND NOT p7_25 AND NOT p8_24 AND NOT p9_12 AND NOT p9_20 AND ... (13 literals)`

