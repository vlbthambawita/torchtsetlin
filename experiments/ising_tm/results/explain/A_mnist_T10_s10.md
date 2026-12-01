# Explanations of test predictions: A_mnist_T10_s10

mnist, 200 clauses per class, path A, 30 epochs, seed 0. Coupled: diversity at strength 0.1. Test accuracy at the last epoch: uncoupled 96.56 %, coupled 95.91 %; they disagree on 325 of 10000 test examples. The last two examples below are the first two disagreements.

Class sums are listed in class order. A clause votes for its class (positive polarity) or against it (negative polarity). Literal names: `p<row>_<column>`; `NOT` means the bit must be off. Figure: `figures/explain/A_mnist_T10_s10.png`.

## Test example 0, true class: 7

**uncoupled** predicts **7** (correct). Class sums: [-22, -26, -18, -16, -18, -18, -24, 23, -23, -20]. 228 clauses fire in total; for the predicted class 23 vote for it and 0 against. The clauses voting for it rest on 14 bits that are on and 576 bits that are off.

- clause 1400 (+1): `IF NOT p0_0 AND NOT p0_1 AND NOT p0_3 AND NOT p0_4 AND NOT p0_5 AND NOT p0_10 AND NOT p0_16 AND NOT p0_18 AND ... (91 literals)`
- clause 1404 (+1): `IF NOT p0_1 AND NOT p0_6 AND NOT p0_9 AND NOT p0_11 AND NOT p0_14 AND NOT p0_15 AND NOT p0_21 AND NOT p0_22 AND ... (127 literals)`
- clause 1405 (+1): `IF NOT p0_1 AND NOT p0_3 AND NOT p0_7 AND NOT p0_11 AND NOT p0_21 AND NOT p1_1 AND NOT p1_3 AND NOT p1_13 AND ... (54 literals)`

**coupled** predicts **7** (correct). Class sums: [-18, -17, -12, -15, -19, -17, -22, 15, -21, -20]. 188 clauses fire in total; for the predicted class 15 vote for it and 0 against. The clauses voting for it rest on 25 bits that are on and 306 bits that are off.

- clause 1402 (+1): `IF p16_17 AND p19_15 AND NOT p1_25 AND NOT p2_18 AND NOT p5_22 AND NOT p13_10 AND NOT p14_8 AND NOT p15_8 AND ... (14 literals)`
- clause 1411 (+1): `IF p13_18 AND p15_17 AND NOT p0_2 AND NOT p0_10 AND NOT p1_6 AND NOT p2_19 AND NOT p3_3 AND NOT p3_23 AND ... (24 literals)`
- clause 1432 (+1): `IF NOT p0_24 AND NOT p1_1 AND NOT p1_10 AND NOT p1_16 AND NOT p1_26 AND NOT p2_2 AND NOT p2_17 AND NOT p3_6 AND ... (69 literals)`

## Test example 1, true class: 2

**uncoupled** predicts **2** (correct). Class sums: [-9, -12, 11, -4, -22, -2, -5, -21, -3, -16]. 129 clauses fire in total; for the predicted class 11 vote for it and 0 against. The clauses voting for it rest on 12 bits that are on and 213 bits that are off.

- clause 400 (+1): `IF p20_20 AND NOT p0_0 AND NOT p0_8 AND NOT p0_13 AND NOT p0_14 AND NOT p0_15 AND NOT p1_7 AND NOT p1_12 AND ... (63 literals)`
- clause 419 (+1): `IF p20_23 AND NOT p13_23 AND NOT p15_22 AND NOT p23_20`
- clause 432 (+1): `IF p16_12 AND NOT p0_0 AND NOT p0_1 AND NOT p0_8 AND NOT p0_13 AND NOT p0_16 AND NOT p0_24 AND NOT p0_26 AND ... (122 literals)`

**coupled** predicts **2** (correct). Class sums: [-10, -6, 9, -2, -27, -6, -3, -20, -10, -26]. 177 clauses fire in total; for the predicted class 13 vote for it and 4 against. The clauses voting for it rest on 16 bits that are on and 34 bits that are off.

- clause 412 (+1): `IF p20_25`
- clause 422 (+1): `IF p20_23`
- clause 448 (+1): `IF p4_13 AND p17_10 AND NOT p8_11 AND NOT p9_8`

## Test example 2, true class: 1

**uncoupled** predicts **1** (correct). Class sums: [-24, 23, -17, -17, -13, -15, -15, -16, -19, -17]. 238 clauses fire in total; for the predicted class 27 vote for it and 4 against. The clauses voting for it rest on 20 bits that are on and 624 bits that are off.

- clause 204 (+1): `IF p10_15 AND p11_15 AND NOT p1_1 AND NOT p1_19 AND NOT p2_17 AND NOT p2_21 AND NOT p3_1 AND NOT p3_9 AND ... (57 literals)`
- clause 205 (+1): `IF p15_14 AND p18_14 AND NOT p0_2 AND NOT p0_4 AND NOT p0_17 AND NOT p0_21 AND NOT p0_26 AND NOT p1_16 AND ... (73 literals)`
- clause 214 (+1): `IF NOT p0_9 AND NOT p1_2 AND NOT p1_11 AND NOT p3_2 AND NOT p3_9 AND NOT p3_16 AND NOT p4_16 AND NOT p4_19 AND ... (46 literals)`

**coupled** predicts **1** (correct). Class sums: [-26, 8, -15, -16, -11, -12, -17, -16, -8, -16]. 181 clauses fire in total; for the predicted class 9 vote for it and 1 against. The clauses voting for it rest on 17 bits that are on and 648 bits that are off.

- clause 203 (+1): `IF p5_17 AND p7_16 AND p9_16 AND p10_15 AND p13_15 AND p15_14 AND p17_14 AND p20_12 AND ... (42 literals)`
- clause 204 (+1): `IF NOT p0_2 AND NOT p0_3 AND NOT p0_4 AND NOT p0_11 AND NOT p0_12 AND NOT p0_14 AND NOT p0_15 AND NOT p0_16 AND ... (315 literals)`
- clause 206 (+1): `IF p13_14 AND NOT p1_20 AND NOT p5_9 AND NOT p6_24 AND NOT p9_17 AND NOT p9_18 AND NOT p9_21 AND NOT p10_17 AND ... (29 literals)`

## Test example 3, true class: 0

**uncoupled** predicts **0** (correct). Class sums: [19, -24, -12, -15, -11, -8, -15, -20, -22, -12]. 178 clauses fire in total; for the predicted class 21 vote for it and 2 against. The clauses voting for it rest on 45 bits that are on and 460 bits that are off.

- clause 2 (+1): `IF NOT p0_4 AND NOT p0_5 AND NOT p0_8 AND NOT p0_10 AND NOT p0_16 AND NOT p0_17 AND NOT p0_22 AND NOT p1_3 AND ... (127 literals)`
- clause 4 (+1): `IF p15_20 AND NOT p0_3 AND NOT p1_6 AND NOT p1_7 AND NOT p1_12 AND NOT p1_16 AND NOT p1_20 AND NOT p1_25 AND ... (58 literals)`
- clause 10 (+1): `IF p7_11 AND p22_13 AND p22_14 AND NOT p0_4 AND NOT p1_5 AND NOT p1_10 AND NOT p1_14 AND NOT p1_24 AND ... (77 literals)`

**coupled** predicts **0** (correct). Class sums: [15, -19, -13, -13, -15, -12, -10, -18, -18, -15]. 170 clauses fire in total; for the predicted class 15 vote for it and 0 against. The clauses voting for it rest on 72 bits that are on and 416 bits that are off.

- clause 8 (+1): `IF p9_11 AND p9_18 AND p10_11 AND p11_10 AND p11_19 AND p12_10 AND p13_9 AND p15_8 AND ... (27 literals)`
- clause 14 (+1): `IF p16_9 AND p17_9 AND p18_9 AND p19_9 AND NOT p0_1 AND NOT p0_8 AND NOT p0_17 AND NOT p0_20 AND ... (156 literals)`
- clause 30 (+1): `IF NOT p0_7 AND NOT p0_10 AND NOT p0_12 AND NOT p0_18 AND NOT p1_5 AND NOT p1_20 AND NOT p2_4 AND NOT p2_10 AND ... (43 literals)`

## Test example 4, true class: 4

**uncoupled** predicts **4** (correct). Class sums: [-23, -18, -18, -25, 23, -19, -15, -14, -14, -8]. 211 clauses fire in total; for the predicted class 25 vote for it and 2 against. The clauses voting for it rest on 13 bits that are on and 539 bits that are off.

- clause 805 (+1): `IF NOT p0_2 AND NOT p0_8 AND NOT p0_26 AND NOT p2_13 AND NOT p2_17 AND NOT p2_23 AND NOT p2_27 AND NOT p5_13 AND ... (31 literals)`
- clause 809 (+1): `IF NOT p0_7 AND NOT p1_17 AND NOT p2_8 AND NOT p2_23 AND NOT p3_10 AND NOT p3_16 AND NOT p3_27 AND NOT p4_11 AND ... (48 literals)`
- clause 813 (+1): `IF p15_8 AND NOT p0_1 AND NOT p1_0 AND NOT p1_3 AND NOT p1_9 AND NOT p1_10 AND NOT p1_14 AND NOT p2_10 AND ... (38 literals)`

**coupled** predicts **4** (correct). Class sums: [-21, -18, -13, -16, 18, -17, -18, -15, -11, -4]. 191 clauses fire in total; for the predicted class 19 vote for it and 1 against. The clauses voting for it rest on 27 bits that are on and 504 bits that are off.

- clause 800 (+1): `IF p16_9 AND NOT p6_12 AND NOT p9_12 AND NOT p19_15`
- clause 803 (+1): `IF NOT p0_7 AND NOT p0_9 AND NOT p0_17 AND NOT p0_19 AND NOT p1_5 AND NOT p1_10 AND NOT p1_11 AND NOT p1_14 AND ... (112 literals)`
- clause 807 (+1): `IF NOT p0_0 AND NOT p0_16 AND NOT p0_19 AND NOT p0_27 AND NOT p1_7 AND NOT p1_16 AND NOT p1_17 AND NOT p1_18 AND ... (128 literals)`

## Test example 5, true class: 1

**uncoupled** predicts **1** (correct). Class sums: [-25, 22, -18, -19, -12, -25, -20, -12, -14, -14]. 233 clauses fire in total; for the predicted class 25 vote for it and 3 against. The clauses voting for it rest on 31 bits that are on and 597 bits that are off.

- clause 205 (+1): `IF p15_14 AND p18_14 AND NOT p0_2 AND NOT p0_4 AND NOT p0_17 AND NOT p0_21 AND NOT p0_26 AND NOT p1_16 AND ... (73 literals)`
- clause 207 (+1): `IF p7_15 AND p8_15 AND p10_14 AND p11_14 AND p13_14 AND p14_13 AND p19_12 AND p19_13 AND ... (131 literals)`
- clause 219 (+1): `IF NOT p2_23 AND NOT p2_25 AND NOT p4_25 AND NOT p7_5 AND NOT p7_11 AND NOT p8_9 AND NOT p9_11 AND NOT p10_11 AND ... (26 literals)`

**coupled** predicts **1** (correct). Class sums: [-28, 14, -17, -13, -12, -21, -17, -14, -8, -15]. 199 clauses fire in total; for the predicted class 14 vote for it and 0 against. The clauses voting for it rest on 49 bits that are on and 691 bits that are off.

- clause 203 (+1): `IF p5_17 AND p7_16 AND p9_16 AND p10_15 AND p13_15 AND p15_14 AND p17_14 AND p20_12 AND ... (42 literals)`
- clause 204 (+1): `IF NOT p0_2 AND NOT p0_3 AND NOT p0_4 AND NOT p0_11 AND NOT p0_12 AND NOT p0_14 AND NOT p0_15 AND NOT p0_16 AND ... (315 literals)`
- clause 205 (+1): `IF p11_14 AND p12_14 AND p13_14 AND p17_13 AND NOT p0_1 AND NOT p0_7 AND NOT p0_9 AND NOT p0_13 AND ... (215 literals)`

## Test example 33, true class: 4

**uncoupled** predicts **4** (correct). Class sums: [0, -16, -11, -20, 5, -6, -3, -16, -14, -17]. 158 clauses fire in total; for the predicted class 12 vote for it and 7 against. The clauses voting for it rest on 14 bits that are on and 299 bits that are off.

- clause 804 (+1): `IF p11_11 AND p12_10 AND p13_9 AND p14_9 AND p15_8 AND p16_7 AND NOT p0_8 AND NOT p0_10 AND ... (58 literals)`
- clause 813 (+1): `IF p15_8 AND NOT p0_1 AND NOT p1_0 AND NOT p1_3 AND NOT p1_9 AND NOT p1_10 AND NOT p1_14 AND NOT p2_10 AND ... (38 literals)`
- clause 815 (+1): `IF p14_8 AND NOT p2_11 AND NOT p3_14 AND NOT p4_6 AND NOT p4_25 AND NOT p4_27 AND NOT p6_7 AND NOT p6_18 AND ... (20 literals)`

**coupled** predicts **0** (wrong). Class sums: [2, -10, -14, -12, -1, -13, -4, -19, -12, -12]. 163 clauses fire in total; for the predicted class 8 vote for it and 6 against. The clauses voting for it rest on 14 bits that are on and 39 bits that are off.

- clause 5 (+1): `IF p11_22 AND p12_22 AND NOT p11_18 AND NOT p12_20`
- clause 24 (+1): `IF p9_23 AND p11_23 AND NOT p13_17`
- clause 26 (+1): `IF p16_22 AND NOT p13_13 AND NOT p14_11`

## Test example 73, true class: 9

**uncoupled** predicts **9** (correct). Class sums: [-19, -20, -13, -11, -16, -18, -20, 2, 2, 5]. 184 clauses fire in total; for the predicted class 8 vote for it and 3 against. The clauses voting for it rest on 13 bits that are on and 426 bits that are off.

- clause 1820 (+1): `IF p7_15 AND p14_16 AND p15_16 AND NOT p0_0 AND NOT p0_1 AND NOT p0_10 AND NOT p0_13 AND NOT p0_17 AND ... (146 literals)`
- clause 1846 (+1): `IF p9_12 AND p13_13 AND NOT p7_9 AND NOT p18_18 AND NOT p20_18`
- clause 1855 (+1): `IF p24_7`

**coupled** predicts **8** (wrong). Class sums: [-21, -14, -9, -11, -12, -24, -23, 0, 2, 1]. 165 clauses fire in total; for the predicted class 7 vote for it and 5 against. The clauses voting for it rest on 14 bits that are on and 117 bits that are off.

- clause 1640 (+1): `IF p15_15 AND p17_16 AND p19_10 AND NOT p0_4 AND NOT p1_18 AND NOT p3_5 AND NOT p3_12 AND NOT p4_3 AND ... (31 literals)`
- clause 1649 (+1): `IF p10_12 AND p11_13 AND p18_11 AND NOT p10_7 AND NOT p10_8 AND NOT p12_10 AND NOT p13_0 AND NOT p14_2 AND ... (9 literals)`
- clause 1659 (+1): `IF p6_16 AND p18_11 AND NOT p0_11 AND NOT p1_7 AND NOT p1_15 AND NOT p2_2 AND NOT p4_16 AND NOT p7_3 AND ... (23 literals)`

