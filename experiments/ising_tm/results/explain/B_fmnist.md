# Explanations of test predictions: B_fmnist

fmnist, 200 clauses per class, path B, 30 epochs, seed 0. Coupled: diversity at strength 0.1. Test accuracy at the last epoch: uncoupled 87.36 %, coupled 87.72 %; they disagree on 1037 of 10000 test examples. The last two examples below are the first two disagreements.

Class sums are listed in class order. A clause votes for its class (positive polarity) or against it (negative polarity). Literal names: `p<row>_<column>`; `NOT` means the bit must be off. Figure: `figures/explain/B_fmnist.png`.

## Test example 0, true class: ankle boot

**uncoupled** predicts **ankle boot** (correct). Class sums: [-8, -9, -5, -8, -7, -2, -5, -3, -9, 7]. 73 clauses fire in total; for the predicted class 7 vote for it and 0 against. The clauses voting for it rest on 60 bits that are on and 49 bits that are off.

- clause 1803 (+1): `IF p0_27 AND p3_0 AND p5_6 AND p8_5 AND p9_3 AND p9_4 AND p9_25 AND p10_5 AND ... (25 literals)`
- clause 1820 (+1): `IF p0_1 AND p4_7 AND p7_5 AND p8_4 AND p8_7 AND p9_7 AND p10_1 AND p10_7 AND ... (20 literals)`
- clause 1825 (+1): `IF p3_9 AND p6_8 AND p7_7 AND p9_4 AND p9_6 AND p20_25 AND NOT p7_13 AND NOT p11_10 AND ... (26 literals)`

**coupled** predicts **ankle boot** (correct). Class sums: [-10, -9, -5, -8, -9, -6, -8, -4, -7, 4]. 76 clauses fire in total; for the predicted class 4 vote for it and 0 against. The clauses voting for it rest on 33 bits that are on and 19 bits that are off.

- clause 1824 (+1): `IF p1_6 AND p7_0 AND p10_25 AND p11_5 AND p15_24 AND p17_3 AND p20_4 AND p20_25 AND ... (14 literals)`
- clause 1864 (+1): `IF p0_7 AND p4_6 AND p10_7 AND p10_21 AND p11_7 AND p11_8 AND p12_6 AND p17_13 AND ... (11 literals)`
- clause 1874 (+1): `IF p0_9 AND p0_14 AND p0_18 AND p0_19 AND p0_20 AND p10_24 AND p11_15 AND p19_2 AND ... (20 literals)`

## Test example 1, true class: pullover

**uncoupled** predicts **pullover** (correct). Class sums: [-6, -17, 7, -10, -5, -15, 3, -15, -13, -17]. 120 clauses fire in total; for the predicted class 9 vote for it and 2 against. The clauses voting for it rest on 89 bits that are on and 147 bits that are off.

- clause 402 (+1): `IF p2_8 AND p6_5 AND p6_23 AND p7_5 AND p7_23 AND p8_23 AND p14_16 AND p21_23 AND ... (58 literals)`
- clause 408 (+1): `IF p1_13 AND p1_14 AND p12_16 AND p20_22 AND p21_5 AND NOT p0_5 AND NOT p0_22 AND NOT p0_23 AND ... (30 literals)`
- clause 416 (+1): `IF p0_1 AND p1_10 AND p2_0 AND p2_10 AND p2_16 AND p2_17 AND p3_11 AND p3_14 AND ... (38 literals)`

**coupled** predicts **pullover** (correct). Class sums: [-3, -20, 7, -15, -7, -19, -2, -16, -14, -16]. 129 clauses fire in total; for the predicted class 9 vote for it and 2 against. The clauses voting for it rest on 72 bits that are on and 87 bits that are off.

- clause 401 (+1): `IF p0_1 AND p0_26 AND p1_18 AND p3_10 AND p4_9 AND p6_21 AND p7_5 AND p8_9 AND ... (24 literals)`
- clause 402 (+1): `IF p1_10 AND p8_23 AND p20_24 AND p21_24 AND p22_5 AND p22_24 AND p23_24 AND NOT p6_3 AND ... (25 literals)`
- clause 404 (+1): `IF p17_22 AND p25_23 AND p26_5 AND p27_23 AND NOT p6_19 AND NOT p8_2 AND NOT p11_19 AND NOT p13_25 AND ... (16 literals)`

## Test example 2, true class: trouser

**uncoupled** predicts **trouser** (correct). Class sums: [-5, 25, -3, 3, -2, -12, -3, -9, -11, -9]. 86 clauses fire in total; for the predicted class 27 vote for it and 2 against. The clauses voting for it rest on 164 bits that are on and 180 bits that are off.

- clause 200 (+1): `IF p4_2 AND p10_2 AND p12_2 AND p12_26 AND p13_2 AND p14_26 AND p21_3 AND p22_3 AND ... (29 literals)`
- clause 205 (+1): `IF p1_17 AND p2_27 AND p4_0 AND p4_27 AND p5_0 AND p5_27 AND p6_27 AND p7_0 AND ... (18 literals)`
- clause 210 (+1): `IF p1_26 AND p2_26 AND p4_26 AND p5_27 AND p7_0 AND p18_27 AND p19_0 AND p22_0 AND ... (22 literals)`

**coupled** predicts **trouser** (correct). Class sums: [-4, 20, -6, 0, -2, -6, -3, -9, -7, -9]. 76 clauses fire in total; for the predicted class 22 vote for it and 2 against. The clauses voting for it rest on 153 bits that are on and 141 bits that are off.

- clause 200 (+1): `IF p7_1 AND p10_2 AND p15_3 AND p19_26 AND p26_2 AND NOT p2_22 AND NOT p9_22 AND NOT p10_6 AND ... (19 literals)`
- clause 210 (+1): `IF p3_25 AND p7_25 AND p12_2 AND p21_2 AND p24_2 AND p26_11 AND p26_17 AND p27_2 AND ... (16 literals)`
- clause 218 (+1): `IF p6_14 AND p12_27 AND p15_16 AND p18_11 AND p19_17 AND p22_25 AND p23_25 AND NOT p6_22 AND ... (14 literals)`

## Test example 3, true class: trouser

**uncoupled** predicts **trouser** (correct). Class sums: [-1, 23, -6, 4, -3, -5, -1, -10, -12, -8]. 77 clauses fire in total; for the predicted class 24 vote for it and 1 against. The clauses voting for it rest on 138 bits that are on and 148 bits that are off.

- clause 200 (+1): `IF p4_2 AND p10_2 AND p12_2 AND p12_26 AND p13_2 AND p14_26 AND p21_3 AND p22_3 AND ... (29 literals)`
- clause 209 (+1): `IF p3_25 AND p4_16 AND p4_25 AND p5_26 AND p7_25 AND p10_2 AND p11_2 AND p13_2 AND ... (22 literals)`
- clause 210 (+1): `IF p1_26 AND p2_26 AND p4_26 AND p5_27 AND p7_0 AND p18_27 AND p19_0 AND p22_0 AND ... (22 literals)`

**coupled** predicts **trouser** (correct). Class sums: [-3, 16, -4, 0, -1, -4, -3, -8, -7, -8]. 60 clauses fire in total; for the predicted class 17 vote for it and 1 against. The clauses voting for it rest on 107 bits that are on and 96 bits that are off.

- clause 200 (+1): `IF p7_1 AND p10_2 AND p15_3 AND p19_26 AND p26_2 AND NOT p2_22 AND NOT p9_22 AND NOT p10_6 AND ... (19 literals)`
- clause 204 (+1): `IF p12_4 AND p14_4 AND p14_12 AND p20_5 AND p22_5 AND NOT p12_8 AND NOT p20_15 AND NOT p23_15 AND ... (10 literals)`
- clause 206 (+1): `IF p2_2 AND p8_2 AND p12_2 AND p19_2 AND p21_11 AND p22_16 AND p25_3 AND p27_16 AND ... (15 literals)`

## Test example 4, true class: shirt

**uncoupled** predicts **shirt** (correct). Class sums: [-2, -19, -4, -7, -8, -13, 1, -12, -17, -9]. 96 clauses fire in total; for the predicted class 1 vote for it and 0 against. The clauses voting for it rest on 7 bits that are on and 10 bits that are off.

- clause 1244 (+1): `IF p3_6 AND p3_21 AND p4_6 AND p5_7 AND p7_7 AND p9_20 AND p19_24 AND NOT p0_7 AND ... (17 literals)`

**coupled** predicts **shirt** (correct). Class sums: [-1, -16, -5, -9, -6, -13, 1, -11, -16, -9]. 93 clauses fire in total; for the predicted class 2 vote for it and 1 against. The clauses voting for it rest on 12 bits that are on and 22 bits that are off.

- clause 1208 (+1): `IF p3_6 AND p8_7 AND p10_21 AND NOT p0_20 AND NOT p4_24 AND NOT p5_4 AND NOT p5_24 AND NOT p7_17 AND ... (15 literals)`
- clause 1270 (+1): `IF p2_9 AND p3_7 AND p6_7 AND p7_7 AND p9_20 AND p11_20 AND p23_8 AND p23_20 AND ... (20 literals)`
- clause 1362 (-1): `IF p1_11 AND p1_14 AND p1_15 AND p1_16 AND p1_17 AND p26_9 AND NOT p5_26 AND NOT p9_8 AND ... (18 literals)`

## Test example 5, true class: trouser

**uncoupled** predicts **trouser** (correct). Class sums: [-1, 13, -3, -3, -2, -13, -3, -9, -13, -10]. 70 clauses fire in total; for the predicted class 13 vote for it and 0 against. The clauses voting for it rest on 124 bits that are on and 125 bits that are off.

- clause 200 (+1): `IF p4_2 AND p10_2 AND p12_2 AND p12_26 AND p13_2 AND p14_26 AND p21_3 AND p22_3 AND ... (29 literals)`
- clause 201 (+1): `IF p1_17 AND p3_18 AND p4_17 AND p5_17 AND p8_17 AND p9_2 AND p10_2 AND p10_26 AND ... (44 literals)`
- clause 222 (+1): `IF p5_18 AND p5_26 AND p7_26 AND p8_26 AND p11_1 AND p13_0 AND p13_1 AND p16_0 AND ... (34 literals)`

**coupled** predicts **trouser** (correct). Class sums: [-4, 12, -5, -1, -2, -11, -3, -11, -8, -15]. 76 clauses fire in total; for the predicted class 12 vote for it and 0 against. The clauses voting for it rest on 74 bits that are on and 77 bits that are off.

- clause 200 (+1): `IF p7_1 AND p10_2 AND p15_3 AND p19_26 AND p26_2 AND NOT p2_22 AND NOT p9_22 AND NOT p10_6 AND ... (19 literals)`
- clause 209 (+1): `IF p6_13 AND p15_11 AND p18_11 AND NOT p5_21 AND NOT p9_7 AND NOT p15_13 AND NOT p15_18 AND NOT p16_13 AND ... (9 literals)`
- clause 218 (+1): `IF p6_14 AND p12_27 AND p15_16 AND p18_11 AND p19_17 AND p22_25 AND p23_25 AND NOT p6_22 AND ... (14 literals)`

## Test example 7, true class: shirt

**uncoupled** predicts **shirt** (correct). Class sums: [-12, -10, -1, -8, 1, -10, 6, -15, -9, -7]. 87 clauses fire in total; for the predicted class 6 vote for it and 0 against. The clauses voting for it rest on 18 bits that are on and 52 bits that are off.

- clause 1205 (+1): `IF p24_8 AND NOT p1_10 AND NOT p1_18 AND NOT p1_21 AND NOT p5_17 AND NOT p7_25 AND NOT p12_10 AND NOT p16_17 AND ... (9 literals)`
- clause 1223 (+1): `IF p5_6 AND p11_20 AND p26_13 AND p26_16 AND NOT p0_9 AND NOT p0_10 AND NOT p0_17 AND NOT p0_18 AND ... (20 literals)`
- clause 1266 (+1): `IF p4_13 AND p16_15 AND p16_22 AND NOT p0_11 AND NOT p1_4 AND NOT p10_17 AND NOT p16_26 AND NOT p26_8 AND ... (11 literals)`

**coupled** predicts **coat** (wrong). Class sums: [-11, -12, 0, -8, 2, -9, 2, -9, -11, -6]. 74 clauses fire in total; for the predicted class 3 vote for it and 1 against. The clauses voting for it rest on 19 bits that are on and 35 bits that are off.

- clause 836 (+1): `IF p9_22 AND p11_8 AND p12_7 AND p13_20 AND p22_5 AND p24_4 AND p26_21 AND NOT p0_9 AND ... (26 literals)`
- clause 857 (+1): `IF p4_16 AND p9_6 AND p19_7 AND NOT p3_5 AND NOT p4_23 AND NOT p6_24 AND NOT p8_13 AND NOT p9_13 AND ... (14 literals)`
- clause 864 (+1): `IF p0_2 AND p1_25 AND p2_13 AND p2_14 AND p3_13 AND p3_14 AND p4_14 AND p4_27 AND ... (15 literals)`

## Test example 14, true class: coat

**uncoupled** predicts **coat** (correct). Class sums: [-9, -18, 0, -8, 2, -19, -3, -18, -10, -16]. 117 clauses fire in total; for the predicted class 2 vote for it and 0 against. The clauses voting for it rest on 30 bits that are on and 42 bits that are off.

- clause 826 (+1): `IF p0_1 AND p0_26 AND p1_16 AND p1_26 AND p3_0 AND p3_27 AND p4_27 AND p14_21 AND ... (32 literals)`
- clause 867 (+1): `IF p0_1 AND p0_26 AND p1_17 AND p4_12 AND p5_0 AND p6_0 AND p6_11 AND p10_7 AND ... (43 literals)`

**coupled** predicts **pullover** (wrong). Class sums: [-10, -9, 2, -9, 2, -15, -4, -12, -14, -11]. 88 clauses fire in total; for the predicted class 2 vote for it and 0 against. The clauses voting for it rest on 17 bits that are on and 26 bits that are off.

- clause 419 (+1): `IF p0_2 AND p2_1 AND p8_8 AND p20_12 AND p20_13 AND p21_12 AND p21_14 AND p24_6 AND ... (24 literals)`
- clause 445 (+1): `IF p15_15 AND p17_15 AND p19_14 AND p19_15 AND p19_16 AND p20_13 AND p20_14 AND p20_16 AND ... (24 literals)`

