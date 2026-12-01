# Explanations of test predictions: A_fmnist

fmnist, 200 clauses per class, path A, 30 epochs, seed 0. Coupled: diversity at strength 0.1. Test accuracy at the last epoch: uncoupled 84.06 %, coupled 84.12 %; they disagree on 891 of 10000 test examples. The last two examples below are the first two disagreements.

Class sums are listed in class order. A clause votes for its class (positive polarity) or against it (negative polarity). Literal names: `p<row>_<column>`; `NOT` means the bit must be off. Figure: `figures/explain/A_fmnist.png`.

## Test example 0, true class: ankle boot

**uncoupled** predicts **ankle boot** (correct). Class sums: [-29, -26, -31, -34, -27, 5, -28, 7, -25, 14]. 260 clauses fire in total; for the predicted class 20 vote for it and 6 against. The clauses voting for it rest on 203 bits that are on and 131 bits that are off.

- clause 1802 (+1): `IF p0_1 AND p0_2 AND p0_5 AND p0_6 AND p0_8 AND p0_10 AND p0_27 AND p1_0 AND ... (95 literals)`
- clause 1803 (+1): `IF p0_0 AND p0_1 AND p0_2 AND p0_3 AND p0_4 AND p0_5 AND p0_6 AND p0_9 AND ... (116 literals)`
- clause 1805 (+1): `IF p0_1 AND p0_3 AND p0_4 AND p0_7 AND p0_10 AND p0_11 AND p0_12 AND p1_1 AND ... (87 literals)`

**coupled** predicts **ankle boot** (correct). Class sums: [-18, -23, -37, -25, -32, -6, -24, 7, -18, 9]. 213 clauses fire in total; for the predicted class 10 vote for it and 1 against. The clauses voting for it rest on 164 bits that are on and 131 bits that are off.

- clause 1807 (+1): `IF p0_11 AND p0_13 AND p0_27 AND p1_11 AND p2_9 AND p3_9 AND p4_8 AND p6_8 AND ... (59 literals)`
- clause 1809 (+1): `IF p3_12 AND p18_3 AND p19_4 AND p26_6 AND p26_7 AND p26_11 AND p26_16 AND p26_18 AND ... (23 literals)`
- clause 1815 (+1): `IF p0_10 AND p0_11 AND p0_12 AND p0_15 AND p0_24 AND p1_10 AND p3_10 AND p4_9 AND ... (31 literals)`

## Test example 1, true class: pullover

**uncoupled** predicts **pullover** (correct). Class sums: [-25, -29, 35, -33, -19, -38, -11, -29, -29, -35]. 311 clauses fire in total; for the predicted class 35 vote for it and 0 against. The clauses voting for it rest on 110 bits that are on and 204 bits that are off.

- clause 400 (+1): `IF p0_27 AND p14_16 AND p16_12 AND p18_14 AND NOT p1_23 AND NOT p2_3 AND NOT p5_2 AND NOT p7_2 AND ... (31 literals)`
- clause 401 (+1): `IF p1_10 AND p1_11 AND p1_17 AND p1_27 AND NOT p0_5 AND NOT p0_6 AND NOT p1_4 AND NOT p1_5 AND ... (72 literals)`
- clause 403 (+1): `IF p0_1 AND p0_27 AND p1_27 AND p2_7 AND p11_12 AND NOT p0_5 AND NOT p0_7 AND NOT p0_22 AND ... (50 literals)`

**coupled** predicts **pullover** (correct). Class sums: [-25, -34, 34, -25, -9, -34, -13, -27, -29, -16]. 288 clauses fire in total; for the predicted class 34 vote for it and 0 against. The clauses voting for it rest on 205 bits that are on and 229 bits that are off.

- clause 401 (+1): `IF p1_8 AND p22_22 AND p23_4 AND p24_4 AND p24_22 AND p25_22 AND NOT p0_5 AND NOT p1_4 AND ... (40 literals)`
- clause 413 (+1): `IF p2_9 AND p2_18 AND p3_9 AND p4_8 AND p5_7 AND p6_7 AND p6_21 AND p7_6 AND ... (27 literals)`
- clause 417 (+1): `IF p3_0 AND p15_15 AND p16_15 AND p18_14 AND p19_12 AND p19_13 AND p19_14 AND p20_12 AND ... (19 literals)`

## Test example 2, true class: trouser

**uncoupled** predicts **trouser** (correct). Class sums: [-25, 48, -25, -25, -22, -25, -31, -23, -28, -31]. 289 clauses fire in total; for the predicted class 48 vote for it and 0 against. The clauses voting for it rest on 256 bits that are on and 162 bits that are off.

- clause 200 (+1): `IF p4_1 AND p8_0 AND p13_27 AND p18_0 AND p18_27 AND p23_18 AND p26_0 AND p27_18 AND ... (16 literals)`
- clause 201 (+1): `IF p3_25 AND p6_3 AND p7_26 AND p10_18 AND p14_17 AND p15_16 AND p18_3 AND p21_3 AND ... (18 literals)`
- clause 202 (+1): `IF p1_11 AND p8_24 AND NOT p18_13 AND NOT p27_13`

**coupled** predicts **trouser** (correct). Class sums: [-23, 29, -30, -18, -25, -26, -22, -26, -26, -32]. 271 clauses fire in total; for the predicted class 30 vote for it and 1 against. The clauses voting for it rest on 386 bits that are on and 221 bits that are off.

- clause 201 (+1): `IF p2_16 AND p7_11 AND p8_11 AND p8_16 AND p8_18 AND p9_16 AND p9_17 AND p10_17 AND ... (20 literals)`
- clause 203 (+1): `IF p0_4 AND p2_4 AND p8_2 AND p8_26 AND p9_18 AND p10_26 AND p11_3 AND p12_18 AND ... (50 literals)`
- clause 205 (+1): `IF p0_1 AND p0_26 AND p1_0 AND p1_2 AND p1_3 AND p1_26 AND p2_0 AND p2_2 AND ... (122 literals)`

## Test example 3, true class: trouser

**uncoupled** predicts **trouser** (correct). Class sums: [-23, 40, -21, -20, -18, -26, -27, -27, -26, -26]. 262 clauses fire in total; for the predicted class 42 vote for it and 2 against. The clauses voting for it rest on 250 bits that are on and 152 bits that are off.

- clause 202 (+1): `IF p1_11 AND p8_24 AND NOT p18_13 AND NOT p27_13`
- clause 203 (+1): `IF p5_3 AND p15_27 AND p21_3 AND p21_4 AND p22_12 AND p24_0 AND p25_4 AND p25_25 AND ... (15 literals)`
- clause 205 (+1): `IF p0_25 AND p1_27 AND p3_25 AND p4_2 AND p4_25 AND p4_27 AND p5_2 AND p5_3 AND ... (43 literals)`

**coupled** predicts **trouser** (correct). Class sums: [-26, 18, -29, -18, -24, -20, -25, -26, -30, -27]. 247 clauses fire in total; for the predicted class 18 vote for it and 0 against. The clauses voting for it rest on 338 bits that are on and 204 bits that are off.

- clause 202 (+1): `IF p0_10 AND p4_26 AND p7_3 AND p7_9 AND p7_24 AND p9_26 AND p10_24 AND p11_27 AND ... (70 literals)`
- clause 214 (+1): `IF p1_25 AND p3_26 AND p4_26 AND p5_14 AND p5_26 AND p6_25 AND p8_0 AND p9_26 AND ... (60 literals)`
- clause 215 (+1): `IF p1_15 AND p5_3 AND p5_4 AND p6_10 AND p7_10 AND p10_2 AND p10_10 AND p12_4 AND ... (33 literals)`

## Test example 4, true class: shirt

**uncoupled** predicts **shirt** (correct). Class sums: [1, -22, 1, -10, -9, -18, 18, -25, -19, -27]. 170 clauses fire in total; for the predicted class 21 vote for it and 3 against. The clauses voting for it rest on 47 bits that are on and 153 bits that are off.

- clause 1208 (+1): `IF p23_7 AND p23_21 AND p26_16 AND p26_17 AND NOT p0_4 AND NOT p0_5 AND NOT p0_15 AND NOT p2_2 AND ... (16 literals)`
- clause 1211 (+1): `IF p1_0 AND p2_1 AND p10_20 AND p24_19 AND NOT p0_8 AND NOT p2_4 AND NOT p3_3 AND NOT p3_23 AND ... (12 literals)`
- clause 1222 (+1): `IF p1_27 AND p3_21 AND p4_7 AND NOT p1_23 AND NOT p2_4 AND NOT p2_24 AND NOT p3_3 AND NOT p3_24 AND ... (16 literals)`

**coupled** predicts **shirt** (correct). Class sums: [8, -12, 4, -9, -10, -13, 21, -14, -10, -10]. 123 clauses fire in total; for the predicted class 23 vote for it and 2 against. The clauses voting for it rest on 67 bits that are on and 180 bits that are off.

- clause 1205 (+1): `IF p25_7 AND p25_8 AND p27_0 AND NOT p0_5 AND NOT p0_23 AND NOT p3_3 AND NOT p7_16 AND NOT p23_3 AND ... (14 literals)`
- clause 1207 (+1): `IF p0_1 AND p3_8 AND p6_0 AND p7_0 AND NOT p0_7 AND NOT p0_8 AND NOT p0_20 AND NOT p1_6 AND ... (15 literals)`
- clause 1215 (+1): `IF p10_7 AND p27_26 AND p27_27 AND NOT p1_5 AND NOT p4_2 AND NOT p4_25 AND NOT p5_26 AND NOT p6_26 AND ... (19 literals)`

## Test example 5, true class: trouser

**uncoupled** predicts **trouser** (correct). Class sums: [-5, 21, -20, -8, -16, -13, -11, -15, -22, -29]. 172 clauses fire in total; for the predicted class 21 vote for it and 0 against. The clauses voting for it rest on 116 bits that are on and 89 bits that are off.

- clause 200 (+1): `IF p4_1 AND p8_0 AND p13_27 AND p18_0 AND p18_27 AND p23_18 AND p26_0 AND p27_18 AND ... (16 literals)`
- clause 201 (+1): `IF p3_25 AND p6_3 AND p7_26 AND p10_18 AND p14_17 AND p15_16 AND p18_3 AND p21_3 AND ... (18 literals)`
- clause 207 (+1): `IF p1_12 AND p2_25 AND p12_25 AND p20_2 AND p24_4 AND NOT p2_8 AND NOT p5_8 AND NOT p6_7 AND ... (12 literals)`

**coupled** predicts **trouser** (correct). Class sums: [-10, 16, -30, -5, -13, -17, -10, -14, -16, -27]. 182 clauses fire in total; for the predicted class 17 vote for it and 1 against. The clauses voting for it rest on 279 bits that are on and 175 bits that are off.

- clause 201 (+1): `IF p2_16 AND p7_11 AND p8_11 AND p8_16 AND p8_18 AND p9_16 AND p9_17 AND p10_17 AND ... (20 literals)`
- clause 218 (+1): `IF p4_11 AND p4_16 AND p5_16 AND p15_11 AND p15_17 AND NOT p1_23 AND NOT p19_15 AND NOT p20_15 AND ... (9 literals)`
- clause 224 (+1): `IF p0_26 AND p0_27 AND p2_0 AND p2_1 AND p2_27 AND p3_0 AND p3_2 AND p3_27 AND ... (92 literals)`

## Test example 6, true class: coat

**uncoupled** predicts **pullover** (wrong). Class sums: [-9, -8, -1, -4, -1, -6, -1, -7, -4, -27]. 76 clauses fire in total; for the predicted class 1 vote for it and 2 against. The clauses voting for it rest on 11 bits that are on and 23 bits that are off.

- clause 492 (+1): `IF p0_0 AND p1_0 AND p1_10 AND p2_0 AND p5_27 AND p6_27 AND p7_0 AND p10_27 AND ... (34 literals)`
- clause 518 (-1): `IF p18_27 AND NOT p15_22 AND NOT p18_23`
- clause 563 (-1): `IF p22_0 AND NOT p18_23 AND NOT p19_22`

**coupled** predicts **coat** (correct). Class sums: [-5, -3, -4, 0, 1, -8, -4, -5, 0, -18]. 50 clauses fire in total; for the predicted class 1 vote for it and 0 against. The clauses voting for it rest on 23 bits that are on and 25 bits that are off.

- clause 881 (+1): `IF p0_24 AND p0_25 AND p0_27 AND p1_24 AND p2_25 AND p3_2 AND p3_25 AND p3_26 AND ... (48 literals)`

## Test example 17, true class: coat

**uncoupled** predicts **pullover** (wrong). Class sums: [-21, -15, 10, -14, -2, -16, 7, -25, -4, -30]. 160 clauses fire in total; for the predicted class 12 vote for it and 2 against. The clauses voting for it rest on 37 bits that are on and 152 bits that are off.

- clause 401 (+1): `IF p1_10 AND p1_11 AND p1_17 AND p1_27 AND NOT p0_5 AND NOT p0_6 AND NOT p1_4 AND NOT p1_5 AND ... (72 literals)`
- clause 408 (+1): `IF p1_18 AND NOT p0_4 AND NOT p0_5 AND NOT p0_6 AND NOT p0_21 AND NOT p0_22 AND NOT p0_24 AND NOT p1_4 AND ... (64 literals)`
- clause 414 (+1): `IF p1_27 AND p2_27 AND p8_16 AND p25_5 AND NOT p0_6 AND NOT p0_15 AND NOT p0_21 AND NOT p1_4 AND ... (41 literals)`

**coupled** predicts **shirt** (wrong). Class sums: [-11, -10, 3, -18, 2, -9, 7, -15, -7, -7]. 99 clauses fire in total; for the predicted class 10 vote for it and 3 against. The clauses voting for it rest on 25 bits that are on and 99 bits that are off.

- clause 1204 (+1): `IF p4_0 AND p8_8 AND p26_14 AND p26_17 AND NOT p3_12`
- clause 1217 (+1): `IF p4_21 AND p12_21 AND NOT p0_4 AND NOT p0_24 AND NOT p1_3 AND NOT p1_24 AND NOT p1_25 AND NOT p2_2 AND ... (17 literals)`
- clause 1228 (+1): `IF p9_7 AND p14_6 AND NOT p0_12 AND NOT p0_13 AND NOT p0_16 AND NOT p5_2 AND NOT p6_1 AND NOT p8_0 AND ... (23 literals)`

