# OppositeDay experiment log

Date: 2026-02-04

## Goal

Test a toy "opposite" heuristic for word embeddings:

1. Take a word vector `v`.
2. Reflect it across all axes (negate) to get `v'`.
3. "Back-project" by taking the nearest neighbor words to `v'`.

Motivation: in some geometric spaces, point reflection can correspond to a meaningful inversion.
This experiment checks whether that holds in a vanilla word-embedding space.

## Setup

- Library: `gensim` downloader + `KeyedVectors.similar_by_vector` (cosine similarity)
- Default model: `glove-wiki-gigaword-50`

## Variants tested

### 1) Origin reflection (baseline)

Reflect about the origin:

```
v' = -v
```

Command:

```bash
uv run oppositeday meek --origin zero --top-k 100
```

Top-10 neighbors were dominated by airports / proper nouns, e.g. `aiport`, `schiphol`, `narita`,
etc. No obvious antonyms (like `bold`, `brave`, `assertive`) appeared in the top-100.

### 2) Mean-centered reflection

Compute the global mean embedding vector `μ` and reflect about it:

```
v' = 2μ - v
```

Command:

```bash
uv run oppositeday meek --origin mean --top-k 100
```

This also failed to produce semantic antonyms in the top-100; the results were still mostly
proper nouns / acronyms / misspellings / junk tokens.

## Raw outputs

<details>
<summary>Top 100 neighbors for "meek" (origin=zero)</summary>

```text
 1. aiport                 0.6693
 2. schiphol               0.6132
 3. lukou                  0.6044
 4. pochentong             0.6031
 5. fiumicino              0.5950
 6. zaventem               0.5935
 7. shahjalal              0.5919
 8. millicom               0.5847
 9. narita                 0.5844
10. co-productions         0.5799
11. zvartnots              0.5790
12. ezeiza                 0.5788
13. cresvale               0.5788
14. gaoqi                  0.5778
15. tocumen                0.5772
16. iaa                    0.5750
17. gideons                0.5731
18. ruzyne                 0.5713
19. piarco                 0.5705
20. kotoka                 0.5683
21. sheremetyevo           0.5681
22. stedelijk              0.5658
23. otopeni                0.5628
24. cks                    0.5586
25. kastrup                0.5579
26. soekarno-hatta         0.5514
27. senai                  0.5482
28. schipol                0.5444
29. orsay                  0.5435
30. earthrights            0.5429
31. filmfestival           0.5418
32. boryspil               0.5415
33. relinking              0.5413
34. w.a.k.o.               0.5413
35. taoxian                0.5392
36. istanbul               0.5380
37. drydocks               0.5373
38. helpage                0.5364
39. hellenikon             0.5357
40. hongqiao               0.5332
41. baiyun                 0.5327
42. schwechat              0.5310
43. airshow                0.5301
44. 2.45-million           0.5274
45. pengel                 0.5272
46. worldfest-houston      0.5262
47. yubari                 0.5251
48. multifoods             0.5243
49. aci                    0.5241
50. stadia                 0.5238
51. arlanda                0.5234
52. pyramids               0.5228
53. cultic                 0.5207
54. guimet                 0.5204
55. toncontin              0.5200
56. rijksmuseum            0.5198
57. ababa                  0.5194
58. tribhuwan              0.5192
59. expositions            0.5189
60. fbk                    0.5179
61. directorate-general    0.5172
62. louvre                 0.5172
63. v-1                    0.5171
64. sheshan                0.5162
65. consulates             0.5160
66. ictp                   0.5158
67. embassies              0.5149
68. addis                  0.5142
69. 56-nation              0.5137
70. hartsfield-jackson     0.5132
71. francophony            0.5106
72. antiquities            0.5097
73. gimpo                  0.5094
74. puchon                 0.5084
75. hostelling             0.5077
76. dambulla               0.5070
77. malteser               0.5066
78. nordic                 0.5057
79. motorshow              0.5057
80. watchmakers            0.5043
81. cancelations           0.5041
82. congonhas              0.5036
83. situationist           0.5026
84. transrapid             0.5015
85. wismilak               0.5015
86. dhorasoo               0.4995
87. cabletel               0.4991
88. guarulhos              0.4987
89. adac                   0.4987
90. maiquetia              0.4983
91. zermatt                0.4981
92. 54-nation              0.4977
93. rangiri                0.4974
94. sas                    0.4970
95. electrotechnical       0.4969
96. ciragan                0.4949
97. fornebu                0.4939
98. icom                   0.4936
99. prestwick              0.4934
100. n'djili                0.4930
```

</details>

<details>
<summary>Top 100 neighbors for "meek" (origin=mean)</summary>

```text
 1. sulabh                 0.7326
 2. acet                   0.7274
 3. aspendos               0.7232
 4. aiport                 0.7218
 5. htl                    0.7201
 6. 3,427                  0.7184
 7. gideons                0.7116
 8. oiml                   0.7091
 9. irta                   0.7083
10. diplomatics            0.7078
11. siab                   0.7077
12. methoni                0.7019
13. furubira               0.6935
14. pdh                    0.6931
15. qsi                    0.6920
16. icefjord               0.6918
17. rockwool               0.6896
18. vjti                   0.6883
19. internation            0.6882
20. zvartnots              0.6853
21. containerisation       0.6843
22. m6a                    0.6820
23. digitising             0.6815
24. gdw                    0.6811
25. cresvale               0.6800
26. francophony            0.6797
27. chemonics              0.6790
28. cias                   0.6776
29. siegerland             0.6771
30. geertruidenberg        0.6761
31. incarnational          0.6760
32. palaeoanthropology     0.6753
33. resutls                0.6752
34. khuddaka               0.6744
35. streamworks            0.6742
36. glycobiology           0.6740
37. vondelpark             0.6726
38. sportsworld            0.6726
39. mahsuri                0.6705
40. sepulchres             0.6704
41. relinking              0.6691
42. aramex                 0.6683
43. bălți                  0.6681
44. socionics              0.6674
45. standardising          0.6672
46. europay                0.6658
47. icis                   0.6658
48. elefsina               0.6656
49. malteser               0.6653
50. noncanonical           0.6653
51. 6136                   0.6653
52. ipho                   0.6643
53. paknam                 0.6640
54. asrc                   0.6639
55. ilac                   0.6639
56. internatinal           0.6639
57. remu                   0.6638
58. btx                    0.6632
59. comtat                 0.6618
60. tvf                    0.6613
61. ptn                    0.6610
62. štrbské                0.6609
63. lettrist               0.6608
64. max-planck-institute   0.6586
65. isim                   0.6582
66. colonialization        0.6581
67. earthrights            0.6580
68. reusch                 0.6573
69. commmunity             0.6573
70. ijburg                 0.6567
71. wennerström            0.6563
72. røst                   0.6560
73. adisucipto             0.6549
74. cxt                    0.6546
75. 3/11                   0.6539
76. slu                    0.6520
77. insititute             0.6515
78. pontremoli             0.6507
79. goldline               0.6504
80. sunseeker              0.6504
81. atfp                   0.6502
82. vexations              0.6499
83. pcgs                   0.6498
84. sgma                   0.6496
85. venaissin              0.6487
86. rdu                    0.6487
87. lvb                    0.6485
88. sabaeans               0.6484
89. sge                    0.6482
90. leafield               0.6477
91. hlb                    0.6476
92. stelo                  0.6464
93. sfbc                   0.6462
94. befrienders            0.6456
95. muttenz                0.6448
96. 3,408                  0.6447
97. iuss                   0.6444
98. moidart                0.6429
99. lna                    0.6422
100. senai                  0.6421
```

</details>

## Conclusion

Negative result:

- Reflecting about the origin produced a very non-semantic neighborhood for `"meek"`.
- Mean-centering the reflection did not recover semantic antonyms; it mostly changed which junk /
  proper nouns / acronyms dominate the neighborhood.

This experiment is aborted at this point.
