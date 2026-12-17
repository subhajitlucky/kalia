# Phase 1C sample review · A and C

Reviewed the 40 numbered examples in `review-A.txt` and `review-C.txt` from the latest Kaggle CPU output (curriculum version 3; hashes `72516bbb…` and `b99a3510…`). A pass requires a determinate question, a valid worked method and an exact answer in the requested form. Both streams passed 40/40. These counts describe the samples only.

| Stream | Pass | Reject | Coverage |
| --- | --- | --- | --- |
| A · number representation | 40/40 | None | Seven each for join, read, recover and repeat. Six each for ungroup and write. |
| C · whole-number arithmetic | 40/40 | None | Seven each for add, divide, multiply and remainder computation. Six each for subtract and two-operations. |

Stream A is mechanically simple: `repeat`, `join` and `ungroup` copy digits, `read` and `write` use one fixed English number style, and `recover` asks for a single missing digit. Stream C repeats fixed column and long-division explanation patterns with changing numbers. Both streams are correct on the sample but offer limited diversity for extended training.

## A · Individual checks

| No. | Verdict | Check |
|---|---|---|
| 1 | Pass | Joining 4 6 8 0 3 3 in order gives 468033. |
| 2 | Pass | Twenty-nine thousand three hundred twenty is 29320. |
| 3 | Pass | Visible digits sum to 3+2+2+4 = 11; 14 − 11 = 3, and 32243 sums to 14. |
| 4 | Pass | Transcription preserves 128700. |
| 5 | Pass | Removing the separator from 242,960 gives 242960. |
| 6 | Pass | 415496 is four hundred fifteen thousand four hundred ninety-six. |
| 7 | Pass | Joining 3 5 8 8 gives 3588. |
| 8 | Pass | Eight thousand six hundred fifteen is 8615. |
| 9 | Pass | Visible digits sum to 1+7+1+8+7 = 24; 25 − 24 = 1, and 117187 sums to 25. |
| 10 | Pass | Transcription preserves 309124. |
| 11 | Pass | Removing the separator from 671,354 gives 671354. |
| 12 | Pass | 737 is seven hundred thirty-seven. |
| 13 | Pass | Joining 9 2 3 7 0 5 gives 923705. |
| 14 | Pass | Three thousand three hundred fifty-one is 3351. |
| 15 | Pass | Visible digits sum to 2+1+5+0+3 = 11; 19 − 11 = 8, and 218503 sums to 19. |
| 16 | Pass | Transcription preserves 67552. |
| 17 | Pass | Removing the separator from 5,223 gives 5223. |
| 18 | Pass | 53236 is fifty-three thousand two hundred thirty-six. |
| 19 | Pass | Joining 8 0 8 2 8 2 gives 808282. |
| 20 | Pass | Seven hundred sixty-eight thousand nine hundred twenty-six is 768926. |
| 21 | Pass | Visible digits sum to 7+6+6+3 = 22; 30 − 22 = 8, and 76683 sums to 30. |
| 22 | Pass | Copying preserves 838163. |
| 23 | Pass | Removing the separator from 746,984 gives 746984. |
| 24 | Pass | 51699 is fifty-one thousand six hundred ninety-nine. |
| 25 | Pass | Joining 8 2 0 4 gives 8204. |
| 26 | Pass | Three hundred ninety-six thousand twenty-five is 396025. |
| 27 | Pass | Visible digits sum to 2+5+5+6 = 18; 24 − 18 = 6, and 26556 sums to 24. |
| 28 | Pass | Repeating preserves 37052. |
| 29 | Pass | Removing the separator from 82,230 gives 82230. |
| 30 | Pass | 15188 is fifteen thousand one hundred eighty-eight. |
| 31 | Pass | Joining 6 2 2 6 8 gives 62268. |
| 32 | Pass | Four hundred seventy-five thousand nine hundred ninety-three is 475993. |
| 33 | Pass | Visible digits sum to 9+2+0+3 = 14; 15 − 14 = 1, and 91203 sums to 15. |
| 34 | Pass | Transcription preserves 2629. |
| 35 | Pass | Removing the separator from 758,666 gives 758666. |
| 36 | Pass | 6779 is six thousand seven hundred seventy-nine. |
| 37 | Pass | Joining 5 4 7 7 3 7 gives 547737. |
| 38 | Pass | Three hundred fifty-one thousand nine hundred fifty-six is 351956. |
| 39 | Pass | Visible digits sum to 0+9+5+6+9 = 29; 36 − 29 = 7, and 709569 sums to 36. |
| 40 | Pass | Repeating preserves 295669. |

## C · Individual checks

| No. | Verdict | Check |
|---|---|---|
| 1 | Pass | 859 + 255 = 1114; carries at units, tens and hundreds checked. |
| 2 | Pass | 5842 ÷ 23 = 254 exactly; 23 × 254 = 5842. |
| 3 | Pass | 135 × 342 = 270 + 5400 + 40500 = 46170. |
| 4 | Pass | 57886 = 60 × 964 + 46; remainder 46 < 60. |
| 5 | Pass | 948 − 898 = 50; borrow steps are consistent. |
| 6 | Pass | 5392 − 4683 + 9 × 4683 = 709 + 42147 = 42856. |
| 7 | Pass | 618 + 678 = 1296; carries verified. |
| 8 | Pass | 215266 ÷ 37 = 5818 exactly; 37 × 5818 = 215266. |
| 9 | Pass | 7954 × 11 = 7954 + 79540 = 87494. |
| 10 | Pass | 396148 = 96 × 4126 + 52; remainder 52 < 96. |
| 11 | Pass | 7694 − 144 = 7550. |
| 12 | Pass | 3610 − 2944 + 22 × 2944 = 666 + 64768 = 65434. |
| 13 | Pass | 385 + 919 = 1304; carries verified. |
| 14 | Pass | 4816 ÷ 86 = 56 exactly; 86 × 56 = 4816. |
| 15 | Pass | 526 × 365 = 2630 + 31560 + 157800 = 191990. |
| 16 | Pass | 33566 = 4 × 8391 + 2; remainder 2 < 4. |
| 17 | Pass | 8313 − 297 = 8016; borrows verified. |
| 18 | Pass | 296 × 7 + (349 − 296) = 2072 + 53 = 2125. |
| 19 | Pass | 91 + 900 = 991. |
| 20 | Pass | 10596 ÷ 4 = 2649 exactly. |
| 21 | Pass | 1500 × 874 = 6000 + 105000 + 1200000 = 1311000. |
| 22 | Pass | 16421 = 22 × 746 + 9; remainder 9 < 22. |
| 23 | Pass | 385 − 195 = 190; borrow verified. |
| 24 | Pass | 88 − 81 + 18 × 81 = 7 + 1458 = 1465. |
| 25 | Pass | 4665 + 6996 = 11661; final carry verified. |
| 26 | Pass | 706023 ÷ 79 = 8937 exactly; 79 × 8937 = 706023. |
| 27 | Pass | 89 × 8603 = 267 + 53400 + 712000 = 765667. |
| 28 | Pass | 39056 = 45 × 867 + 41; remainder 41 < 45. |
| 29 | Pass | 8786 − 6446 = 2340. |
| 30 | Pass | 942 × 2 + (990 − 942) = 1884 + 48 = 1932. |
| 31 | Pass | 392 + 450 = 842. |
| 32 | Pass | 431730 ÷ 90 = 4797 exactly; 90 × 4797 = 431730. |
| 33 | Pass | 26 × 95 = 130 + 2340 = 2470. |
| 34 | Pass | 81305 = 92 × 883 + 69; remainder 69 < 92. |
| 35 | Pass | 737 − 411 = 326. |
| 36 | Pass | 58 × 8 + (70 − 58) = 464 + 12 = 476. |
| 37 | Pass | 565 + 693 = 1258; carries verified. |
| 38 | Pass | 2142 ÷ 51 = 42 exactly; 51 × 42 = 2142. |
| 39 | Pass | 24 × 541 = 24 + 960 + 12000 = 12984. |
| 40 | Pass | 2814 = 79 × 35 + 49; remainder 49 < 79. |
