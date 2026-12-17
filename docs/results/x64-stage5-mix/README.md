# Step 5E–5K candidate build

Private Kaggle CPU only. The source and packing jobs are sequential. Inside the packing job four processes generate examples while the parent reads research and educational material. No model, accelerators or sealed exam are attached.

## Reproduction

1. Use the [source job version 1](https://www.kaggle.com/code/subhajitlucky/kalia-science-inputs-cpu/versions/1) as the frozen research input. The acquisition source is [stage5_sources.py](../../../tools/stage5_sources.py) with [acquire.json](acquire.json) as kernel metadata. Reacquiring from the live arXiv snapshot can change the result. The upstream repository cutoff is October 2022.
2. From the Kalia directory, use `bash tools/package_mixed.sh /tmp/kalia-stage-five` to assemble source only. The private script embeds earlier manifests, four generators, textbook conversion and prior overlap checks. Use [build metadata](build.json) and the original private inputs. Only Kaggle executes the script.
3. Inspect the report and all sample sets before selecting any source. Each sample is drawn from the training split with seed 5789, cycling through methods after shuffling within each method. This favors coverage over a population estimate. Review the logical steps, assumptions, self-containedness and textual integrity. Target at least 38 of 40 useful examples per source. Investigate any substantive solution error even if the count passes.

## Data contract

- E contains worked algorithm problems. F contains civilian robotics and controls problems. G contains worked math exercises. I contains ordering logic with exhaustive schedule checks. Each generator uses deterministic inputs and mathematical checks. Replay also checks serialization and determinism. It cannot detect all errors shared by a generator and its checks.
- R contains research titles and abstracts only. Author names, arXiv IDs, versions and licenses stay in the accompanying JSONL. H contains selected technical and educational prose with source paths and revision links. Preserve credits and license files. The text is extracted and whitespace normalized. Research statements are authors' claims. This pipeline does not certify their findings.
- Each binary stores unsigned little-endian 16-bit GPT-2 IDs. The JSONL offset counts IDs and the length excludes the following 50256 end token. Each record is at most 1,024 IDs including its terminator. Keep each pair of files together. The index references training rows and adds no new data.
- Prior exclusions include the earlier reference index, Step 5A–D splits and the larger math archive. A match on any 13 consecutive content tokens rejects a new record. Development comes first. E, F and G reserve suffix arrays, sampled poles and dihedral orbits respectively. I has no separate validation set and must not be used to claim generalization. H splits by document path. R excludes listed development authors by normalized name from training. Aliases and paraphrases can escape detection. Prior X64 exposure is unknown.
- The candidate index caps each method or reading source at 128 examples. Repetition in the larger synthetic pool is intentional for sampling different inputs. Do not train through this pool sequentially. Review decisions take precedence over the raw index. A later experiment must include appropriate general English and prior approved sources, keep development isolated and test retention.

## Results from the first build

[Private Kaggle version 1](https://www.kaggle.com/code/subhajitlucky/kalia-stage-five-cpu/versions/1) · [Checksums and counts](report.json) · [Algorithms and logic review](review-EI.md) · [Robotics and research review](review-FR.md) · [Math and classroom prose review](review-GH.md)

| Training candidates | Records | Content tokens | Review | Selection |
|---|---:|---:|---:|---|
| E · algorithms | 32,872 | 9,352,828 | 40/40 | Capped |
| F · robotics | 43,951 | 9,181,957 | 40/40 | Capped |
| G · advanced mathematics | 35,927 | 8,349,284 | 40/40 | Capped |
| I · ordering logic | 5,474 | 918,423 | 40/40 | Capped |
| R · research abstracts | 11,222 | 2,620,985 | 37/40 | Hold original |
| H · classroom and technical prose | 870 | 260,977 | 23/40 | Hold entire source |

The four worked sets total 118,224 examples, 543,894 numbered steps and 27,802,492 content tokens. These are 31 training methods with different inputs, including just two ordering methods. They are not 118,224 independent concepts. The 906 development examples stay separate. The broader 130,316-record build and its 5,071-record index include failed sources. **Do not train directly on either.**

## Selection for the combined pilot

Package with `bash tools/package_stage5_pilot.sh /tmp/kalia-stage-pilot`. Run privately with [pilot metadata](pilot-kernel.json). The [selection code](../../../tools/stage5_pilot.py) verifies parent digests, reconstructs the 46,947-record priority subset for Metamath, uses only strict Lean and restricts 5D to its previous pilot. It samples training records within source token budgets and shuffles with seed 5814. The budgets intentionally favor textbook prose to reduce exposure to repeated patterns. They are an experiment design, with no measured optimality. Exclude the observed singular/plural Fourier wording and redundant fraction equalities. Verify every selected record against the parent binary after writing.

The new research selection excludes the first 40 abstracts and all computing and systems categories. It requires a stated contribution and extra evidence language for robotics. Exclude certain medical, defense, survey and project descriptions, run additional formatting checks, and sample up to 128 per category. Retain source credits alongside tokens. A new review covers 20 robotics, 10 mathematics and 10 physics abstracts. Results describe readability and technical substance only.

[Combined pilot version 1](https://www.kaggle.com/code/subhajitlucky/kalia-stage-five-pilot/versions/1) · [Pilot checksums, source counts and methods](pilot-v1.json)

| Source | Pilot records | Content tokens |
|---|---:|---:|
| A · earlier textbook selection | 1,722 | 489,910 |
| B · priority Metamath | 236 | 149,983 |
| C · strict Lean | 382 | 149,966 |
| D · worked English mathematics | 1,171 | 229,897 |
| E · algorithms | 570 | 159,968 |
| F · robotics and control | 1,042 | 219,966 |
| G · advanced mathematics | 899 | 209,952 |
| I · ordering logic | 146 | 23,918 |
| R · narrower research selection | 384 | 98,055 |
| Total | 6,552 | 1,731,615 |

Keep the private pilot.bin and index.jsonl together with parent manifests, attributions and licenses. The pilot adds no unique examples to the parent pool. Verify both output hashes before consumption. The 384 research titles and abstracts include 128 from each category. Category labels derive from arXiv primary categories, so a mathematical paper may cover control theory and a robotics paper may cover navigation.

### Final selection after review

[Research sample verdicts](review-S.md) · [Private pilot version 2](https://www.kaggle.com/code/subhajitlucky/kalia-stage-five-pilot/versions/2)

The second research sample met the 38/40 threshold. Exclude S17 and S37 for substantive issues and S16, S26 and S28 for notation or spelling. The pilot uses only the 35 remaining individually reviewed abstracts. Hold the 344 unsampled research rows from version 1 as well. These cuts apply to research only. The four mathematical and algorithmic generators are still sample-reviewed, with computational checks on every retained example. No research result was independently reproduced.

Version 1 is retained for audit. To reproduce its selection from the current source, omit the post-shuffle review block from the line defining `omit` through the assertion on 6,203 records. The four S sample files deliberately show the original 40 items in both versions.

**Use version 2 only.** Kaggle completed the final parent comparison for all 6,203 records and 1,642,565 content tokens. The table above changes only in R, now 35 records and 9,005 tokens, comprising 18 robotics, 8 mathematics and 9 physics abstracts. See [final checksums and counts](pilot-summary.json).
