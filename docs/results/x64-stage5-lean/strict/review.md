# Step 5C · Strict Lean review · 14 December 2026

**Pass for a candidate training subset.** I rated 39/40 substantive (97.5%). The target was at least 38. All 40 compiled in context and printed only permitted axioms or none. This is one sample, not a guarantee that 95% of the population qualifies. The stricter selection favors lengthy tactic proofs and can miss concise insights. It provides formal examples, with no guarantee of natural-language transfer.

[Private Kaggle CPU job, version 1](https://www.kaggle.com/code/subhajitlucky/kalia-lean-strict-cpu/versions/1) · [Manifest](manifest.json) · [Replay by name and source line](replay.json) · [Previous review](../review.md)

The private output folder lean-strict contains 3,088 training records from 733 modules with 1,213,885 content tokens. Use it in place of the previous Lean set because every example is a subset of that set. The 30 development examples are unchanged. Preserve LICENSE, NOTICE.txt and JSONL headers. Read train.bin as little-endian uint16 GPT-2 IDs with EOS 50256. Each JSONL offset counts tokens, and length excludes EOS.

The offline job pinned the original manifest, checked every parent file digest and compared each new record and token span against the parent after repacking. It retained proofs with at least 45 whitespace-separated body words, five body lines and half the declaration characters in the body. At least two structural markers, one from the narrower reasoning list, and a transformation or construction marker were required. See [selection code](../../../../tools/lean_strict.py). These text patterns are screening heuristics.

Seed 5303 sampled 40 without replacement from the 3,078 remaining after excluding the ten retained members of the previous sample. No substitutions. The job reinserted the exact excerpt with the original attributes, imported definitions and section context. Lean 3.33.0 recompiled each module and queried the declaration's axioms. This checks boundaries in context. Other records inherit the parent checks and did not undergo this extra source replay.

## Individual judgments

As before, substantial means that the excerpt demonstrates a reusable mathematical step. Routine repackaging alone gets a limited rating. The order matches review.txt in the private output. The replay file maps the same numbers to full theorem names, source positions and hashes.

| # | Topic | Rating | Reason |
|---|---|---|---|
| 1 | Conformal angles | Substantial | Separates zero vectors before cancelling the scalar through its squared norm. |
| 2 | Rational division | Substantial | Handles a zero numerator in the divisor before deriving the fraction by inversion and multiplication. |
| 3 | Cosine of π/6 | Substantial | Uses a squared identity and positivity to select the correct square root. |
| 4 | Interchanging limit bounds | Substantial | Uses countable intersection to obtain simultaneous eventual bounds before applying monotonicity. |
| 5 | Finite minimum | Substantial | Excludes failed search by a witness, then proves equality by minimality in both orders. |
| 6 | Discrete valuation | Substantial | Counts irreducible factors and shows their associate classes form a repeated multiset. |
| 7 | Game outcomes | Limited | Two sign tests enumerate outcomes, but repeated tactic attempts mostly package existing hypotheses. No winning strategy is derived. |
| 8 | Seminorm positivity | Substantial | Applies the triangle inequality to x and its negative, then removes a positive factor. |
| 9 | Maximal ideal preimage | Substantial | Maps a strict enlargement forward and pulls the top ideal back using surjectivity. |
| 10 | Finite presentation | Substantial | Transports generators through variable renamings and verifies finite generation of the kernels in both directions. |
| 11 | Cycle support | Substantial | Reaches a moved point by iteration to establish the missing support inclusion. |
| 12 | Generalized eigenspaces | Substantial | Identifies a pulled-back kernel with a doubled power and uses stabilization at the dimension. |
| 13 | Cantor function | Substantial | Chooses the first differing digit and derives a strict inequality in either orientation. |
| 14 | Subobject factorization | Substantial | Inducts on the finite set and tracks whether the witness was newly inserted. |
| 15 | Piecewise continuity | Substantial | Glues frontier limits and excludes the opposite closure at other points. |
| 16 | Polynomial limits | Substantial | Transfers convergence to the leading term, separating the zero polynomial before restricting degree. |
| 17 | Duplicate-free permutations | Substantial | Compares insertion indices by trichotomy and derives collisions or contradictions. |
| 18 | Product orders | Substantial | Extracts nested monotone subsequences and composes the index embeddings. |
| 19 | Circle lifts | Substantial | Inserts an intermediate point and rewrites by semiconjugacy to combine two distance bounds. |
| 20 | Full-dimensional subspace | Substantial | Extends a basis and uses equal cardinalities to rule out additional basis elements. |
| 21 | Derangements | Substantial | Counts singleton complements and translates a recursive equivalence into a cardinal sum. |
| 22 | Artinian modules | Substantial | Builds a linear map from a finite product and proves surjectivity from a spanning witness. |
| 23 | Product prime ideal | Substantial | Proves properness by projection and lifts the first component's prime alternative. |
| 24 | Free group reduction | Substantial | Inducts over reduction paths and distinguishes internal reduction from cancellation at the head. |
| 25 | Hausdorff distance | Substantial | Uses finiteness and positivity to move a strict inequality and witness between extended and real distances. |
| 26 | Trimmed measure | Substantial | Transfers integrability, reduces both integrals to sums and compares measurable fibers. |
| 27 | Empty products | Substantial | Distinguishes an empty ambient type from an empty constrained coordinate after negating existence. |
| 28 | Generated topology | Substantial | Inducts on generated opens, deriving the restricted preimage rules for intersections and unions. |
| 29 | Subring closure | Substantial | Nested inductions extend multiplication over sums and negatives, then prove reverse inclusion. |
| 30 | Finite field order | Substantial | Counts vectors over the prime field and rules out dimension zero by separating zero and one. |
| 31 | Series composition | Substantial | Proves there is only one composition of one and reduces the coefficient sum to that term. |
| 32 | Witt vectors | Substantial | Tests ghost components on lifted integers and transfers polynomial evaluations by injectivity. |
| 33 | Weak sequences | Substantial | Converts an indexed occurrence into a terminating head observation and recovers the tail by uniqueness. |
| 34 | Cycle decomposition | Substantial | Uses duplicate-free membership and a moved point to compare cycle lists via their products. |
| 35 | Prefix preservation | Substantial | Inducts over lists, matching heads before cancelling the shared filtered prefix. |
| 36 | Antiperiodicity | Substantial | Splits multiples by parity and normalizes the double shift to use periodicity or sign reversal. |
| 37 | Polynomial content | Substantial | Isolates the leading index in the support and proves the other coefficients survive erasure. |
| 38 | Inverse matrix powers | Substantial | Separates singular matrices and explicitly moves cancellable factors during induction. |
| 39 | Inverse semiconjugacy | Substantial | Handles zeros before deriving the nonzero conditions for passage to units. |
| 40 | Infinite cardinal square | Substantial | Orders pairs by maximum coordinate and bounds initial segments using finite cases and well-founded induction. |
