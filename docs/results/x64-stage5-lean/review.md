# Lean sample review · 14 December 2026

The sample is the original 40 training records drawn without replacement with seed 5302. No replacements or development records. The [build manifest](build-v4.json) pins the input. The table follows the original preview order.

A substantial proof exposes a reasoning step the reader can reuse, such as a witness, estimate, induction, duality argument, case analysis or conversion of hypotheses. A short proof can qualify. A projection, repackaging of existing implications or routine specialization alone receives a limited rating. A broken boundary or unverified assumption blocks acceptance independently of this rating. These are formal Lean examples for a model that will also need other sources for worked prose.

| # | Declaration | Rating | Reason |
|---|---|---|---|
| 1 | ennreal.tendsto.div | Substantial | Turns division into multiplication by an inverse and checks the zero and infinity side conditions. |
| 2 | list.argmax_cons | Substantial | Reverse induction handles empty tails, ties and order comparisons explicitly. |
| 3 | submodule.mem_span_insert' | Substantial | Constructs the negative coefficient in both directions to move a term across an equality. |
| 4 | cauchy_seq_finset_of_norm_bounded | Substantial | Transfers a small-tail bound using nonnegativity and the norm of a finite sum. |
| 5 | matrix.is_unit_nonsing_inv_det_iff | Substantial | Separates the empty index case before using contraposition and the zero determinant. |
| 6 | measure_theory.measure.ae_le_iff_absolutely_continuous | Substantial | Converts null sets into almost-everywhere nonmembership, then transports the predicate. |
| 7 | nat.of_digits_lt_base_pow_length | Limited | Eliminates bases zero and one. The primed lemma supplies the entire digit estimate. |
| 8 | linear_independent.extend_subset | Limited | Extracts one field of an existence witness with no extension argument. |
| 9 | pgame.lt_iff_le_not_le | Substantial | Combines numericity with the game-specific reverse-order negation law. |
| 10 | tangent_map_comp_at | Substantial | Unfolds the bundle map and applies the derivative chain rule at the base point. |
| 11 | convex_on_iff_slope_mono_adjacent | Limited | Packages two pre-existing implications without deriving either slope inequality. |
| 12 | list.perm.length_eq | Substantial | Recurses over permutation constructors and composes equalities in the transitive case. |
| 13 | asymptotics.is_O_with.join' | Substantial | Weakens both bounds to a common maximum before joining filters. |
| 14 | norm_eq_infi_iff_inner_eq_zero | Substantial | Restricts scalars and recovers the imaginary component by multiplying a vector by negative i. |
| 15 | list.perm.erase | Substantial | Splits on membership, transports membership and cancels the common head. |
| 16 | nat.prime_def_min_fac | Substantial | Rules out the unit divisor and uses primality of the minimum factor for the converse. |
| 17 | pi_generate_from_eq_fintype | Substantial | Constructs a full open box by choosing neighborhoods for unrestricted coordinates. |
| 18 | filter.tendsto.rpow_const | Substantial | Isolates the zero exponent and derives strict positivity in the remaining branch. |
| 19 | measure_theory.integral_nonpos_of_ae | Substantial | Negates an almost-everywhere bound and transports positivity through the integral. |
| 20 | fin.pred_above_below | Substantial | Derives a second bound by transitivity to eliminate both conditional branches. |
| 21 | list.is_prefix.filter | Substantial | Extracts a suffix witness and distributes filtering over concatenation. |
| 22 | contract_left_assoc_coevaluation | Substantial | Reduces tensor equality to dual basis evaluation and collapses a finite sum. |
| 23 | multilinear_map.bound_of_shell | Substantial | Handles zero coordinates before rescaling each input and cancelling a positive product. |
| 24 | is_atom.Iic | Substantial | Transports non-bottom and minimality through subtype equality. |
| 25 | is_open_prod_iff | Substantial | Converts the neighborhood criterion to a product basis and reorganizes witnesses. |
| 26 | nat_ceil_lt_add_one | Substantial | Moves addition through the ceiling and reduces to the successor inequality. |
| 27 | Class.to_Set_of_Set | Substantial | Uses injectivity to transport a predicate and constructs the converse witness. |
| 28 | formal_multilinear_series.radius_eq_top_iff_summable_norm | Substantial | Derives a geometric majorant for each finite radius and applies comparison. |
| 29 | hahn_series.summable_family.hsum_smul | Substantial | Establishes support restrictions and finiteness before exchanging coefficient sums. |
| 30 | measure_theory.outer_measure.exists_measurable_superset_forall_eq_trim | Substantial | Intersects a countable family of measurable supersets and proves both bounds. |
| 31 | affine_independent.affine_span_eq_of_le_of_card_eq_finrank_add_one | Limited | Rewrites the index set as the universal finset and delegates the dimension argument. |
| 32 | principal_seg.irrefl | Substantial | Turns the image of the top element into a strict self-inequality. |
| 33 | mv_polynomial.pderiv_X | Substantial | Reduces to a singleton coefficient and handles equal and unequal variables explicitly. |
| 34 | pow_lt_pow_iff_of_lt_one | Substantial | Moves decreasing powers to the dual order and reflects strict inequalities. |
| 35 | zorn.zorn_superset | Substantial | Uses order duality and reverses the chain relation to obtain a minimal element. |
| 36 | ennreal.infi_mul_of_ne | Substantial | Uses division to prove the reverse bound under nonzero and finite hypotheses. |
| 37 | measure_theory.measure.haar.index_pos | Substantial | An empty finite cover contradicts the existence of an interior point. |
| 38 | measure_theory.outer_measure.trim_eq_infi | Limited | Swaps infima and supplies standard premises to an existing induced-measure formula. |
| 39 | lie_module.is_trivial_iff_max_triv_eq_top | Substantial | Uses extensionality forward and rewrites membership in the top submodule backward. |
| 40 | measure_theory.vector_measure.map_smul | Substantial | Separates measurable pushforward from the default branch for nonmeasurable maps. |

## Decision

**Hold version 4.** 35/40 substantive (87.5%) falls below the 36/40 requirement. Items 7, 8, 11, 31 and 38 are valid but offer too little worked reasoning for this goal. The best examples include 14, 17, 22, 23, 28 and 29. This small sample cannot certify the entire corpus or predict training gains.

For a new candidate, prioritize explicit intermediate claims, case analyses, witness constructions and calculation chains. Keep compact arguments that demonstrate a technique such as order duality. Apply selection rules across the whole training split and review a fresh sample while keeping the graph development split fixed. Removing five sampled records alone would bias the result.

## Compilation evidence

All 40 exact excerpts recompiled inside their original modules with Lean 3.33.0 on [private Kaggle CPU](https://www.kaggle.com/code/subhajitlucky/kalia-lean-review-cpu). The [first run](replay-v1.json) passed 39. The matcher stopped before compiling item 40 because a comment at line 644 had been stripped. The [retry](replay-v2.json) skipped that comment and passed with the same excerpt. Each inserted declaration was followed by an axiom query. The outputs contain only propext, quot.sound, classical.choice or no axioms. Imports, attributes, notation and section variables were preserved. Standalone compilation was not tested.
