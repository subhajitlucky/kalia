# Elementary equation-writing exam

200 questions reserved for final testing, with 40 disjoint development questions. Each split balances addition, subtraction, multiplication and division by upstream problem type. Inputs are raw narratives and questions; the expected output is an arithmetic expression. The scorer reports expression-tree agreement (allowing commuted sums and products) and numeric answer agreement separately. Algebraically equivalent derivations can miss the stricter metric.

**Source.** Patel, Bhattamishra and Goyal, [SVAMP](https://github.com/arkilpatel/SVAMP/tree/78e727689e1c1bebfc4be39c446898e8e10b0518), NAACL 2021. The [MIT notice](SVAMP-LICENSE) accompanies the selection. This is a public challenge set held out from the new recipe. Prior exposure by existing checkpoints is unknown. Normalized duplicate bodies and questions were excluded across both splits; related story families can still occur. One upstream item (chal-680) did not pass arithmetic-answer validation and was excluded before sampling.

**Baseline.** A fixed keyword-and-number solver produced an expression on 78/200 and matched the reference equation on 29/200. Abstentions count as wrong. On development it scored 3/40. Predictions are in [rule-results.json](rule-results.json).

**Freeze.** Exam SHA-256: bf008a72d2fef779183093a6d7677b297b65a64595e50b98b3cfb99111c615fd. Development SHA-256: 73ec125fd8ed842429f6245a296922e6403939dc8ef5303ded5654d55a125051. Future model and prompt selection should use development only. Additional solver tuning on the exam would invalidate its use for that solver.

**Pilot.** Fresh three-layer byte-level GPT. The first 120 updates mix procedural arithmetic and prose from six CPython standard-library modules (Python license included in the private run). The following 480 optimize equation completion on rule-generated examples. Greedy decode uses a 32-token limit and the first line. The frozen N4 equation specialist sees the same raw development prompts. It uses its original GPT-2 tokenizer, so the same token limit represents different lengths. CPython docstrings serve as a small plumbing test, not a representative general-language corpus. Procedural templates have not received independent human review.

Rebuild from the repository root with `python tools/prepare_school_exam.py /path/to/SVAMP.json /tmp/kalia-school-pilot`. Only the development split is packaged for Kaggle. [Generator, scorer and training code](../../tools/kalia_school_math.py)

**Outcome.** On the 40 development questions the 672,768-parameter scratch model emitted 39 parseable expressions and one correct equation. The frozen N4 specialist produced zero parseable first-line expressions under this prompt. The simple rules matched three equations. Scores were recomputed from the [saved predictions](pilot-results.json). The pilot used Kaggle CPU; neither model saw the 200-question final exam during this run. This recipe did not earn a 150M training run.
