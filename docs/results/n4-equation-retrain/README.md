# N4 equation specialist

Private [Kaggle CPU run](https://www.kaggle.com/code/subhajitlucky/kalia-n4-equation-retrain). The candidate starts from N4 and updates 1,048,576 existing query/key/value and attention output projection weights in its final transformer block. All other weights stay frozen. The standard GPT checkpoint is an inference export without optimizer state.

The rule-generated dataset contains 512 training pairs, 64 development pairs, and 128 test pairs. Each pair reverses the comparison while preserving the requested person. Test names and four test wording templates are held out. Inputs normalize the requested and known people to Alex and Bob and end with the known quantity. Scoring selects between the next-token logits for a space-prefixed plus or minus. This measures operation selection with structured preprocessing. Full equation generation and general language ability were not evaluated.

| Arm | Correct signs / 256 | Both signs correct / 128 pairs |
|---|---:|---:|
| Frozen N4 | 128 | 0 |
| Fine-tuned N4 | 189 | 64 |
| Handwritten comparison rule | 256 | 128 |

Development pair accuracy selected epoch 10. Training pair accuracy was 484/512. Test pair counts by wording, in generator order, were 29/32, 2/32, 18/32 and 15/32. These scores cover one run on four synthetic wording templates. The weakest template introduced the comparison with “Taking [person] as a reference.”

[Training and dataset generator](../../../tools/kalia_n4_equation_retrain.py) · [Predictions and hashes](results.json)
