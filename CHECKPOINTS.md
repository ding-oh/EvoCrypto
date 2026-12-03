# Trained models

Both models are sequence-only EvoCrypto models trained on the four-fold development set of
Cryptobase, seed 0, with representative homologs chosen as `scripts/predict.py` chooses them by
default. Each folder holds four fold models, averaged at prediction, and a `model.json` with the
number of homologs the model was trained with. A fold file holds the weights, the decision threshold
(0.5) and the architecture options.

| Model | Homologs | Model in the paper | Used by |
|---|---|---|---|
| `sequence_h4` | 4 | sequence-only H4 | the default |
| `sequence_h0` | 0 | sequence-only H0 | `--model sequence_h0` |

| File | SHA-256 |
|---|---|
| `sequence_h4/fold_0.pth` | `2bf78f451a11dc574fad42eca4bfe633b98c9e977ea6ad7663f44e0af2da133a` |
| `sequence_h4/fold_1.pth` | `11eaff82d5dc915e6962a1b40fbc4c944feaeaf9fab8b192f14c730a91cf8ff6` |
| `sequence_h4/fold_2.pth` | `66e88b77baecbbe645b2dc947a9727161521da4ca8a777e8319101570a4cbe5a` |
| `sequence_h4/fold_3.pth` | `42d14e716a27b5745a3981b56a9c4657240b27978f0b4b51de80c14d38f338d1` |
| `sequence_h0/fold_0.pth` | `1cdf73c920f25fc650e17635a64902c0ba9f2e9552d6a5d2315666cadcd2d9cd` |
| `sequence_h0/fold_1.pth` | `91d3c5c7ceeee3f574f0110897191afb663ad2102936d38fc6e86fa063b3aeb5` |
| `sequence_h0/fold_2.pth` | `f86b663026f943c77b5e6c3cacf05db33cadbf333b47ca84813b828f721b4e47` |
| `sequence_h0/fold_3.pth` | `475fd175450756920c898708c93b2282f05efe329ff7bd7cc8352e608c75378f` |

```bash
sha256sum evocrypto/checkpoints/*/fold_*.pth
```
