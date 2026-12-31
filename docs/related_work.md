# Prior work and what is new here

Searched 1 January 2027 (Exa, general web search, Lacuna's index of arXiv, OpenReview and proceedings).
Not found is not proof of absence: repeat the search before submitting anywhere.

## Verdict

No paper was found on unlearning in federated semi-supervised learning. Both halves of the idea exist separately,
so neither may be claimed as new on its own.

| | Pseudo-labels carry forgotten data | Forgotten knowledge returns after unlearning |
|---|---|---|
| Centralized | PALMU (ICLR 2027) | Siddiqui et al. (NeurIPS 2025) |
| Federated, supervised | does not apply | FedOSD (AAAI 2025), FedCARE (IJCAI 2026), Lethe (2026) |
| **Federated, semi-supervised** | **this work** | **this work** |

The question itself was posed publicly in the University of Sydney vacation project CS2026-27/20, "Federated
semi-supervised unlearning" (supervisor Wei Bao), which notes that existing methods "may not effectively remove the
influence propagated through unlabeled data training". This work is an attempt at that question and should say so.

## Closest papers

1. **Pseudo-Label-Aware Unlearning of Labeled Data in Self-Training (PALMU)**, ICLR 2027, authors not yet public.
   [Reviews and abstract](https://potentialpaper.com/s/55208). Deleting a labeled record is not enough if pseudo-labels
   made with it stay in use. *Difference:* centralized, one round of self-training, frozen features, random deletions.
   Its reviewers asked about learned features, repeated rounds and removing a whole class, which are the setting here.
2. **Lethe**, W. Wu et al., [arXiv:2601.22601](https://arxiv.org/abs/2601.22601). Names "knowledge resurfacing":
   training on the remaining clients brings forgotten knowledge back within a few rounds. *Difference:* supervised only.
3. **FedOSD**, Z. Pan et al., AAAI 2025, [arXiv:2412.20200](https://arxiv.org/abs/2412.20200). Shows "model reverting"
   during recovery and prevents it by projecting gradients. *Difference:* supervised only. A possible baseline.
4. **FedCARE**, Y. Li et al., [IJCAI 2026](https://ijcai.org/proceedings/2026/621). Recovery that resists relearning by
   freezing the backbone. *Difference:* supervised only.
5. **From Dormant to Deleted**, S. A. Siddiqui et al.,
   [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/bbeafbaa60ee03f2c3135be71ebd5d06-Paper-Conference.pdf).
   Fine-tuning on retained data alone restores forgotten accuracy in centralized vision models.
6. **Federated Unlearning with Knowledge Distillation**, C. Wu et al., 2022,
   [arXiv:2201.09441](https://arxiv.org/abs/2201.09441). Repairs the unlearned model by letting the *original* model
   label unlabeled data. H. Kwon et al., [Sci. Rep. 2026](https://doi.org/10.1038/s41598-026-51158-x), do the same on
   the remaining clients. *Relevance:* this common practice is what our labeler experiments call into question.

## Background to cite

- **Knowledge permeation:** Z. Liu et al., "A survey on federated unlearning", ACM Comput. Surv. 2024,
  [arXiv:2310.20448](https://arxiv.org/abs/2310.20448). A client's knowledge reaches others through the shared model.
  Pseudo-labels are a second route, through the training targets rather than the weights.
- **Unlearning from weakly supervised learning:** Y. Tang et al., [IJCAI 2024](https://ijcai.org/proceedings/2024/0553.pdf).
- **One client steering others' pseudo-labels, as an attack:** Y. Liu et al., "Poisoning semi-supervised federated
  learning via unlabeled data", [arXiv:2012.04432](https://arxiv.org/abs/2012.04432).
- **Federated semi-supervised learning survey:** Z. Song et al., [IJCAI 2024](https://ijcai.org/proceedings/2024/911).

## What can be claimed, if the experiments support it

1. First measurement of how pseudo-labels carry a departed client's influence into the other clients' training.
2. Causal evidence: blocking only those pseudo-labels removes the excess, and blocking another class does not.
3. The choice of labeler during recovery is a separate leak that supervised studies of resurfacing cannot see.
4. A simple remedy: keep the original model as labeler but drop its pseudo-labels for the forgotten class.
