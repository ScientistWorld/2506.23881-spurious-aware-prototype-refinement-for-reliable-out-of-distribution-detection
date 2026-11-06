# Spurious-Aware Prototype Refinement for Reliable Out-of-Distribution Detection

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.23881"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.23881-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.23881](https://arxiv.org/abs/2506.23881) |
|:---|:---|

## Summary

The paper proposes SPROD, a post-hoc OOD detector for settings where ID data contains spurious correlations. It refines class prototypes into subgroup prototypes using misclassification patterns in the training embeddings, then scores test samples by nearest-prototype distance. This workspace implements the SPROD algorithm and evaluates it on a controlled SP-OOD feature benchmark with AUROC, FPR@95, AUPR-IN, and ID accuracy.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-luna-xhigh` | +13.1 |
| `gpt-5.5-xhigh` | -1.8 |
| `gpt-5.6-terra-xhigh` | -20.6 |
| `gpt-5.6-sol-xhigh` | -364.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2506.23881 --mode innovate --agent claude-code
sw evaluate 2506.23881
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

