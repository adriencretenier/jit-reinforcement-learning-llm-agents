# Just-In-Time Reinforcement Learning — Reproduction & Extension

> 🚧 **Work in progress** — final report and code due **January 2027**.

Reproduction and extension of **"Just-In-Time Reinforcement Learning: Continual Learning in LLM Agents Without Gradient Updates"** (Li et al., ICML 2026), carried out as the research project of the *Data Stream Processing* course (MSc Data Science, École Polytechnique).

- 📄 Paper: [ICML 2026 poster](https://icml.cc/virtual/2026/poster/61517)
- 💻 Original code: [JitRL](https://anonymous.4open.science/r/JitRL-D485)

## The paper in one paragraph

JitRL lets a deployed LLM agent keep improving **without any gradient update**. The agent stores past trajectories in a non-parametric memory, retrieves the relevant ones at decision time to estimate action advantages, and uses these estimates to re-weight the LLM's output logits. This update is the closed-form solution of a KL-constrained policy-optimization objective.

## Project goals

1. **Reproduce** the paper's experiments with the released code and compare our results with the reported ones on the same benchmarks.
2. **Analyse** 1–2 limitations of the method from a streaming / online-learning perspective.
3. **Extend** the method with a proposed fix for one of them, and evaluate it.

## Status

- [x] Paper study
- [ ] Reproduction of the main results
- [ ] Limitations & proposed extension
- [ ] Final report (PDF)

## Repository structure (planned)

```
├── report/        # scientific report (PDF)
├── src/           # reproduction & extension code
├── experiments/   # configs and run scripts
└── results/       # tables and figures
```

## Author

Antoine Chosson, Jad El Azzi, Adrien Créténier — MSc Data Science, École Polytechnique
