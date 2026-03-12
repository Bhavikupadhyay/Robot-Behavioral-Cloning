# Behavioral Cloning for Continuous Robot Control

A PyTorch implementation of **behavioral cloning** evaluated on continuous control tasks from the MuJoCo / OpenAI Gym benchmark suite.

Developed as part of USC CSCI 545: Introduction to Robotics.

---

## Background

Designing explicit controllers for high-dimensional robotic tasks is often intractable. **Behavioral cloning** sidesteps this by treating the problem as supervised learning: given state-action pairs from an expert policy, a neural network is trained to replicate that mapping.

This project implements that pipeline for tasks like `HalfCheetah` and `Ant`:
- A **replay buffer** stores trajectories collected from a pretrained expert.
- An **MLP policy** is trained end-to-end using the Adam optimizer, minimizing MSE loss against expert actions.
- **Hyperparameter sweeps** over learning rates and network depth are logged to analyze convergence and identify overfitting.

The key limitation of behavioral cloning — compounding distributional shift — becomes evident in evaluation, motivating approaches like DAgger.

## Structure

```
src/          Training code, policy definition, and notebook
results/      Evaluation logs, model checkpoints, and plots
docs/         Assignment PDFs
```

## Contents

| Path | Description |
|---|---|
| `src/copy_of_csci545_hw5_starter.py` | Training loop, dataset loading, MLP policy |
| `src/Copy_of_CSCI545_HW5_starter.ipynb` | Notebook version |
| `src/cs545_f2024/` | Course-provided environment and expert policy |
| `results/results.json` | Evaluation metric summary |
| `results/varying_lrs.png` | Loss curves across learning rates |
| `results/varying_lrs_all_in_one.png` | Comparison plot |
| `results/final_results/` | Saved checkpoints and logs |
| `docs/` | HW5 instructions and submitted answers |

## Usage

```bash
pip install torch torchvision numpy matplotlib gymnasium
python src/copy_of_csci545_hw5_starter.py
```

## Reference

Task descriptions and performance targets are in `docs/HW5_instructions.pdf`. Written analysis is in `docs/545_Homework_5_Answers.pdf`.
