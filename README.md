# Active Fire Localization and Suppression with a Drone under Uncertainty

This repository contains the implementation of a Partially Observable Markov Decision Process (POMDP) framework for an autonomous firefighting drone. The project simulates a UAV operating in a partially observable indoor environment where it must locate and extinguish dynamic fires while navigating obstacles and managing limited battery life.

This work benchmarks four distinct decision-making agents:

1. **Greedy (Reactive Baseline)**
2. **Deep Q-Network (DQN)**
3. **POMCP (Partially Observable Monte Carlo Planning)**
4. **POMCPOW (POMCP with Observation Widening)**

## 📂 File Structure

* **`POMCPOW_V3.py`**: The latest version of the simulation on a larger **20x20 grid**. It includes the implementation of all four agents (Greedy, DQN, POMCP, POMCPOW) and the main training/visualization loop.
* **`POMCPOW_V2.py`**: The version used for the experiments described in the report (smaller **8x8 grid**). Useful for faster debugging or reproducing the paper's specific results.
* **`Simulator.py`**: A standalone, lightweight simulator visualization script useful for testing the environment dynamics without the heavy planning overhead.
* **`fire_drone_dqn_final.pth`**: The saved PyTorch model weights for the trained DQN agent.

## 🚀 Getting Started

### Prerequisites

You will need Python 3.x and the following libraries. If you intend to train or run the DQN agent, PyTorch is required.

```bash
pip install numpy matplotlib torch

```

*Note: The code automatically detects if CUDA (NVIDIA) or MPS (Mac M-series) acceleration is available for Deep RL training.*

### Running the Simulation

To run the full experiment (Training DQN + Generating GIFs for all agents), run the main script:

```bash
python POMCPOW_V3.py

```

**What happens when you run this?**

1. **DQN Training:** The script first trains the Deep Q-Network for 20,000 episodes. (If a model file already exists, you can comment out `dqn_agent.train_loop()` in the `__main__` block to skip this).
2. **Visualization:** It then runs 5 test episodes for every agent (`Greedy`, `DQN`, `POMCP`, `POMCPOW`).
3. **Output:** The results (GIF animations of the drone's path) are saved in the `results_gifs_20_By_20` folder.

## ⚙️ Configuration & Settings

You can modify the simulation environment and algorithm parameters directly in the "HYPER-PARAMETERS" section at the top of `POMCPOW_V3.py` (or `V2.py`).

### Environment Settings

* `GRID_SIZE`: Dimensions of the map (e.g., `20` for 20x20).
* `N_OBSTACLES`: Number of static walls generated.
* `N_INITIAL_FIRES`: Number of fire clusters at the start.
* `PROB_SPREAD`: Probability (0.0 - 1.0) that fire spreads to a neighbor cell each step.
* `SENSOR_NOISE`: Probability (0.0 - 1.0) of a sensor reading error (false positive/negative).

### Agent Parameters

* **POMCPOW/POMCP**:
* `POMCPOW_SIMS`: Number of MCTS simulations per step (default: `2500`). Increase for smarter behavior, decrease for speed.
* `MAX_DEPTH`: The planning horizon (how many steps ahead the agent looks).


* **Deep RL (DQN)**:
* `RL_TRAIN_EPISODES`: Total training episodes (default: `20000`).
* `RL_LR`: Learning rate.



## 📊 Methodology

The problem is modeled as a POMDP where the state includes the drone's position, battery level, and the true fire grid configuration.

* **Action Space:** 8 movement directions, 1 Scan action (reduce local entropy), 1 Extinguish action.
* **Observation:** A noisy 3x3 local grid around the drone.
* **Belief State:** Maintained using a Particle Filter that updates based on observations and reinvigoration logic to handle dynamic fire spread.

For a full technical explanation, please refer to the project report included in this repository.

## 📝 Authors

* **Jainik Mehta** - *Rensselaer Polytechnic Institute*
