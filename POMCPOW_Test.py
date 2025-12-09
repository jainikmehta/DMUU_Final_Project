import numpy as np
import matplotlib.pyplot as plt
import random
import copy
import time
from math import sqrt, log
import os
import collections

# Try importing torch for Deep RL
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    HAS_TORCH = True
    
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    else:
        DEVICE = torch.device("cpu")
except ImportError:
    print("WARNING: PyTorch not found.")
    HAS_TORCH = False
    DEVICE = None

# ==========================================
# 0. CONFIGURATION FOR BATCH TESTING
# ==========================================

# --- Testing Config ---
N_TEST_EPISODES = 50   # As requested
OUTPUT_FOLDER = "test_plots2"

# --- Environment ---
GRID_SIZE = 8
N_OBSTACLES_TRAIN = 5     # The density they trained on
N_OBSTACLES_TEST = 10     # The high density test
N_INITIAL_FIRES = 1
PROB_SPREAD = 0.01       
PROB_EXTINGUISH = 1.0
BATTERY_MAX = 60          
SUPPRESSANT_MAX = 5
SENSOR_NOISE = 0.05      

# --- POMCPOW Parameters (Reduced for Batch Speed) ---
# NOTE: 2500 sims takes ~2s. 1000 eps * 2s = 33 mins per agent.
# We use 200 here to make the script finish in reasonable time (~2-3 hours total).
# You can increase this if you have time.
POMCPOW_SIMS = 200      
MAX_DEPTH = 30           
UCB_C = 80.0             
WIDENING_K = 5.0         
WIDENING_ALPHA = 0.3     

POMCP_SIMS = 200

# --- Deep RL Config ---
RL_MODEL_PATH = "fire_drone_dqn_final.pth"

# --- Encoding ---
EMPTY = 0
WALL = 1
FIRE = 2

ACTIONS = list(range(10))
MOVES = [(-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1)]

# ==========================================
# 1. CLASSES (Environment & Agents)
# ==========================================

class FireDroneEnv:
    def __init__(self, seed=None, n_obstacles=N_OBSTACLES_TRAIN):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.grid_size = GRID_SIZE
        self.n_obstacles = n_obstacles
        self.state = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        self.drone_pos = (0, 0)
        self.drone_health = 1
        self.battery = BATTERY_MAX
        self.suppressant = SUPPRESSANT_MAX
        
        self._generate_environment()

    def _generate_environment(self):
        # Walls
        count = 0
        while count < self.n_obstacles:
            rx, ry = np.random.randint(0, self.grid_size, 2)
            if self.state[rx, ry] == EMPTY and (rx, ry) != (0,0):
                self.state[rx, ry] = WALL
                count += 1

        # Fire
        count = 0
        while count < N_INITIAL_FIRES:
            rx = np.random.randint(1, self.grid_size)
            ry = np.random.randint(1, self.grid_size)
            if self.state[rx, ry] == EMPTY:
                self.state[rx, ry] = FIRE
                count += 1

    def clone(self):
        new_env = FireDroneEnv.__new__(FireDroneEnv)
        new_env.grid_size = self.grid_size
        new_env.n_obstacles = self.n_obstacles
        new_env.state = self.state.copy()
        new_env.drone_pos = self.drone_pos
        new_env.drone_health = self.drone_health
        new_env.battery = self.battery
        new_env.suppressant = self.suppressant
        return new_env

    def is_done(self):
        return self.battery <= 0 or self.drone_health <= 0 or np.sum(self.state == FIRE) == 0

    def step(self, action):
        reward = -1.0 # Step cost

        if action < 8: # Move
            dx, dy = MOVES[action]
            nx, ny = self.drone_pos[0] + dx, self.drone_pos[1] + dy

            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                if self.state[nx, ny] == WALL:
                    reward = -100.0 # Crash
                    self.drone_health -= 1
                else:
                    self.drone_pos = (nx, ny)
                    self.battery -= 1
            else:
                reward = -50.0 # Hit boundary

        elif action == 8: # Scan/Stay
            self.battery -= 1
            reward = -2.0 

        elif action == 9: # Extinguish
            self.battery -= 1
            self.suppressant -= 1
            if self.state[self.drone_pos] == FIRE:
                if random.random() < PROB_EXTINGUISH:
                    self.state[self.drone_pos] = EMPTY
                    reward = 500.0
            else:
                reward = -10.0

        # Fire Dynamics
        if np.random.random() < 0.5:
            fires = np.argwhere(self.state == FIRE)
            for r, c in fires:
                for dr, dc in [(0,1), (0,-1), (1,0), (-1,0)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                        if self.state[nr, nc] == EMPTY and random.random() < PROB_SPREAD:
                            self.state[nr, nc] = FIRE

        # Success check
        if np.sum(self.state == FIRE) == 0:
            reward += 500.0 

        obs = self._get_observation()
        return obs, reward, self.is_done()

    def _get_observation(self):
        obs = np.full((3, 3), WALL)
        cx, cy = self.drone_pos
        for i in range(3):
            for j in range(3):
                gx, gy = cx - 1 + i, cy - 1 + j
                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    true_val = self.state[gx, gy]
                    if random.random() < SENSOR_NOISE:
                        if true_val == FIRE: obs[i,j] = EMPTY
                        elif true_val == EMPTY: obs[i,j] = random.choice([EMPTY, FIRE])
                        else: obs[i,j] = true_val
                    else:
                        obs[i, j] = true_val
        return tuple(obs.flatten())

# --- Planner Helpers ---
class ActionNode:
    def __init__(self):
        self.N = 0; self.V = 0.0; self.children = {}

class SearchNode:
    def __init__(self):
        self.N = 0; self.V = 0.0; self.action_nodes = {}; self.belief = [] 

def heuristic_rollout(state, depth, gamma=0.95):
    if depth >= MAX_DEPTH or state.is_done(): return 0
    obs_grid = np.array(state._get_observation()).reshape((3,3))
    
    if obs_grid[1,1] == FIRE: action = 9
    else:
        fires = np.argwhere(obs_grid == FIRE)
        if len(fires) > 0:
            r, c = fires[0]
            try: action = MOVES.index((r-1, c-1))
            except: action = 8
        else:
            action = random.choice(range(8))

    _, reward, _ = state.step(action)
    return reward + gamma * heuristic_rollout(state, depth + 1, gamma)

def reinvigorate_belief(real_env, count=50):
    particles = []
    obs_grid = np.array(real_env._get_observation()).reshape((3,3))
    sensed_fire = (obs_grid == FIRE).any()

    for _ in range(count):
        p = real_env.clone()
        p.state[p.state == FIRE] = EMPTY
        
        fire_placed = False
        if sensed_fire and random.random() < 0.8: 
             cx, cy = p.drone_pos
             for i in range(3):
                 for j in range(3):
                     if obs_grid[i,j] == FIRE:
                          gx, gy = cx - 1 + i, cy - 1 + j
                          if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
                               p.state[gx, gy] = FIRE
                               fire_placed = True; break
                 if fire_placed: break
        
        needed = N_INITIAL_FIRES - (1 if fire_placed else 0)
        for _ in range(needed):
             rx, ry = np.random.randint(0, GRID_SIZE, 2)
             if p.state[rx,ry] == EMPTY and p.state[rx,ry] != WALL: p.state[rx,ry] = FIRE
        particles.append(p)
    return particles

def update_belief_filter(prev_belief, action, real_obs, env_real):
    new_belief = []
    for state in prev_belief:
        s_prime = state.clone()
        o, _, _ = s_prime.step(action)
        if o == real_obs: new_belief.append(s_prime)
    
    if len(new_belief) < 10: new_belief.extend(reinvigorate_belief(env_real, 100))
    if len(new_belief) > 200: new_belief = random.sample(new_belief, 200)
    return new_belief

# --- Agents ---
class POMCPOW:
    def __init__(self, sims=POMCPOW_SIMS, k=WIDENING_K, alpha=WIDENING_ALPHA):
        self.num_sims = sims
        self.c = UCB_C
        self.k = k
        self.alpha = alpha
        
    def plan(self, root_belief, real_env_snapshot):
        root = SearchNode()
        root.belief = [env.clone() for env in root_belief]
        if not root.belief: root.belief = reinvigorate_belief(real_env_snapshot)

        for _ in range(self.num_sims):
            state = random.choice(root.belief).clone()
            self._simulate(state, root, 0)
            
        best_v = -float('inf'); best_a = 8
        for a, anode in root.action_nodes.items():
            if anode.V > best_v: best_v = anode.V; best_a = a
        return best_a

    def _simulate(self, state, node, depth):
        if depth >= MAX_DEPTH or state.is_done(): return 0

        if len(node.action_nodes) < len(ACTIONS):
            action = random.choice([a for a in ACTIONS if a not in node.action_nodes])
        else:
            action = max(node.action_nodes.keys(), key=lambda a: node.action_nodes[a].V + self.c * sqrt(log(node.N + 1) / (node.action_nodes[a].N + 1e-5)))

        if action not in node.action_nodes: node.action_nodes[action] = ActionNode()
        action_node = node.action_nodes[action]

        next_state = state.clone()
        obs, reward, done = next_state.step(action)
        
        if len(action_node.children) <= self.k * (action_node.N ** self.alpha):
            if obs not in action_node.children: action_node.children[obs] = SearchNode()
        
        if obs not in action_node.children:
             total_reward = reward + 0.95 * heuristic_rollout(next_state, depth + 1)
        else:
             next_node = action_node.children[obs]
             next_node.belief.append(next_state.clone())
             total_reward = reward + 0.95 * self._simulate(next_state, next_node, depth + 1)

        node.N += 1; action_node.N += 1
        action_node.V += (total_reward - action_node.V) / action_node.N
        return total_reward

class POMCP(POMCPOW):
    def __init__(self):
        super().__init__(sims=POMCP_SIMS, k=1e9, alpha=1.0)

class GreedyAgent:
    def plan(self, observation, drone_pos):
        obs_grid = np.array(observation).reshape((3,3))
        if obs_grid[1,1] == FIRE: return 9
        fires = np.argwhere(obs_grid == FIRE)
        if len(fires) > 0:
            r, c = fires[0]
            try: return MOVES.index((r-1, c-1))
            except: pass
        return random.choice(range(8))

class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        # Deeper network
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, output_dim)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)

class DQNAgent:
    def __init__(self, load_path):
        self.input_dim = 13 
        self.output_dim = len(ACTIONS)
        if HAS_TORCH:
            self.policy_net = DQN(self.input_dim, self.output_dim).to(DEVICE)
            if os.path.exists(load_path):
                print(f"Loading DQN from {load_path}...")
                self.policy_net.load_state_dict(torch.load(load_path, map_location=DEVICE))
                self.policy_net.eval()
            else:
                print("WARNING: DQN weights not found! Running untrained.")

    def get_state_vector(self, obs_tuple, env):
        obs_arr = np.array(obs_tuple)
        pos_arr = np.array(env.drone_pos)
        state_vec = np.concatenate([obs_arr, pos_arr, [env.battery], [env.suppressant]])
        return state_vec

    def select_action(self, state_vec):
        if not HAS_TORCH: return random.choice(ACTIONS)
        with torch.no_grad():
            state_t = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
            q_values = self.policy_net(state_t)
            return q_values.max(1)[1].item()

# ==========================================
# 2. EXPERIMENT FUNCTIONS
# ==========================================

def run_batch_experiment(obstacle_density, n_episodes):
    print(f"\n[Experiment] Starting Batch: {obstacle_density} Obstacles, {n_episodes} Episodes")
    
    agents = {
        "Greedy": GreedyAgent(),
        "DQN": DQNAgent(RL_MODEL_PATH),
        "POMCP": POMCP(),
        "POMCPOW": POMCPOW()
    }
    
    results = {name: {'rewards': [], 'times': []} for name in agents.keys()}
    
    for ep in range(n_episodes):
        if (ep+1) % 10 == 0: print(f"Progress: {ep+1}/{n_episodes}") # Added progress indicator
        
        # Consistent environment for all agents in this episode
        base_env = FireDroneEnv(seed=ep*1234, n_obstacles=obstacle_density)
        
        for name, agent in agents.items():
            env = base_env.clone()
            
            # Reset Agent specific state
            if name in ['POMCPOW', 'POMCP']:
                belief = [base_env.clone() for _ in range(100)] # Initial belief
            
            total_r = 0
            steps = 0
            done = False
            
            start_t = time.time()
            
            while not done and steps < BATTERY_MAX:
                if name in ['POMCPOW', 'POMCP']:
                    action = agent.plan(belief, env)
                elif name == 'DQN':
                    s_vec = agent.get_state_vector(env._get_observation(), env)
                    action = agent.select_action(s_vec)
                else:
                    obs = env._get_observation()
                    action = agent.plan(obs, env.drone_pos)
                
                obs, r, done = env.step(action)
                total_r += r
                steps += 1
                
                if name in ['POMCPOW', 'POMCP']:
                    belief = update_belief_filter(belief, action, obs, env)
            
            # Logic: If done and fire exists = Failure (ran out of battery/crashed)
            # If done and fire gone = Success
            # Time calculation: Actual steps taken.
            
            results[name]['rewards'].append(total_r)
            results[name]['times'].append(steps)
            
    return results

def plot_results(results, obstacle_count, prefix):
    agents = list(results.keys())
    
    # 1. Rewards Plot
    fig, axs = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    fig.suptitle(f"Reward Distribution ({obstacle_count} Obstacles)")
    
    for i, agent in enumerate(agents):
        data = results[agent]['rewards']
        axs[i].plot(range(len(data)), data, alpha=0.6, color='blue', label='Episode Reward')
        axs[i].axhline(y=np.mean(data), color='red', linestyle='--', label=f'Avg: {np.mean(data):.1f}')
        axs[i].set_title(agent)
        axs[i].set_xlabel("Environment #")
        if i==0: axs[i].set_ylabel("Total Reward")
        axs[i].legend()
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/{prefix}_rewards_{obstacle_count}obs.png")
    plt.close()
    
    # 2. Time Plot
    fig, axs = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    fig.suptitle(f"Time Steps to Completion ({obstacle_count} Obstacles)")
    
    for i, agent in enumerate(agents):
        data = results[agent]['times']
        axs[i].plot(range(len(data)), data, alpha=0.6, color='green', label='Steps')
        axs[i].axhline(y=np.mean(data), color='orange', linestyle='--', label=f'Avg: {np.mean(data):.1f}')
        axs[i].set_title(agent)
        axs[i].set_xlabel("Environment #")
        if i==0: axs[i].set_ylabel("Steps Taken")
        axs[i].legend()

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/{prefix}_times_{obstacle_count}obs.png")
    plt.close()


if __name__ == "__main__":
    if not os.path.exists(OUTPUT_FOLDER): os.makedirs(OUTPUT_FOLDER)
    
    # --- Experiment 1: 5 Obstacles (Training Distribution) ---
    print(f"Running Experiment 1: {N_OBSTACLES_TRAIN} Obstacles over {N_TEST_EPISODES} environments...")
    res_5 = run_batch_experiment(N_OBSTACLES_TRAIN, N_TEST_EPISODES)
    plot_results(res_5, N_OBSTACLES_TRAIN, "exp1")
    
    # --- Experiment 2: 10 Obstacles (Generalization) ---
    print(f"Running Experiment 2: {N_OBSTACLES_TEST} Obstacles over {N_TEST_EPISODES} environments...")
    res_10 = run_batch_experiment(N_OBSTACLES_TEST, N_TEST_EPISODES)
    plot_results(res_10, N_OBSTACLES_TEST, "exp2")
    
    print("Done! Plots saved to test_plots/")