import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from matplotlib import colors
import random
import copy
import time
from math import sqrt, log
import os
import collections
import pickle

# Try importing torch for Deep RL
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    HAS_TORCH = True
    
    # Device configuration for Mac M4 (MPS) or CUDA
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
        print("🚀 Using MPS (Metal Performance Shaders) acceleration for Mac.")
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        print("🚀 Using CUDA acceleration.")
    else:
        DEVICE = torch.device("cpu")
        print("⚠️ Using CPU. Training might be slower.")
        
except ImportError:
    print("WARNING: PyTorch not found. Deep RL agent will be disabled/mocked.")
    HAS_TORCH = False
    DEVICE = None

# ==========================================
# 0. HYPER-PARAMETERS & CONFIGURATION
# ==========================================

# --- Environment ---
GRID_SIZE = 20
N_OBSTACLES = 10
N_INITIAL_FIRES = 1
PROB_SPREAD = 0.01       
PROB_EXTINGUISH = 1.0
BATTERY_MAX = 200          
SUPPRESSANT_MAX = 20
SENSOR_NOISE = 0.05      

# --- POMCPOW Parameters (Heavy Compute) ---
POMCPOW_SIMS = 2500      # ~1-2 seconds per step
MAX_DEPTH = 50          # See across the whole map changed to 150 from 50
UCB_C = 100.0            # High exploration
WIDENING_K = 5.0         
WIDENING_ALPHA = 0.3     

# --- POMCP Parameters ---
POMCP_SIMS = 2500        

# --- Deep RL Parameters (Long Training) ---
RL_TRAIN_EPISODES = 20000 # 20k episodes for better convergence
RL_LR = 0.0001           # Slower, more stable learning
RL_GAMMA = 0.99          
RL_EPSILON_START = 1.0
RL_EPSILON_END = 0.05    # Keep some exploration
RL_EPSILON_DECAY = 5000  # Decay over first 25% of training
RL_MEMORY_SIZE = 100000  
RL_BATCH_SIZE = 128
RL_TARGET_UPDATE = 50    
RL_MODEL_PATH = "fire_drone_dqn_final_20_By_20.pth"

# --- Experiment ---
N_VISUALIZATION_EPISODES = 5 
RESULTS_FOLDER = "results_gifs_20_By_20"

# --- Encoding ---
EMPTY = 0
WALL = 1
FIRE = 2

# Actions
ACTIONS = list(range(10))
MOVES = [(-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1)]

# ==========================================
# 1. THE SIMULATOR (POMDP Environment)
# ==========================================

class FireDroneEnv:
    def __init__(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.grid_size = GRID_SIZE
        self.state = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        self.drone_pos = (0, 0)
        self.drone_health = 1
        self.battery = BATTERY_MAX
        self.suppressant = SUPPRESSANT_MAX
        
        # Track fire locations for reward shaping (RL only)
        self.fire_locations = []

        self._generate_environment()

    def _generate_environment(self):
        # Walls (Avoid start)
        count = 0
        while count < N_OBSTACLES:
            rx, ry = np.random.randint(0, self.grid_size, 2)
            if self.state[rx, ry] == EMPTY and (rx, ry) != (0,0):
                self.state[rx, ry] = WALL
                count += 1

        # Fire (Avoid start)
        self.fire_locations = []
        count = 0
        while count < N_INITIAL_FIRES:
            rx = np.random.randint(1, self.grid_size)
            ry = np.random.randint(1, self.grid_size)
            if self.state[rx, ry] == EMPTY:
                self.state[rx, ry] = FIRE
                self.fire_locations.append((rx, ry))
                count += 1

    def clone(self):
        """Fast deep copy"""
        new_env = FireDroneEnv.__new__(FireDroneEnv)
        new_env.grid_size = self.grid_size
        new_env.state = self.state.copy()
        new_env.drone_pos = self.drone_pos
        new_env.drone_health = self.drone_health
        new_env.battery = self.battery
        new_env.suppressant = self.suppressant
        new_env.fire_locations = list(self.fire_locations)
        return new_env

    def is_done(self):
        return self.battery <= 0 or self.drone_health <= 0 or np.sum(self.state == FIRE) == 0

    def step(self, action, training_mode=False):
        reward = -1.0 # Step cost

        prev_dist = self._get_min_dist_to_fire()

        # 1. Drone Action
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
                    reward = 500.0 # Huge Reward
            else:
                reward = -10.0 # Wasted

        # 2. Fire Dynamics
        self._spread_fire()

        # 3. Success check
        if np.sum(self.state == FIRE) == 0:
            reward += 500.0 # Bonus

        # 4. REWARD SHAPING (Only used for DQN training to help it learn)
        if training_mode and self.drone_health > 0:
            curr_dist = self._get_min_dist_to_fire()
            if curr_dist < prev_dist:
                reward += 2.0 # Reward moving closer
            elif curr_dist > prev_dist:
                reward -= 2.0 # Penalize moving away

        obs = self._get_observation()
        return obs, reward, self.is_done()

    def _get_min_dist_to_fire(self):
        fires = np.argwhere(self.state == FIRE)
        if len(fires) == 0: return 0
        dists = [abs(f[0]-self.drone_pos[0]) + abs(f[1]-self.drone_pos[1]) for f in fires]
        return min(dists)

    def _spread_fire(self):
        if np.random.random() > 0.5: return

        fires = np.argwhere(self.state == FIRE)
        for r, c in fires:
            for dr, dc in [(0,1), (0,-1), (1,0), (-1,0)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    if self.state[nr, nc] == EMPTY and random.random() < PROB_SPREAD:
                        self.state[nr, nc] = FIRE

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

# ==========================================
# 2. PLANNERS BASE & HELPERS
# ==========================================

class ActionNode:
    def __init__(self):
        self.N = 0
        self.V = 0.0
        self.children = {} 

class SearchNode:
    def __init__(self):
        self.N = 0
        self.V = 0.0
        self.action_nodes = {}
        self.belief = [] 

def heuristic_rollout(state, depth, gamma=0.95):
    if depth >= MAX_DEPTH or state.is_done():
        return 0
    
    obs_grid = np.array(state._get_observation()).reshape((3,3))
    
    if obs_grid[1,1] == FIRE:
        action = 9
    else:
        fires = np.argwhere(obs_grid == FIRE)
        if len(fires) > 0:
            r, c = fires[0]
            dx, dy = r-1, c-1
            try: action = MOVES.index((dx, dy))
            except: action = 8
        else:
            # Smart Random Walk avoiding walls
            valid_actions = []
            for a_idx in range(8):
                dx, dy = MOVES[a_idx]
                nx, ny = state.drone_pos[0]+dx, state.drone_pos[1]+dy
                if 0 <= nx < state.grid_size and 0 <= ny < state.grid_size:
                    if state.state[nx, ny] != WALL:
                        valid_actions.append(a_idx)
            if valid_actions:
                action = random.choice(valid_actions)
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
                               fire_placed = True
                               break
                 if fire_placed: break
        
        needed = N_INITIAL_FIRES - (1 if fire_placed else 0)
        for _ in range(needed):
             rx, ry = np.random.randint(0, GRID_SIZE, 2)
             if p.state[rx,ry] == EMPTY and p.state[rx,ry] != WALL:
                  p.state[rx,ry] = FIRE
        particles.append(p)
    return particles

def update_belief_filter(prev_belief, action, real_obs, env_real):
    new_belief = []
    for state in prev_belief:
        s_prime = state.clone()
        o, _, _ = s_prime.step(action)
        if o == real_obs:
            new_belief.append(s_prime)
    
    # Aggressive reinvigoration
    if len(new_belief) < 20:
        new_belief.extend(reinvigorate_belief(env_real, 100))
            
    if len(new_belief) > 200:
        new_belief = random.sample(new_belief, 200)
    return new_belief

# ==========================================
# 3. ALGORITHMS
# ==========================================

# --- A. POMCPOW ---
class POMCPOW:
    def __init__(self):
        self.num_sims = POMCPOW_SIMS
        self.c = UCB_C
        self.k = WIDENING_K
        self.alpha = WIDENING_ALPHA
        
    def plan(self, root_belief, real_env_snapshot):
        root = SearchNode()
        root.belief = [env.clone() for env in root_belief]
        if not root.belief: root.belief = reinvigorate_belief(real_env_snapshot)

        for _ in range(self.num_sims):
            state = random.choice(root.belief).clone()
            self._simulate(state, root, 0)
            
        best_v = -float('inf')
        best_a = 8
        for a, anode in root.action_nodes.items():
            if anode.V > best_v:
                best_v = anode.V
                best_a = a
        return best_a

    def _simulate(self, state, node, depth):
        if depth >= MAX_DEPTH or state.is_done(): return 0

        if len(node.action_nodes) < len(ACTIONS):
            untried = [a for a in ACTIONS if a not in node.action_nodes]
            action = random.choice(untried)
        else:
            # Add small epsilon to avoid div by zero
            action = max(node.action_nodes.keys(), key=lambda a: node.action_nodes[a].V + self.c * sqrt(log(node.N + 1) / (node.action_nodes[a].N + 1e-5)))

        if action not in node.action_nodes:
            node.action_nodes[action] = ActionNode()
        action_node = node.action_nodes[action]

        next_state = state.clone()
        obs, reward, done = next_state.step(action)
        
        if len(action_node.children) <= self.k * (action_node.N ** self.alpha):
            if obs not in action_node.children:
                action_node.children[obs] = SearchNode()
        
        if obs not in action_node.children:
             total_reward = reward + 0.95 * heuristic_rollout(next_state, depth + 1)
        else:
             next_node = action_node.children[obs]
             next_node.belief.append(next_state.clone())
             total_reward = reward + 0.95 * self._simulate(next_state, next_node, depth + 1)

        node.N += 1
        action_node.N += 1
        action_node.V += (total_reward - action_node.V) / action_node.N
        return total_reward

# --- B. POMCP ---
class POMCP(POMCPOW):
    def __init__(self):
        super().__init__()
        self.num_sims = POMCP_SIMS
        self.k = 1e9 # Infinite widening (standard POMCP)
        self.alpha = 1.0

# --- C. Deep RL (DQN) ---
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
    def __init__(self, load_path=None):
        self.input_dim = 13 
        self.output_dim = len(ACTIONS)
        
        if HAS_TORCH:
            self.policy_net = DQN(self.input_dim, self.output_dim).to(DEVICE)
            self.target_net = DQN(self.input_dim, self.output_dim).to(DEVICE)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=RL_LR)
            self.memory = collections.deque(maxlen=RL_MEMORY_SIZE)
            
            if load_path and os.path.exists(load_path):
                self.load_model(load_path)
        
        self.steps_done = 0
        self.is_trained = False

    def get_state_vector(self, obs_tuple, env):
        obs_arr = np.array(obs_tuple)
        pos_arr = np.array(env.drone_pos)
        state_vec = np.concatenate([obs_arr, pos_arr, [env.battery], [env.suppressant]])
        return state_vec

    def select_action(self, state_vec, training=False):
        if not HAS_TORCH: return random.choice(ACTIONS)
        
        eps = 0.0
        if training:
            eps = RL_EPSILON_END + (RL_EPSILON_START - RL_EPSILON_END) * \
                  np.exp(-1. * self.steps_done / RL_EPSILON_DECAY)
            self.steps_done += 1
        
        if random.random() < eps:
            return random.choice(ACTIONS)
        else:
            with torch.no_grad():
                state_t = torch.FloatTensor(state_vec).unsqueeze(0).to(DEVICE)
                q_values = self.policy_net(state_t)
                return q_values.max(1)[1].item()

    def train_step(self):
        if not HAS_TORCH or len(self.memory) < RL_BATCH_SIZE: return
        
        transitions = random.sample(self.memory, RL_BATCH_SIZE)
        batch_state, batch_action, batch_reward, batch_next, batch_done = zip(*transitions)
        
        batch_state = torch.FloatTensor(np.array(batch_state)).to(DEVICE)
        batch_action = torch.LongTensor(batch_action).unsqueeze(1).to(DEVICE)
        batch_reward = torch.FloatTensor(batch_reward).to(DEVICE)
        batch_next = torch.FloatTensor(np.array(batch_next)).to(DEVICE)
        batch_done = torch.FloatTensor(batch_done).to(DEVICE)
        
        current_q = self.policy_net(batch_state).gather(1, batch_action).squeeze(1)
        next_q = self.target_net(batch_next).max(1)[0]
        expected_q = batch_reward + (1 - batch_done) * RL_GAMMA * next_q
        
        loss = F.smooth_l1_loss(current_q, expected_q.detach())
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save_model(self, path):
        if HAS_TORCH:
            torch.save(self.policy_net.state_dict(), path)
            print(f"💾 Model weights saved to {path}")

    def load_model(self, path):
        if HAS_TORCH:
            self.policy_net.load_state_dict(torch.load(path, map_location=DEVICE))
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.is_trained = True
            print(f"📂 Model weights loaded from {path}")

    def train_loop(self):
        if not HAS_TORCH: return
        print(f"Training DQN for {RL_TRAIN_EPISODES} episodes on {DEVICE}...")
        start_t = time.time()
        scores = []
        
        for i in range(RL_TRAIN_EPISODES):
            env = FireDroneEnv()
            state_vec = self.get_state_vector(env._get_observation(), env)
            done = False
            total_r = 0
            while not done:
                action = self.select_action(state_vec, training=True)
                # ENABLE training_mode=True for Reward Shaping
                obs, r, done = env.step(action, training_mode=True) 
                
                next_state_vec = self.get_state_vector(obs, env)
                self.memory.append((state_vec, action, r, next_state_vec, done))
                state_vec = next_state_vec
                total_r += r
                self.train_step()
            
            if i % RL_TARGET_UPDATE == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
            
            scores.append(total_r)
            if (i+1) % 1000 == 0:
                avg_score = np.mean(scores[-100:])
                eps_val = max(0.01, RL_EPSILON_END + (RL_EPSILON_START - RL_EPSILON_END) * np.exp(-1. * self.steps_done / RL_EPSILON_DECAY))
                print(f"DQN Train Ep {i+1} | Avg Reward (last 100): {avg_score:.1f} | Epsilon: {eps_val:.2f}")
        
        print(f"DQN Training Complete in {time.time()-start_t:.1f}s")
        self.is_trained = True

# --- D. Greedy ---
class GreedyAgent:
    def plan(self, observation, drone_pos):
        obs_grid = np.array(observation).reshape((3,3))
        if obs_grid[1,1] == FIRE: return 9
        fires = np.argwhere(obs_grid == FIRE)
        if len(fires) > 0:
            r, c = fires[0]
            dx, dy = r-1, c-1
            try: return MOVES.index((dx, dy))
            except: pass
        return random.choice(range(8))

# ==========================================
# 4. VISUALIZATION RUNNER
# ==========================================

def run_visualization_episode(agent_type, episode_idx, trained_rl_agent=None):
    print(f"Generating GIF for {agent_type} - Episode {episode_idx+1}...")
    
    seed = episode_idx * 777 
    env = FireDroneEnv(seed=seed)
    
    planner = None
    belief = None
    
    if agent_type == 'POMCPOW':
        planner = POMCPOW()
        belief = [FireDroneEnv(seed=random.randint(0, 1e6)) for _ in range(100)]
    elif agent_type == 'POMCP':
        planner = POMCP()
        belief = [FireDroneEnv(seed=random.randint(0, 1e6)) for _ in range(100)]
    elif agent_type == 'DQN':
        planner = trained_rl_agent
    else:
        planner = GreedyAgent()
    
    history = []
    step_count = 0
    done = False
    total_reward = 0
    
    while not done and step_count < BATTERY_MAX:
        history.append({
            'state': env.state.copy(),
            'drone_pos': env.drone_pos,
            'battery': env.battery,
            'step': step_count
        })
        
        if agent_type in ['POMCPOW', 'POMCP']:
            action = planner.plan(belief, env)
        elif agent_type == 'DQN':
            s_vec = planner.get_state_vector(env._get_observation(), env)
            action = planner.select_action(s_vec, training=False)
        else:
            obs_raw = env._get_observation()
            action = planner.plan(obs_raw, env.drone_pos)
        
        obs, r, done = env.step(action)
        total_reward += r
        step_count += 1
        
        if agent_type in ['POMCPOW', 'POMCP']:
            belief = update_belief_filter(belief, action, obs, env)
            
    history.append({
        'state': env.state.copy(),
        'drone_pos': env.drone_pos,
        'battery': env.battery,
        'step': step_count
    })
    
    print(f" -> Episode Finished: Reward={total_reward}")

    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = colors.ListedColormap(['#f0f0f0', '#2c3e50', '#e74c3c'])
    bounds = [0, 1, 2, 3]
    norm = colors.BoundaryNorm(bounds, cmap.N)

    def update(frame_idx):
        ax.clear()
        d = history[frame_idx]
        grid = d['state']
        dx, dy = d['drone_pos']
        
        ax.imshow(grid, cmap=cmap, norm=norm)
        ax.set_xticks(np.arange(-.5, GRID_SIZE, 1), minor=True)
        ax.set_yticks(np.arange(-.5, GRID_SIZE, 1), minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        
        circle = patches.Circle((dy, dx), 0.3, linewidth=1, edgecolor='black', facecolor='#2ecc71', zorder=10)
        ax.add_patch(circle)
        
        rect = patches.Rectangle((dy - 1.5, dx - 1.5), 3, 3, linewidth=2, edgecolor='blue', facecolor='blue', alpha=0.1, zorder=5)
        ax.add_patch(rect)
        
        title = f"{agent_type} Ep {episode_idx+1} | Step: {d['step']} | R: {total_reward:.0f}"
        if frame_idx == len(history) - 1:
            res = "SUCCESS" if np.sum(grid == FIRE) == 0 else "FAIL"
            title += f" | {res}"
        ax.set_title(title)

    ani = FuncAnimation(fig, update, frames=len(history), interval=200, repeat=False)
    
    if not os.path.exists(RESULTS_FOLDER): os.makedirs(RESULTS_FOLDER)
    ani.save(f"{RESULTS_FOLDER}/{agent_type}_ep{episode_idx+1}.gif", writer='pillow', fps=5)
    plt.close(fig)

if __name__ == "__main__":
    print("--- 1. Training Deep RL Agent ---")
    dqn_agent = DQNAgent()
    
    # Uncomment to skip training if model file exists
    # if os.path.exists(RL_MODEL_PATH):
    #     dqn_agent.load_model(RL_MODEL_PATH)
    # else:
    dqn_agent.train_loop()
    dqn_agent.save_model(RL_MODEL_PATH)
    
    print(f"\n--- 2. Generating Visualizations in '{RESULTS_FOLDER}' ---")
    methods = ['Greedy', 'DQN', 'POMCP', 'POMCPOW']
    
    for m in methods:
        print(f"\nProcessing Method: {m}")
        for i in range(N_VISUALIZATION_EPISODES):
            run_visualization_episode(m, i, trained_rl_agent=dqn_agent)

    print(f"\nDone! Check '{RESULTS_FOLDER}' folder.")