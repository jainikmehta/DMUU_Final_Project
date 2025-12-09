import numpy as np
import matplotlib.pyplot as plt
import random
import copy
import time
from math import sqrt, log

# ==========================================
# 0. HYPER-PARAMETERS & CONFIGURATION
# ==========================================

# --- Environment ---
GRID_SIZE = 8
N_OBSTACLES = 6          # Reduced obstacles to make movement easier
N_INITIAL_FIRES = 1
PROB_SPREAD = 0.001       # Very slow spread to give agent a chance
PROB_EXTINGUISH = 1.0
BATTERY_MAX = 50         # Shorter battery to force efficiency
SUPPRESSANT_MAX = 5
SENSOR_NOISE = 0.05      # 5% sensor noise

# --- Planner (POMCPOW) ---
NUM_SIMS = 1000          # INCREASED: More thinking time
MAX_DEPTH = 15           # Lookahead depth
UCB_C = 80.0             # INCREASED: More exploration needed due to neg rewards
WIDENING_K = 10.0        # INCREASED: Widen tree faster
WIDENING_ALPHA = 0.3
DISCOUNT = 0.95

# --- Experiment ---
N_EPISODES = 20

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
        count = 0
        while count < N_INITIAL_FIRES:
            rx = np.random.randint(1, self.grid_size)
            ry = np.random.randint(1, self.grid_size)
            if self.state[rx, ry] == EMPTY:
                self.state[rx, ry] = FIRE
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
        return new_env

    def is_done(self):
        return self.battery <= 0 or self.drone_health <= 0 or np.sum(self.state == FIRE) == 0

    def step(self, action):
        reward = -1.0 # Step cost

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
                reward = -50.0 # Hit boundary (Hard penalty to keep it in grid)

        elif action == 8: # Scan/Stay
            self.battery -= 1
            reward = -2.0 # discourage laziness

        elif action == 9: # Extinguish
            self.battery -= 1
            self.suppressant -= 1
            if self.state[self.drone_pos] == FIRE:
                if random.random() < PROB_EXTINGUISH:
                    self.state[self.drone_pos] = EMPTY
                    reward = 500.0 # HUGE REWARD for success
            else:
                reward = -10.0 # Wasted

        # 2. Fire Dynamics
        self._spread_fire()

        # 3. Success check
        if np.sum(self.state == FIRE) == 0:
            reward += 500.0 # Bonus for completion

        obs = self._get_observation()
        return obs, reward, self.is_done()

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
# 2. THE POMCPOW SOLVER
# ==========================================

class POMCPOWNode:
    def __init__(self):
        self.N = 0
        self.V = 0.0
        self.action_nodes = {}
        self.belief = []

class ActionNode:
    def __init__(self):
        self.N = 0
        self.V = 0.0
        self.children = {}

class POMCPOW:
    def __init__(self, num_sims=NUM_SIMS, max_depth=MAX_DEPTH, c=UCB_C):
        self.num_sims = num_sims
        self.max_depth = max_depth
        self.c = c
        self.alpha = WIDENING_ALPHA
        self.k = WIDENING_K
        self.gamma = DISCOUNT

    def plan(self, root_belief, real_env_snapshot):
        root = POMCPOWNode()
        root.belief = [env.clone() for env in root_belief]

        if not root.belief:
             root.belief = [self._reinvigorate(real_env_snapshot) for _ in range(20)]

        for _ in range(self.num_sims):
            state = random.choice(root.belief).clone()
            self._simulate(state, root, 0)

        return self._best_action(root)

    def _simulate(self, state, node, depth):
        if depth >= self.max_depth or state.is_done():
            return 0

        # UCB Selection
        if len(node.action_nodes) < len(ACTIONS):
            untried = [a for a in ACTIONS if a not in node.action_nodes]
            action = random.choice(untried)
        else:
            best_score = -float('inf')
            action = ACTIONS[0]
            for a in ACTIONS:
                anode = node.action_nodes[a]
                if anode.N == 0:
                    score = float('inf')
                else:
                    # UCB1 Formula
                    score = anode.V + self.c * sqrt(log(node.N) / anode.N)
                if score > best_score:
                    best_score = score
                    action = a

        if action not in node.action_nodes:
            node.action_nodes[action] = ActionNode()
        action_node = node.action_nodes[action]

        next_state = state.clone()
        obs, reward, done = next_state.step(action)

        # Progressive Widening
        if len(action_node.children) <= self.k * (action_node.N ** self.alpha):
            if obs not in action_node.children:
                action_node.children[obs] = POMCPOWNode()

        if obs not in action_node.children:
             # If observation wasn't added, treat as rollout
             return reward + self.gamma * self._heuristic_rollout(next_state, depth + 1)

        next_node = action_node.children[obs]
        next_node.belief.append(next_state.clone())
        
        total_reward = reward + self.gamma * self._simulate(next_state, next_node, depth + 1)

        node.N += 1
        action_node.N += 1
        action_node.V += (total_reward - action_node.V) / action_node.N

        return total_reward

    def _heuristic_rollout(self, state, depth):
        if depth >= self.max_depth or state.is_done():
            return 0

        # Check for visible fire
        obs_grid = np.array(state._get_observation()).reshape((3,3))
        if obs_grid[1,1] == FIRE:
             action = 9
        else:
             # Check neighbors
             fires = np.argwhere(obs_grid == FIRE)
             if len(fires) > 0:
                 r, c = fires[0]
                 dx, dy = r-1, c-1
                 try: action = MOVES.index((dx, dy))
                 except: action = random.choice(range(8))
             else:
                 # Smart Random Walk (Avoid Walls/Boundaries)
                 valid_moves = []
                 for i, (dx, dy) in enumerate(MOVES):
                      nx, ny = state.drone_pos[0] + dx, state.drone_pos[1] + dy
                      if 0 <= nx < state.grid_size and 0 <= ny < state.grid_size:
                          if state.state[nx, ny] != WALL:
                              valid_moves.append(i)
                 
                 if valid_moves:
                      action = random.choice(valid_moves)
                 else:
                      action = random.choice(range(8))

        _, reward, _ = state.step(action)
        return reward + self.gamma * self._heuristic_rollout(state, depth + 1)

    def _best_action(self, node):
        best_v = -float('inf')
        best_a = 8
        for a, anode in node.action_nodes.items():
            if anode.V > best_v:
                best_v = anode.V
                best_a = a
        return best_a

    def update_belief(self, prev_belief, action, real_obs, env_real):
        new_belief = []
        for state in prev_belief:
            s_prime = state.clone()
            o, _, _ = s_prime.step(action)
            if o == real_obs:
                new_belief.append(s_prime)
        
        # Heavy Reinvigoration if belief collapses
        if len(new_belief) < 20:
            for _ in range(50):
                new_belief.append(self._reinvigorate(env_real))
        
        # Cap
        if len(new_belief) > 200:
            new_belief = random.sample(new_belief, 200)
        return new_belief

    def _reinvigorate(self, real_env):
        # Create particle that matches static map but randomizes dynamic entities
        p = real_env.clone()
        
        # Clear unknown dynamics
        p.state[p.state == FIRE] = EMPTY
        
        # Add random fires (particle hypothesis)
        # Bias: Place fire in unexplored areas or far from drone
        for _ in range(N_INITIAL_FIRES):
             rx, ry = np.random.randint(0, GRID_SIZE, 2)
             if p.state[rx,ry] == EMPTY and p.state[rx,ry] != WALL:
                  p.state[rx,ry] = FIRE
        return p

# ==========================================
# 3. BASELINE (Greedy)
# ==========================================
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
# 4. RUNNER
# ==========================================
def run_experiment(agent_type, n_episodes=N_EPISODES, sims_per_step=NUM_SIMS):
    rewards = []
    steps = []
    successes = 0
    start_time = time.time()
    
    for i in range(n_episodes):
        env = FireDroneEnv(seed=i*999)
        planner = POMCPOW(num_sims=sims_per_step) if agent_type == 'POMCPOW' else GreedyAgent()
        belief = [FireDroneEnv(seed=random.randint(0, 1e6)) for _ in range(100)]
        
        total_r = 0
        step_count = 0
        done = False
        
        while not done and step_count < BATTERY_MAX:
            if agent_type == 'POMCPOW':
                action = planner.plan(belief, env)
            else:
                obs_raw = env._get_observation()
                action = planner.plan(obs_raw, env.drone_pos)
            
            obs, r, done = env.step(action)
            total_r += r
            step_count += 1
            
            if agent_type == 'POMCPOW':
                belief = planner.update_belief(belief, action, obs, env)
        
        rewards.append(total_r)
        steps.append(step_count)
        if np.sum(env.state == FIRE) == 0: successes += 1
        
        if (i+1) % 5 == 0:
            print(f"{agent_type} Ep {i+1}/{n_episodes} | R: {total_r:.1f} | Steps: {step_count} | Success: {np.sum(env.state==FIRE)==0}")
            
    print(f"Time: {time.time()-start_time:.1f}s")
    return rewards, steps, successes / n_episodes

if __name__ == "__main__":
    print(f"Starting V2 Experiments (Grid: {GRID_SIZE}x{GRID_SIZE}, Sims: {NUM_SIMS})")
    
    # 1. Main Comparison
    print("\n--- POMCPOW ---")
    p_res = run_experiment('POMCPOW')
    print("\n--- Greedy ---")
    g_res = run_experiment('Greedy')
    
    # 2. Budget (Reduced for speed in demo)
    budgets = [10, 100, 500]
    b_scores = []
    print("\n--- Budget Analysis (3 eps/budget) ---")
    for b in budgets:
        print(f"Sims: {b}")
        r, _, _ = run_experiment('POMCPOW', n_episodes=3, sims_per_step=b)
        b_scores.append(np.mean(r))

    # Plot
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    axs[0].boxplot([p_res[0], g_res[0]], labels=['POMCPOW', 'Greedy'])
    axs[0].set_title("Reward")
    axs[1].boxplot([p_res[1], g_res[1]], labels=['POMCPOW', 'Greedy'])
    axs[1].set_title("Steps")
    axs[2].plot(budgets, b_scores, marker='o')
    axs[2].set_title("Budget Scaling")
    plt.tight_layout()
    plt.savefig('v2_results.png')
    plt.show()
    
    print(f"\nPOMCPOW Success: {p_res[2]*100}%")
    print(f"Greedy Success: {g_res[2]*100}%")