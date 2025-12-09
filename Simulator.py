import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from matplotlib import colors
import random

# --- Configuration ---
GRID_SIZE = 20
N_OBSTACLES = 15
N_INITIAL_FIRES = 2
PROB_SPREAD = 0.05  # Probability fire spreads to neighbor
PROB_EXTINGUISH = 0.9 # Probability CO2 works
BATTERY_MAX = 100
SUPPRESSANT_MAX = 20

# --- Encoding ---
EMPTY = 0
WALL = 1
FIRE = 2
DRONE = 3 # Used for visualization logic, not stored in grid

class FireDroneEnv:
    def __init__(self):
        self.grid_size = GRID_SIZE
        self.state = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        self.drone_pos = [2, 2] # Start near top-left (entrance)
        self.drone_health = 3
        self.battery = BATTERY_MAX
        self.suppressant = SUPPRESSANT_MAX
        self.history = [] # Store frames for animation
        
        self._generate_environment()
        
    def _generate_environment(self):
        # 1. Add Walls/Obstacles (Static)
        count = 0
        while count < N_OBSTACLES:
            rx, ry = np.random.randint(0, self.grid_size, 2)
            if self.state[rx, ry] == EMPTY and [rx, ry] != self.drone_pos:
                self.state[rx, ry] = WALL
                count += 1
                
        # 2. Start Fire (Far corner)
        count = 0
        while count < N_INITIAL_FIRES:
            # Bias towards bottom-right
            rx = np.random.randint(self.grid_size // 2, self.grid_size)
            ry = np.random.randint(self.grid_size // 2, self.grid_size)
            if self.state[rx, ry] == EMPTY:
                self.state[rx, ry] = FIRE
                count += 1

    def step(self, action):
        """
        Action: 0-7 (Move), 8 (Stay/Scan), 9 (Extinguish)
        """
        reward = -1 # Time step cost
        
        # --- 1. Drone Action ---
        if action < 8: # Movement
            moves = [(-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1)]
            dx, dy = moves[action]
            nx, ny = self.drone_pos[0] + dx, self.drone_pos[1] + dy
            
            # Boundary and Wall Check
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                if self.state[nx, ny] == WALL:
                    reward -= 50 # Collision
                    self.drone_health -= 1
                else:
                    self.drone_pos = [nx, ny]
                    self.battery -= 1
                    
        elif action == 9: # Extinguish
            self.suppressant -= 1
            cx, cy = self.drone_pos
            if self.state[cx, cy] == FIRE:
                if random.random() < PROB_EXTINGUISH:
                    self.state[cx, cy] = EMPTY
                    reward += 100
            else:
                reward -= 10 # Wasted resource

        # --- 2. Environment Dynamics (Fire Spread) ---
        self._spread_fire()
        
        return self._get_observation(), reward

    def _spread_fire(self):
        # Simple Cellular Automata for fire
        new_fire_spots = []
        rows, cols = np.where(self.state == FIRE)
        for r, c in zip(rows, cols):
            neighbors = [(-1,0), (1,0), (0,1), (0,-1)]
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    if self.state[nr, nc] == EMPTY:
                        if random.random() < PROB_SPREAD:
                            new_fire_spots.append((nr, nc))
                            
        for (r, c) in new_fire_spots:
            self.state[r, c] = FIRE

    def _get_observation(self):
        # Extract 3x3 grid around drone
        obs = np.full((3, 3), WALL) # Default to wall if out of bounds
        dx, dy = self.drone_pos
        for i in range(3):
            for j in range(3):
                gx, gy = dx - 1 + i, dy - 1 + j
                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    obs[i, j] = self.state[gx, gy]
        
        # Add Noise (Simulation of sensor failure)
        # If FIRE, 10% chance to see SMOKE (treated as Empty here for viz simplicity)
        return obs

    def heuristic_policy(self):
        # A simple greedy agent for the demo: 
        # Move towards nearest fire. If on fire, extinguish.
        
        cx, cy = self.drone_pos
        
        # 1. Check if currently on fire
        if self.state[cx, cy] == FIRE and self.suppressant > 0:
            return 9 # Extinguish
            
        # 2. Find nearest fire
        fire_rows, fire_cols = np.where(self.state == FIRE)
        if len(fire_rows) == 0:
            return 8 # Stay/Scan if no fire seen
            
        # Calculate distances
        dists = np.abs(fire_rows - cx) + np.abs(fire_cols - cy)
        nearest_idx = np.argmin(dists)
        tx, ty = fire_rows[nearest_idx], fire_cols[nearest_idx]
        
        # 3. Determine move direction
        move_x = np.sign(tx - cx)
        move_y = np.sign(ty - cy)
        
        # Map (dx, dy) to action index 0-7
        # 0:N(-1,0), 1:NE(-1,1), 2:E(0,1), 3:SE(1,1)
        # 4:S(1,0), 5:SW(1,-1), 6:W(0,-1), 7:NW(-1,-1)
        moves = [(-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1)]
        
        best_action = 8
        try:
            best_action = moves.index((move_x, move_y))
        except ValueError:
            pass # Stay still if 0,0
            
        return best_action

# --- Visualization & Animation ---

def run_simulation():
    env = FireDroneEnv()
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Custom Color Map
    # 0: White (Empty), 1: Black (Wall), 2: Red (Fire)
    cmap = colors.ListedColormap(['#f0f0f0', '#2c3e50', '#e74c3c'])
    bounds = [0, 1, 2, 3]
    norm = colors.BoundaryNorm(bounds, cmap.N)

    def update(frame):
        ax.clear()
        
        # 1. Run Agent Logic
        action = env.heuristic_policy()
        env.step(action)
        
        # 2. Draw Grid
        ax.imshow(env.state, cmap=cmap, norm=norm)
        
        # 3. Draw Grid Lines
        ax.set_xticks(np.arange(-.5, GRID_SIZE, 1), minor=True)
        ax.set_yticks(np.arange(-.5, GRID_SIZE, 1), minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
        ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
        
        # 4. Draw Drone
        # Note: matplotlib x is columns, y is rows
        dy, dx = env.drone_pos 
        drone_circle = patches.Circle((dx, dy), 0.3, linewidth=1, edgecolor='black', facecolor='#2ecc71', zorder=10)
        ax.add_patch(drone_circle)
        
        # 5. Draw Observation Region (Blue transparent overlay)
        # 3x3 area centered on drone. 
        # Top-Left of patch should be (dx-1.5, dy-1.5) because cells are centered on integers
        rect = patches.Rectangle((dx - 1.5, dy - 1.5), 3, 3, linewidth=2, edgecolor='blue', facecolor='blue', alpha=0.2, zorder=5)
        ax.add_patch(rect)
        
        ax.set_title(f"Step: {frame} | Battery: {env.battery} | Fire: {np.sum(env.state == FIRE)}")

    # Create Animation
    ani = FuncAnimation(fig, update, frames=60, interval=200, repeat=False)
    
    print("Running simulation and saving GIF... (This may take a moment)")
    # Requires 'pillow' or 'imagemagick' installed. Pillow comes with most python distros.
    ani.save('fire_mission_sim.gif', writer='pillow', fps=5)
    print("Saved 'fire_mission_sim.gif'")
    plt.show()

if __name__ == "__main__":
    run_simulation()