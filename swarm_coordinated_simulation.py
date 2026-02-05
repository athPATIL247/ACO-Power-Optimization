"""
Coordinated Swarm Drone Simulation with Grid Environment
Features: Formation flying, coordinated movement, visible grid, and obstacles
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from typing import List, Tuple, Optional
import matplotlib.patches as mpatches


class Obstacle:
    """Represents a 3D obstacle (sphere)"""
    
    def __init__(self, center: np.ndarray, radius: float):
        self.center = center
        self.radius = radius
    
    def is_collision(self, point: np.ndarray, safety_margin: float = 0.8) -> bool:
        """Check if a point collides with this obstacle"""
        distance = np.linalg.norm(point - self.center)
        return distance < (self.radius + safety_margin)
    
    def distance_to_point(self, point: np.ndarray) -> float:
        """Calculate distance from point to obstacle surface"""
        return np.linalg.norm(point - self.center) - self.radius


class SwarmFormation:
    """Manages coordinated swarm movement"""
    
    def __init__(self, n_drones: int = 4):
        self.n_drones = n_drones
        # Formation offsets relative to center (diamond/square formation)
        self.formation_offsets = np.array([
            [1.0, 0.0, 0.0],   # Right
            [-1.0, 0.0, 0.0],  # Left
            [0.0, 1.0, 0.0],   # Forward
            [0.0, -1.0, 0.0]   # Back
        ])[:n_drones]
    
    def get_formation_positions(self, center: np.ndarray, scale: float = 1.5) -> np.ndarray:
        """Get drone positions maintaining formation around center"""
        return center + self.formation_offsets * scale


class CoordinatedSwarmPlanner:
    """Plans coordinated paths for drone swarm"""
    
    def __init__(
        self,
        swarm_start: np.ndarray,
        swarm_target: np.ndarray,
        obstacles: List[Obstacle],
        n_drones: int = 4,
        grid_size: float = 50.0
    ):
        """
        Parameters:
        -----------
        swarm_start : np.ndarray
            Center point where swarm starts [x, y, z]
        swarm_target : np.ndarray
            Center point where swarm should reach [x, y, z]
        obstacles : List[Obstacle]
            List of obstacles to avoid
        n_drones : int
            Number of drones in swarm
        grid_size : float
            Size of the environment grid
        """
        self.swarm_start = swarm_start
        self.swarm_target = swarm_target
        self.obstacles = obstacles
        self.n_drones = n_drones
        self.grid_size = grid_size
        
        self.formation = SwarmFormation(n_drones)
        self.swarm_path = None
        self.drone_paths = None
    
    def _generate_swarm_waypoints(self, n_waypoints: int = 8) -> np.ndarray:
        """Generate waypoints for swarm center avoiding obstacles"""
        waypoints = [self.swarm_start]
        
        # Direct path with obstacle avoidance
        direction = self.swarm_target - self.swarm_start
        distance = np.linalg.norm(direction)
        direction_normalized = direction / distance
        
        # Generate waypoints along the path
        for i in range(1, n_waypoints):
            t = i / n_waypoints
            # Base position along straight line
            base_point = self.swarm_start + t * direction
            
            # Check for obstacles and add avoidance offset
            avoidance_offset = np.zeros(3)
            for obs in self.obstacles:
                dist = obs.distance_to_point(base_point)
                if dist < 3.0:  # Within influence range
                    # Push away from obstacle
                    repulsion = base_point - obs.center
                    repulsion_norm = np.linalg.norm(repulsion)
                    if repulsion_norm > 0:
                        repulsion = repulsion / repulsion_norm
                        # Stronger repulsion when closer
                        strength = max(0, 1.0 - dist / 3.0) * 3.0
                        avoidance_offset += repulsion * strength
            
            waypoint = base_point + avoidance_offset
            waypoints.append(waypoint)
        
        waypoints.append(self.swarm_target)
        return np.array(waypoints)
    
    def plan_coordinated_paths(self) -> List[np.ndarray]:
        """Plan paths for all drones maintaining formation"""
        # Generate center path
        self.swarm_path = self._generate_swarm_waypoints()
        
        # Generate individual drone paths maintaining formation
        self.drone_paths = []
        for i in range(self.n_drones):
            drone_waypoints = []
            for center_waypoint in self.swarm_path:
                formation_positions = self.formation.get_formation_positions(center_waypoint)
                drone_waypoints.append(formation_positions[i])
            self.drone_paths.append(np.array(drone_waypoints))
        
        return self.drone_paths


class SwarmAnimator:
    """Animated visualization of coordinated swarm"""
    
    def __init__(
        self,
        planner: CoordinatedSwarmPlanner,
        grid_size: float = 50.0,
        show_grid: bool = True
    ):
        self.planner = planner
        self.grid_size = grid_size
        self.show_grid = show_grid
        
        # Animation parameters
        self.n_frames = 150  # Reduced for faster movement
        self.drone_colors = ['#FF3366', '#33CCFF', '#FFD700', '#7FFF00']  # Vibrant colors
        
        # Interpolate paths for smooth animation
        self.smooth_paths = self._create_smooth_paths()
    
    def _create_smooth_paths(self, points_per_segment: int = 30) -> List[np.ndarray]:
        """Create smooth interpolated paths"""
        smooth_paths = []
        
        for drone_path in self.planner.drone_paths:
            smooth_path = []
            for i in range(len(drone_path) - 1):
                segment = np.linspace(drone_path[i], drone_path[i + 1], points_per_segment)
                smooth_path.append(segment)
            smooth_path = np.vstack(smooth_path)
            
            # Ensure we have exactly n_frames points
            indices = np.linspace(0, len(smooth_path) - 1, self.n_frames, dtype=int)
            smooth_paths.append(smooth_path[indices])
        
        return smooth_paths
    
    def _draw_grid(self, ax):
        """Draw 3D grid environment"""
        if not self.show_grid:
            return
        
        # Grid lines
        grid_density = 5
        grid_points = np.linspace(0, self.grid_size, grid_density)
        
        # XY plane grid (bottom)
        for x in grid_points:
            ax.plot([x, x], [0, self.grid_size], [0, 0], 'gray', alpha=0.2, linewidth=0.5)
        for y in grid_points:
            ax.plot([0, self.grid_size], [y, y], [0, 0], 'gray', alpha=0.2, linewidth=0.5)
        
        # Draw bounding box
        corners = [
            [0, 0, 0], [self.grid_size, 0, 0],
            [self.grid_size, self.grid_size, 0], [0, self.grid_size, 0],
            [0, 0, self.grid_size], [self.grid_size, 0, self.grid_size],
            [self.grid_size, self.grid_size, self.grid_size], [0, self.grid_size, self.grid_size]
        ]
        
        # Bottom square
        for i in range(4):
            p1, p2 = corners[i], corners[(i + 1) % 4]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 'k-', alpha=0.3, linewidth=1)
        
        # Top square
        for i in range(4, 8):
            p1, p2 = corners[i], corners[4 + (i + 1) % 4]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 'k-', alpha=0.3, linewidth=1)
        
        # Vertical edges
        for i in range(4):
            p1, p2 = corners[i], corners[i + 4]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 'k-', alpha=0.3, linewidth=1)
    
    def _draw_obstacle(self, ax, obstacle: Obstacle, alpha: float = 0.4):
        """Draw obstacle as sphere"""
        u = np.linspace(0, 2 * np.pi, 25)
        v = np.linspace(0, np.pi, 25)
        x = obstacle.center[0] + obstacle.radius * np.outer(np.cos(u), np.sin(v))
        y = obstacle.center[1] + obstacle.radius * np.outer(np.sin(u), np.sin(v))
        z = obstacle.center[2] + obstacle.radius * np.outer(np.ones(np.size(u)), np.cos(v))
        
        ax.plot_surface(x, y, z, color='crimson', alpha=alpha, 
                       edgecolor='darkred', linewidth=0.3)
    
    def animate(self):
        """Create and display coordinated swarm animation"""
        fig = plt.figure(figsize=(16, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Set dark background for better visibility
        ax.set_facecolor('#1a1a1a')
        fig.patch.set_facecolor('#2a2a2a')
        
        # Camera control variables
        camera_state = {'azim': -60, 'elev': 25}
        
        # Keyboard event handler for camera control
        def on_key(event):
            """Handle keyboard events for camera rotation"""
            step = 5  # Rotation step in degrees
            
            if event.key == 'left':
                camera_state['azim'] -= step
            elif event.key == 'right':
                camera_state['azim'] += step
            elif event.key == 'up':
                camera_state['elev'] = min(90, camera_state['elev'] + step)
            elif event.key == 'down':
                camera_state['elev'] = max(-90, camera_state['elev'] - step)
            
            # Update camera view
            ax.view_init(elev=camera_state['elev'], azim=camera_state['azim'])
            fig.canvas.draw_idle()
        
        # Connect keyboard event
        fig.canvas.mpl_connect('key_press_event', on_key)
        
        # Draw grid
        self._draw_grid(ax)
        
        # Draw obstacles
        for obs in self.planner.obstacles:
            self._draw_obstacle(ax, obs)
        
        # Draw start and target markers (fixed)
        start_marker = ax.scatter(
            [self.planner.swarm_start[0]], 
            [self.planner.swarm_start[1]], 
            [self.planner.swarm_start[2]],
            c='lime', marker='s', s=400, label='START', 
            edgecolor='green', linewidth=3, alpha=0.9
        )
        
        target_marker = ax.scatter(
            [self.planner.swarm_target[0]], 
            [self.planner.swarm_target[1]], 
            [self.planner.swarm_target[2]],
            c='gold', marker='*', s=600, label='TARGET',
            edgecolor='orange', linewidth=3, alpha=0.9
        )
        
        # Initialize drone visuals
        drone_markers = []
        drone_trails = []
        formation_lines = []
        
        for i in range(self.planner.n_drones):
            # Drone marker (larger, more visible)
            marker, = ax.plot([], [], [], 'o', color=self.drone_colors[i],
                            markersize=12, label=f'Drone {i+1}',
                            markeredgecolor='white', markeredgewidth=1.5)
            drone_markers.append(marker)
            
            # Trail
            trail, = ax.plot([], [], [], '-', color=self.drone_colors[i],
                           linewidth=2.5, alpha=0.7)
            drone_trails.append(trail)
        
        # Formation connection lines
        for i in range(self.planner.n_drones):
            for j in range(i + 1, self.planner.n_drones):
                line, = ax.plot([], [], [], '--', color='cyan',
                              linewidth=1, alpha=0.3)
                formation_lines.append((i, j, line))
        
        # Progress text
        progress_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes,
                                 fontsize=14, color='white', fontweight='bold',
                                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
        
        # Controls text
        controls_text = ax.text2D(0.05, 0.02, '⌨️ Arrow Keys: Rotate Camera', 
                                 transform=ax.transAxes,
                                 fontsize=11, color='cyan', fontweight='bold',
                                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
        
        def init():
            """Initialize animation"""
            for marker, trail in zip(drone_markers, drone_trails):
                marker.set_data([], [])
                marker.set_3d_properties([])
                trail.set_data([], [])
                trail.set_3d_properties([])
            for _, _, line in formation_lines:
                line.set_data([], [])
                line.set_3d_properties([])
            return drone_markers + drone_trails + [progress_text]
        
        def update(frame):
            """Update animation frame"""
            current_positions = []
            
            # Update each drone
            for i, (marker, trail, path) in enumerate(zip(drone_markers, drone_trails, self.smooth_paths)):
                if frame < len(path):
                    pos = path[frame]
                    current_positions.append(pos)
                    
                    # Update marker
                    marker.set_data([pos[0]], [pos[1]])
                    marker.set_3d_properties([pos[2]])
                    
                    # Update trail (last 40 positions)
                    trail_start = max(0, frame - 40)
                    trail_positions = path[trail_start:frame+1]
                    trail.set_data(trail_positions[:, 0], trail_positions[:, 1])
                    trail.set_3d_properties(trail_positions[:, 2])
            
            # Update formation lines
            if len(current_positions) == self.planner.n_drones:
                for i, j, line in formation_lines:
                    line.set_data(
                        [current_positions[i][0], current_positions[j][0]],
                        [current_positions[i][1], current_positions[j][1]]
                    )
                    line.set_3d_properties(
                        [current_positions[i][2], current_positions[j][2]]
                    )
            
            # Update progress
            progress = (frame / self.n_frames) * 100
            progress_text.set_text(f'Progress: {progress:.1f}% | Frame: {frame}/{self.n_frames}')
            
            return drone_markers + drone_trails + [progress_text] + [line for _, _, line in formation_lines]
        
        # Configure plot
        ax.set_xlabel('X (meters)', fontsize=12, fontweight='bold', color='white')
        ax.set_ylabel('Y (meters)', fontsize=12, fontweight='bold', color='white')
        ax.set_zlabel('Z (meters)', fontsize=12, fontweight='bold', color='white')
        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(0, self.grid_size)
        ax.set_zlim(0, self.grid_size)
        
        # Style improvements
        ax.tick_params(colors='white', labelsize=9)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(True, alpha=0.2)
        
        legend = ax.legend(loc='upper right', fontsize=10, framealpha=0.8)
        plt.setp(legend.get_texts(), color='white')
        
        ax.set_title('Coordinated Drone Swarm Navigation\nFormation Flying with Obstacle Avoidance',
                    fontsize=16, fontweight='bold', color='white', pad=20)
        
        # Create animation
        anim = FuncAnimation(fig, update, init_func=init, frames=self.n_frames,
                           interval=20, blit=False, repeat=True)
        
        plt.tight_layout()
        plt.show()
        
        return anim


def main():
    """Run coordinated swarm simulation"""
    print("=" * 70)
    print(" COORDINATED DRONE SWARM SIMULATION")
    print("=" * 70)
    
    # Configuration
    GRID_SIZE = 50.0
    N_DRONES = 4
    
    # Fixed start and target points
    swarm_start = np.array([10.0, 10.0, 5.0])
    swarm_target = np.array([40.0, 40.0, 35.0])
    
    # Create obstacles in the environment
    obstacles = [
        Obstacle(center=np.array([25.0, 20.0, 15.0]), radius=3.0),
        Obstacle(center=np.array([20.0, 30.0, 20.0]), radius=2.5),
        Obstacle(center=np.array([30.0, 25.0, 25.0]), radius=3.5),
        Obstacle(center=np.array([35.0, 35.0, 18.0]), radius=2.8),
        Obstacle(center=np.array([15.0, 25.0, 28.0]), radius=2.2),
    ]
    
    print(f"\nEnvironment Configuration:")
    print(f"  Grid Size: {GRID_SIZE}m x {GRID_SIZE}m x {GRID_SIZE}m")
    print(f"  Number of Drones: {N_DRONES}")
    print(f"  Number of Obstacles: {len(obstacles)}")
    print(f"\n  Swarm Start: {swarm_start}")
    print(f"  Swarm Target: {swarm_target}")
    print(f"  Distance: {np.linalg.norm(swarm_target - swarm_start):.2f}m")
    
    print("\nPlanning coordinated paths...")
    print("-" * 70)
    
    # Create planner and plan paths
    planner = CoordinatedSwarmPlanner(
        swarm_start=swarm_start,
        swarm_target=swarm_target,
        obstacles=obstacles,
        n_drones=N_DRONES,
        grid_size=GRID_SIZE
    )
    
    drone_paths = planner.plan_coordinated_paths()
    
    print("✓ Path planning complete!")
    print(f"  Waypoints per drone: {len(drone_paths[0])}")
    
    for i, path in enumerate(drone_paths):
        path_length = sum(np.linalg.norm(path[j+1] - path[j]) 
                         for j in range(len(path)-1))
        print(f"  Drone {i+1} path length: {path_length:.2f}m")
    
    print("\n" + "=" * 70)
    print("Starting coordinated swarm animation...")
    print("Features: Formation flying | Grid environment | Obstacle avoidance")
    print("=" * 70)
    print("\n⚠️  Close the window to exit")
    
    # Create and run animation
    animator = SwarmAnimator(planner, grid_size=GRID_SIZE, show_grid=True)
    animator.animate()


if __name__ == "__main__":
    main()
