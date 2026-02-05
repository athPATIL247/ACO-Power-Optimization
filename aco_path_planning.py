"""
Ant Colony Optimization for 3D Path Planning
This implementation uses ACO to find optimal paths through 3D points.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Tuple, Optional


class AntColonyOptimizer:
    """
    Ant Colony Optimization algorithm for solving the Traveling Salesman Problem in 3D space.
    """
    
    def __init__(
        self,
        points: np.ndarray,
        n_ants: int = 10,
        n_iterations: int = 100,
        alpha: float = 1.0,
        beta: float = 2.0,
        evaporation_rate: float = 0.5,
        Q: float = 100.0,
        random_seed: Optional[int] = None
    ):
        """
        Initialize the Ant Colony Optimizer.
        
        Parameters:
        -----------
        points : np.ndarray
            Array of 3D points with shape (n_points, 3)
        n_ants : int
            Number of ants in the colony
        n_iterations : int
            Number of iterations to run the algorithm
        alpha : float
            Pheromone importance factor
        beta : float
            Distance importance factor
        evaporation_rate : float
            Rate at which pheromone evaporates (0-1)
        Q : float
            Pheromone deposit factor
        random_seed : int, optional
            Random seed for reproducibility
        """
        self.points = points
        self.n_points = len(points)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.evaporation_rate = evaporation_rate
        self.Q = Q
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # Initialize pheromone matrix
        self.pheromone = np.ones((self.n_points, self.n_points))
        
        # Precompute distance matrix for efficiency
        self.distance_matrix = self._compute_distance_matrix()
        
        # Best solution tracking
        self.best_path = None
        self.best_path_length = np.inf
        self.convergence_history = []
    
    def _compute_distance_matrix(self) -> np.ndarray:
        """Precompute distances between all pairs of points."""
        distances = np.zeros((self.n_points, self.n_points))
        for i in range(self.n_points):
            for j in range(self.n_points):
                if i != j:
                    distances[i, j] = np.sqrt(np.sum((self.points[i] - self.points[j])**2))
        return distances
    
    def _calculate_probabilities(
        self,
        current_point: int,
        unvisited: np.ndarray
    ) -> np.ndarray:
        """
        Calculate transition probabilities to unvisited points.
        
        Parameters:
        -----------
        current_point : int
            Current point index
        unvisited : np.ndarray
            Array of unvisited point indices
        
        Returns:
        --------
        np.ndarray
            Probability distribution for next point selection
        """
        pheromone_values = self.pheromone[current_point, unvisited]
        distance_values = self.distance_matrix[current_point, unvisited]
        
        # Avoid division by zero
        distance_values = np.where(distance_values == 0, 1e-10, distance_values)
        
        # Calculate attractiveness: pheromone^alpha * (1/distance)^beta
        attractiveness = (pheromone_values ** self.alpha) * ((1.0 / distance_values) ** self.beta)
        
        # Normalize to get probabilities
        probabilities = attractiveness / np.sum(attractiveness)
        
        return probabilities
    
    def _construct_solution(self) -> Tuple[List[int], float]:
        """
        Construct a solution (path) for a single ant.
        
        Returns:
        --------
        Tuple[List[int], float]
            Path as list of point indices and total path length
        """
        visited = np.zeros(self.n_points, dtype=bool)
        current_point = np.random.randint(self.n_points)
        visited[current_point] = True
        path = [current_point]
        path_length = 0.0
        
        # Visit all points
        while not np.all(visited):
            unvisited = np.where(~visited)[0]
            probabilities = self._calculate_probabilities(current_point, unvisited)
            
            # Select next point based on probabilities
            next_point = np.random.choice(unvisited, p=probabilities)
            
            # Update path
            path.append(next_point)
            path_length += self.distance_matrix[current_point, next_point]
            visited[next_point] = True
            current_point = next_point
        
        # Return to starting point to complete the cycle
        path_length += self.distance_matrix[path[-1], path[0]]
        
        return path, path_length
    
    def _update_pheromones(self, paths: List[List[int]], path_lengths: List[float]):
        """
        Update pheromone levels based on ant solutions.
        
        Parameters:
        -----------
        paths : List[List[int]]
            List of paths constructed by ants
        path_lengths : List[float]
            Corresponding path lengths
        """
        # Evaporation
        self.pheromone *= (1 - self.evaporation_rate)
        
        # Add new pheromones
        for path, length in zip(paths, path_lengths):
            deposit = self.Q / length
            for i in range(len(path) - 1):
                self.pheromone[path[i], path[i+1]] += deposit
                self.pheromone[path[i+1], path[i]] += deposit  # Symmetric
            # Close the loop
            self.pheromone[path[-1], path[0]] += deposit
            self.pheromone[path[0], path[-1]] += deposit
    
    def optimize(self, verbose: bool = True) -> Tuple[List[int], float]:
        """
        Run the ACO algorithm to find the optimal path.
        
        Parameters:
        -----------
        verbose : bool
            Whether to print progress information
        
        Returns:
        --------
        Tuple[List[int], float]
            Best path found and its length
        """
        for iteration in range(self.n_iterations):
            paths = []
            path_lengths = []
            
            # Each ant constructs a solution
            for ant in range(self.n_ants):
                path, length = self._construct_solution()
                paths.append(path)
                path_lengths.append(length)
                
                # Update best solution
                if length < self.best_path_length:
                    self.best_path = path
                    self.best_path_length = length
                    if verbose:
                        print(f"Iteration {iteration + 1}: New best path length = {length:.4f}")
            
            # Update pheromones
            self._update_pheromones(paths, path_lengths)
            
            # Track convergence
            self.convergence_history.append(self.best_path_length)
            
            if verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iterations}: Best = {self.best_path_length:.4f}")
        
        return self.best_path, self.best_path_length
    
    def visualize(self, save_path: Optional[str] = None):
        """
        Visualize the best path found in 3D space.
        
        Parameters:
        -----------
        save_path : str, optional
            If provided, save the figure to this path
        """
        if self.best_path is None:
            raise ValueError("No solution found. Run optimize() first.")
        
        fig = plt.figure(figsize=(12, 5))
        
        # 3D path visualization
        ax1 = fig.add_subplot(121, projection='3d')
        
        # Plot all points
        ax1.scatter(
            self.points[:, 0],
            self.points[:, 1],
            self.points[:, 2],
            c='red',
            marker='o',
            s=100,
            label='Points',
            alpha=0.6
        )
        
        # Plot the best path
        for i in range(len(self.best_path) - 1):
            point_a = self.best_path[i]
            point_b = self.best_path[i + 1]
            ax1.plot(
                [self.points[point_a, 0], self.points[point_b, 0]],
                [self.points[point_a, 1], self.points[point_b, 1]],
                [self.points[point_a, 2], self.points[point_b, 2]],
                c='green',
                linestyle='-',
                linewidth=2,
                marker='o',
                markersize=4
            )
        
        # Close the loop
        ax1.plot(
            [self.points[self.best_path[-1], 0], self.points[self.best_path[0], 0]],
            [self.points[self.best_path[-1], 1], self.points[self.best_path[0], 1]],
            [self.points[self.best_path[-1], 2], self.points[self.best_path[0], 2]],
            c='green',
            linestyle='-',
            linewidth=2,
            marker='o',
            markersize=4,
            label='Optimal Path'
        )
        
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title(f'3D Path Visualization\nPath Length: {self.best_path_length:.4f}')
        ax1.legend()
        
        # Convergence plot
        ax2 = fig.add_subplot(122)
        ax2.plot(self.convergence_history, linewidth=2, color='blue')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Best Path Length')
        ax2.set_title('Convergence History')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        plt.show()


def main():
    """
    Example usage of the Ant Colony Optimizer.
    """
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate random 3D points
    n_points = 15
    points = np.random.rand(n_points, 3) * 10  # Scale to [0, 10] range
    
    print(f"Generated {n_points} random 3D points")
    print(f"Points shape: {points.shape}\n")
    
    # Create and run optimizer
    aco = AntColonyOptimizer(
        points=points,
        n_ants=20,
        n_iterations=100,
        alpha=1.0,
        beta=2.0,
        evaporation_rate=0.5,
        Q=100.0,
        random_seed=42
    )
    
    print("Starting optimization...")
    print("-" * 50)
    
    best_path, best_length = aco.optimize(verbose=True)
    
    print("-" * 50)
    print(f"\nOptimization complete!")
    print(f"Best path: {best_path}")
    print(f"Best path length: {best_length:.4f}")
    
    # Visualize results
    aco.visualize()


if __name__ == "__main__":
    main()
