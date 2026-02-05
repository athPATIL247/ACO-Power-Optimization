# Multi-Drone Swarm Simulation

## Quick Start

Run the animated simulation:
```bash
python drone_swarm_simulation.py
```

This will show 4 drones navigating through 3D space with visible obstacles!

## Features

### ✨ What You'll See:

1. **4 Animated Drones** - Each with unique color:
   - 🔴 Drone 1: Red
   - 🔵 Drone 2: Cyan  
   - 💙 Drone 3: Blue
   - 🟠 Drone 4: Coral

2. **Visible Obstacles** - Red spherical obstacles clearly displayed in 3D

3. **Real-time Animation**:
   - Smooth drone movement along optimized paths
   - Trail visualization showing recent positions
   - Start positions (green squares)
   - Target positions (gold stars)

4. **Obstacle Avoidance** - Paths avoid collisions with obstacles

## File Overview

```
/FDrive/E_Drive/Swarm/
├── drone_swarm_simulation.py    # NEW: Animated multi-drone simulation
├── aco_path_planning.py         # Original ACO implementation
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## How It Works

### 1. **Setup Phase**
- 4 drones start at corner positions
- Each has a diagonal target position
- 4 spherical obstacles placed in the space

### 2. **Path Planning**
- ACO algorithm generates waypoints for each drone
- Obstacles are checked during path generation
- Collision penalties ensure safe paths

### 3. **Animation**
- Paths are interpolated for smooth movement
- 200 frames of animation
- Drones leave colored trails
- Obstacles remain visible throughout

## Customization

### Change Number of Obstacles

```python
obstacles = [
    Obstacle(center=np.array([5.0, 5.0, 3.0]), radius=1.5),
    Obstacle(center=np.array([3.0, 7.0, 5.0]), radius=1.2),
    # Add more obstacles here
]
```

### Adjust Drone Positions

```python
start_positions = np.array([
    [x1, y1, z1],  # Drone 1 start
    [x2, y2, z2],  # Drone 2 start
    # ... etc
])

target_positions = np.array([
    [x1, y1, z1],  # Drone 1 target
    [x2, y2, z2],  # Drone 2 target
    # ... etc
])
```

### Change Animation Speed

```python
animator = DroneSwarmAnimator(aco, space_bounds=(0, 10))
# Modify in DroneSwarmAnimator.__init__:
# animation_speed=1.0  # Higher = faster
```

### Modify Obstacle Radius

```python
Obstacle(center=np.array([5.0, 5.0, 3.0]), radius=2.0)  # Larger obstacle
```

## Comparison: Original vs New

| Feature | aco_path_planning.py | drone_swarm_simulation.py |
|---------|---------------------|---------------------------|
| Animation | ❌ Static | ✅ Animated |
| Drones | 1 path | 4 drones |
| Obstacles | ❌ None | ✅ Visible spheres |
| Movement | N/A | ✅ Real-time |
| Trails | ❌ | ✅ Color-coded |
| Obstacle Avoidance | ❌ | ✅ Yes |

## Controls

- **Rotate**: Click and drag
- **Zoom**: Mouse wheel / pinch
- **Pan**: Right-click and drag
- **Close**: Close window to exit

## Next Steps

You can further customize:
- Add more drones (modify `start_positions` and `target_positions`)
- Change obstacle shapes (spheres, boxes, cylinders)
- Adjust path smoothness (modify `n_points` in `_interpolate_path`)
- Modify animation frame rate (change `interval` in `FuncAnimation`)
- Export animation to video file (add `anim.save()`)

## Tips

1. **If animation is too fast/slow**: Adjust `interval` parameter in `FuncAnimation` (line ~320)
2. **More obstacles**: Simply add to the `obstacles` list
3. **Different starting configuration**: Modify the `start_positions` and `target_positions` arrays
4. **Export video**: Uncomment the save line and install ffmpeg

## Technical Details

- **Obstacle Representation**: Spherical obstacles with center and radius
- **Collision Detection**: Path segments sampled and checked against obstacles
- **Path Interpolation**: Linear interpolation between waypoints
- **Animation**: Matplotlib's FuncAnimation with 200 frames
- **Trail Length**: Last 30 positions displayed

Enjoy your swarm simulation! 🚁✨
