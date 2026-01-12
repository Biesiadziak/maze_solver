# Robot w labiryncie – Laboratorium problemowe 2

Projekt realizowany w ramach Laboratorium problemowego 2.  
Celem jest autonomiczne doprowadzenie robota TurtleBot3 Waffle do wyjścia z labiryntu w możliwie najkrótszym czasie, bez wcześniejszej znajomości mapy.

## Opis rozwiązania

System wykorzystuje:
- algorytm SLAM (Cartographer) do budowy mapy środowiska,
- estymację położenia celu na podstawie pomiarów odległości,
- eksplorację opartą na granicach pomiędzy obszarami znanymi i nieznanymi (frontiers),
- system Nav2 do planowania i realizacji ruchu robota.

Architektura obejmuje dwa autorskie węzły:
- `point_optimize` – estymuje pozycję wyjścia i publikuje ją jako `PoseStamped`,
- `maze_solver` – analizuje mapę, wybiera kierunki eksploracji i wysyła cele do Nav2.

## Wymagania

- ROS 2 Humble
- TurtleBot3 (model Waffle)
- Gazebo
- Cartographer
- Nav2
- Python 3
- NumPy, SciPy

## Uruchomienie

1. Uruchom SLAM:
```bash
ros2 launch turtlebot3_cartographer cartographer.launch.py use_sim_time:=True
```
2. Uruchom Nav2:
```bash
ros2 launch nav2_bringup navigation_launch.py use_sim_time:=True \
params_file:=/arm_ws/src/turtlebot3/turtlebot3_navigation2/param/humble/waffle.yaml
```
3. Uruchom estymację położenia celu:
```bash
ros2 run maze_solver point_optimize
```
4. Uruchom węzeł eksploracji labiryntu:
```bash
ros2 run maze_solver maze_solver
```
Uwagi

    System działa w środowisku symulacyjnym.

    Skuteczność rozwiązania zależy od jakości mapy oraz parametrów planera i kontrolera Nav2.

    Projekt stanowi demonstrację koncepcji, a nie rozwiązanie w pełni odporne na wszystkie przypadki brzegowe.