import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def draw_fuzzy_wind(ax, cell_row, cell_col, grid_size, color="red"):
    """Draw two vertical fuzzy lines to represent wind in a given grid cell."""
    x_base = cell_col + 0.3
    x2_base = cell_col + 0.7
    y_start = grid_size - cell_row - 0.5
    y_end = y_start + 2

    for x in [x_base, x2_base]:
        y_vals = np.linspace(y_start, y_end, 100)
        x_vals = x + 0.03 * np.sin(10 * y_vals)
        ax.plot(x_vals, y_vals, color=color, linewidth=1.5, alpha=0.9)


def environment():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    #
    agent_row, agent_col = 3, 0
    circle = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.3, color="blue"
    )
    ax.add_patch(circle)

    goal_row, goal_col = 0, 1
    goal_rect = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal_rect)

    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs_rect = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="black",
            facecolor="black",
            alpha=0.8,
        )
        ax.add_patch(obs_rect)

    policy = {
        (3, 0): (0, 1),  # right
        (3, 1): (0, 1),
        (3, 2): (0, 1),
        (3, 3): (-1, 0),
        (2, 3): (-1, 0),
        (1, 3): (-1, 0),
        (0, 3): (0, -1),
        (0, 2): (0, -1),
    }

    # Draw policy arrows
    for (i, j), (di, dj) in policy.items():
        if (i, j) == (goal_row, goal_col) or (i, j) in obstacles:
            continue
        start_x = j + 0.5
        start_y = grid_size - i - 0.5
        dx = 0.3 * dj
        dy = -0.3 * di
        ax.arrow(
            start_x,
            start_y,
            dx,
            dy,
            head_width=0.1,
            head_length=0.1,
            fc="red",
            ec="red",
        )

    # Final formatting
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def environment_with_wind():

    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 3, 0
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.3, color="blue"
    )
    ax.add_patch(agent)

    # Goal
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="black",
            facecolor="black",
            alpha=0.8,
        )
        ax.add_patch(obs)

    # Wind effect arrows in (3,0) and (3,3)
    wind_cells = [(3, 0), (3, 3)]
    for row, col in wind_cells:
        x = col + 0.5
        y = grid_size - row - 0.5
        ax.arrow(x, y, 0, 2, head_width=0.1, head_length=0.1, fc="red", ec="red")
    # Final plot settings
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def environment_with_optimal_trajectory():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 3, 0
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    # Wind cells
    wind_cells = [(3, 0), (3, 3)]
    for row, col in wind_cells:
        draw_fuzzy_wind(ax, row, col, grid_size)

    # (3, 0) UP
    # (1, 0) UP
    # (0, 0) RIGHT
    x, y = 0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 0, 1.75
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 0 + 0.5, grid_size - 1 - 0.5
    dx, dy = 0, 0.75
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 0 + 0.5, grid_size - 0.5
    dx, dy = 0.75, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def environment_t_4():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 1, 3
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    # Wind cells
    wind_cells = [(3, 0), (3, 3)]
    for row, col in wind_cells:
        draw_fuzzy_wind(ax, row, col, grid_size)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def bad_model_with_optimal_trajectory():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 3, 0
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    # (3, 0) RIGHT
    # (3, 1) RIGHT
    # (3, 2) RIGHT
    # (3, 3) UP
    # (3, 1) UP
    # (3, 0) RIGHT
    # (2, 0) RIGHT
    x, y = 0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 1.0, 0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 1.0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 1.0, 0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 2.0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 1.0, 0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 0.0, 1.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 2 - 0.5
    dx, dy = 0.0, 1.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 1 - 0.5
    dx, dy = 0.0, 1.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 0 - 0.5
    dx, dy = -1.0, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 2.0 + 0.5, grid_size - 0 - 0.5
    dx, dy = -1.0, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def model_t_4():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 1, 3
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    x, y = 3.0 + 0.5, grid_size - 1 - 0.5
    dx, dy = 0.0, 1.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 0 - 0.5
    dx, dy = -1.0, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 2.0 + 0.5, grid_size - 0 - 0.5
    dx, dy = -1.0, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")

    draw_fuzzy_wind(ax, 3, 3, grid_size)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def e1_model_with_optimal_trajectory():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 3, 0
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    draw_fuzzy_wind(ax, 3, 3, grid_size)

    # (3, 0) RIGHT
    # (3, 1) RIGHT
    # (3, 2) RIGHT
    # (3, 3) UP
    # (3, 1) UP
    # (3, 0) RIGHT
    # (2, 0) RIGHT
    x, y = 0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 1.0, 0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 1.0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 1.0, 0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 2.0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 1.0, 0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 0.0, 2.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 1.5, grid_size - 2 - 0.5
    dx, dy = 0.0, 1.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 1 - 0.5
    dx, dy = 0.0, 1.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 3.0 + 0.5, grid_size - 0 - 0.5
    dx, dy = -1.0, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 2.0 + 0.5, grid_size - 0 - 0.5
    dx, dy = -1.0, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def e1_model_hypothesis():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 3, 0
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    # Wind cells

    draw_fuzzy_wind(ax, 3, 3, grid_size)
    draw_fuzzy_wind(ax, 3, 0, grid_size, color="green")
    # (3, 0) UP
    # (1, 0) UP
    # (0, 0) RIGHT
    x, y = 0 + 0.5, grid_size - 3 - 0.5
    dx, dy = 0, 1.75
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 0 + 0.5, grid_size - 1 - 0.5
    dx, dy = 0, 0.75
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 0 + 0.5, grid_size - 0.5
    dx, dy = 0.75, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def environemnt_e1():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 1, 0
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    # Wind cells
    wind_cells = [(3, 0), (3, 3)]
    for row, col in wind_cells:
        draw_fuzzy_wind(ax, row, col, grid_size)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def optimal_model():
    grid_size = 4
    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the grid
    for x in range(grid_size + 1):
        ax.plot([x, x], [0, grid_size], color="black")
        ax.plot([0, grid_size], [x, x], color="black")

    # Agent position
    agent_row, agent_col = 1, 0
    agent = patches.Circle(
        (agent_col + 0.5, grid_size - agent_row - 0.5), 0.1, color="blue"
    )
    ax.add_patch(agent)

    # Goal state
    goal_row, goal_col = 0, 1
    goal = patches.Rectangle(
        (goal_col, grid_size - goal_row - 1),
        1,
        1,
        linewidth=2,
        edgecolor="green",
        facecolor="lime",
        alpha=0.5,
    )
    ax.add_patch(goal)

    # Obstacles
    obstacles = {(2, 0), (2, 1), (2, 2)}
    for row, col in obstacles:
        obs = patches.Rectangle(
            (col, grid_size - row - 1),
            1,
            1,
            linewidth=1,
            edgecolor="grey",
            facecolor="grey",
            alpha=0.5,
        )
        ax.add_patch(obs)

    # Wind cells
    wind_cells = [(3, 0), (3, 3)]
    for row, col in wind_cells:
        draw_fuzzy_wind(ax, row, col, grid_size)

    x, y = 0 + 0.5, grid_size - 1 - 0.5
    dx, dy = 0, 0.75
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")
    x, y = 0 + 0.5, grid_size - 0.5
    dx, dy = 0.75, 0.0
    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc="blue", ec="blue")

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


# environment_with_optimal_trajectory()
# bad_model_with_optimal_trajectory()
# environment_t_4()
# model_t_4()
# e1_model_with_optimal_trajectory()
# e1_model_hypothesis()
# environemnt_e1()
optimal_model()
