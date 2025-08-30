from dm_control import suite
import argparse
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("TkAgg")


def render_env_once(name: str):
    domain, task = name.split("_", 1)
    if domain == "cup":
        domain = "ball_in_cup"

    env = suite.load(
        domain,
        task,
    )
    time_step = env.reset()
    img = env.physics.render(480, 480, camera_id=0)
    plt.imshow(img)
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="acrobot_swingup")
    args = parser.parse_args()
    render_env_once(args.env)
