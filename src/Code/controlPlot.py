import matplotlib.pyplot as plt
import numpy as np
import os

def plot_position_3_separate(time_history, state_history, error_history):
    """
    time_history : list of times
    state_history : list of state vectors (each at least length 3: x,y,z,...)
    """
    os.makedirs("./Plots",exist_ok=True)

    time = np.array(time_history)
    states = np.array(state_history)  # shape: (N, state_dim)

    x = states[:, 0]
    y = states[:, 1]
    z = states[:, 2]

    # X plot
    plt.figure(figsize=(8, 4))
    plt.plot(time, x)
    plt.xlabel("Time [s]")
    plt.ylabel("X [m]")
    plt.title("X position vs Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./Plots/X_ctlplot.png")
    # plt.show()

    # Y plot
    plt.figure(figsize=(8, 4))
    plt.plot(time, y)
    plt.xlabel("Time [s]")
    plt.ylabel("Y [m]")
    plt.title("Y position vs Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./Plots/Y_ctlplot.png")
    # plt.show()

    # Z plot
    plt.figure(figsize=(8, 4))
    plt.plot(time, z)
    plt.xlabel("Time [s]")
    plt.ylabel("Z [m]")
    plt.title("Z position vs Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./Plots/Z_ctlplot.png")
    # plt.show()

    # error
    plt.figure(figsize=(8, 4))
    plt.plot(time, error_history)
    plt.xlabel("Time [s]")
    plt.ylabel("Error[m]")
    plt.title("Error vs Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./Plots/Error.png")
    # plt.show()

if __name__ == "__main__":
    time = np.linspace(0, 10, 500)
    signal1 = np.sin(time)
    signal2 = np.cos(time)
    signal3 = np.sin(2*time)
    error = np.cos(time)

    plot_position_3_separate(time, [signal1, signal2, signal3],error)