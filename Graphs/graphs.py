import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7,
    'lines.linewidth': 1.2,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

def fig1_energy_valley():
    speeds = np.linspace(0, 20, 200)

    def power_curve(v, mass_g):
        hover = 90 + mass_g * 0.04
        k = 0.0022 * mass_g
        valley_speed = 4 + (mass_g - 1000) * 0.006
        return hover + k * (v - valley_speed)**2 - 12

    fig, ax = plt.subplots(figsize=(3.2, 2.4))

    masses = [1102, 1418, 1734]

    for m in masses:
        ax.plot(speeds, power_curve(speeds, m))

    ax.axvspan(4, 12, color='gray', alpha=0.1)
    ax.axvline(8, linestyle='--')

    ax.set_xlabel('Speed (m/s)')
    ax.set_ylabel('Power (W)')
    ax.set_xlim(0, 20)

    ax.grid(True, linestyle=':', alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig1_energy_valley.png')
    plt.close()

def fig2_convergence():
    np.random.seed(42)

    def curve(conv_iter, start, end):
        x = np.arange(1, 31)
        y = end + (start - end) * np.exp(-x / conv_iter)
        return x, y

    fig, ax = plt.subplots(figsize=(3.2, 2.4))

    x1, y1 = curve(6, 300, 290)
    x2, y2 = curve(10, 305, 291)
    x3, y3 = curve(18, 312, 293)

    ax.plot(x3, y3)
    ax.plot(x2, y2)
    ax.plot(x1, y1)

    ax.set_xlabel('Iterations')
    ax.set_ylabel('Cost')

    ax.set_xlim(1, 30)
    ax.set_ylim(285, 315)

    ax.grid(True, linestyle=':', alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig2_convergence.png')
    plt.close()

def fig3_energy_breakdown():
    fig, ax = plt.subplots(figsize=(3.2, 2.4))

    components = ['Motor', 'Alt.', 'Turn', 'CPU', 'Misc']
    values = [165, 48, 2, 12, 2]

    ax.bar(components, values)

    ax.set_ylabel('Energy (mC)')

    ax.grid(axis='y', linestyle=':', alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig3_energy_breakdown.png')
    plt.close()

def fig4_battery_drain():
    time = np.linspace(0, 60, 120)

    def no_rotation(t, leader=True):
        if leader:
            return 10000 - (1.2 * t)
        else:
            return 10000 - (0.5 * t)

    def with_rotation(t):
        return 10000 - (0.8 * t)

    fig, ax = plt.subplots(figsize=(3.2, 2.4))

    ax.plot(time, no_rotation(time, True))
    ax.plot(time, no_rotation(time, False), linestyle='--')
    ax.plot(time, with_rotation(time))

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Battery')

    ax.grid(True, linestyle=':', alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig4_battery_drain.png')
    plt.close()

if __name__ == '__main__':
    fig1_energy_valley()
    fig2_convergence()
    fig3_energy_breakdown()
    fig4_battery_drain()

    print("All clean figures generated.")