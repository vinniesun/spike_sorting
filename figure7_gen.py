import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

if __name__ == "__main__":
    # add t distribution plot to figure 8b
    plt.rcParams["font.sans-serif"] = "Arial"
    axis_font_size = 18

    fig, ax = plt.subplots(figsize=(8, 6))

    x = np.linspace(-10, 10, 1000)
    df = 5

    ax.plot(x, t.pdf(x, df=df, scale=2.0), label="P")
    ax.plot(x, t.pdf(x, df=df, scale=3.0), label="Q")

    ax.legend(loc='upper right', fontsize=14)

    ax.set_xticks([])
    ax.set_yticks([])

    # Hide all spines
    ax.spines[:].set_visible(False)
    
    # Get current axis limits
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    # Arrow styling
    arrowprops = dict(
        arrowstyle='-',
        color='black',
        lw=1.5,
        mutation_scale=15,
        shrinkA=0,
        shrinkB=0
    )
    
    # X-axis arrow
    ax.annotate('', xy=(xmax, ymin), xytext=(xmin, ymin),
                arrowprops=arrowprops)

    plt.tight_layout()
    plt.savefig("final_figures/fig8_t_dist.jpg", dpi=600)
    plt.savefig("final_figures/fig8_t_dist.eps", format="eps")
    plt.close()