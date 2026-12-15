"""Figure 3.5 (fig:ch3-knudsen): the Knudsen spectra for sea states 0 to 6.

Kiessling (2013), Eq. 3.3 (:func:`acoustics.spectra.knudsen`), drawn from 1 to 50 kHz, the upper
end of the range in which the curves are used, on the axes of the measured spectra of Chapter 4.

Input: none (analytic).

Usage: python figures/ch3/ch3_knudsen.py
"""
import matplotlib.pyplot as plt
import numpy as np

from acoustics import spectra, style


def main():
    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.72))
    f = np.logspace(0, np.log10(50), 200)
    for ss in range(7):
        ax.plot(f, spectra.knudsen(f, ss), color=style.SEA_STATE_COLOUR[ss], label=f"SS{ss}")
    style.psd_axes(ax, fmax=50.0)
    ax.legend(ncol=2, loc="upper right")
    print("->", style.save(fig, "ch3/ch3_knudsen"))


if __name__ == "__main__":
    main()
