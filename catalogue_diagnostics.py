"""Catalogue matching and diagnostics from Sebastian's DEC_26_analyse_mock.

Use match_catalogues(fitted, reference).analyse(scaling=counts_per_flux, ...)
with Astropy tables. For a finder catalogue pass find=True, sort_by="flux".
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import QTable
from astropy.visualization import ImageNormalize, LogStretch, PercentileInterval
from photutils.aperture import CircularAperture
from scipy.spatial import KDTree
from scipy.stats import median_abs_deviation


def match_catalogues(fitted, reference, d2d_max=0.5, sort_by="flux_fit", find=False):
    """Assign the closest unused reference within d2d_max pixels to each fit.

    Process fits by descending sort_by (None preserves row order). Assign
    before applying quality cuts. Return indices in original fitted row order,
    with -1 for unmatched rows and distances for matched rows only.
    """
    x, y = ("xcentroid", "ycentroid") if find else ("x_fit", "y_fit")
    xy = np.column_stack((fitted[x], fitted[y]))
    truth = np.column_stack((reference["xpos"], reference["ypos"]))
    order = np.arange(len(fitted)) if sort_by is None else fitted[sort_by].argsort()[::-1]
    neighbours = KDTree(xy[order]).query_ball_tree(KDTree(truth), r=d2d_max)
    matches = np.full(len(fitted), -1, dtype=int)
    used = np.zeros(len(reference), dtype=bool)
    for row, candidates in zip(order, neighbours):
        available = [idx for idx in candidates if not used[idx]]
        if available:
            distances = np.linalg.norm(truth[available] - xy[row], axis=1)
            idx = available[np.argmin(distances)]
            matches[row] = idx
            used[idx] = True

    matched = matches >= 0
    d2d = np.linalg.norm(xy[matched] - truth[matches[matched]], axis=1)
    return MatchingResult(fitted, reference, matches, d2d, find)


def _magnitudes(flux):
    """Nonpositive flux has no finite magnitude and falls outside every bin."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return -2.5 * np.log10(flux)


@dataclass
class MatchingResult:
    fitted: QTable
    reference: QTable

    matches: np.ndarray      # index into reference catalogue
    d2d: np.ndarray          # optional distance for each match

    find: bool

    @property
    def matched(self):
        return self.matches >= 0

    def select(self, mask=None):
        """Return aligned fitted and reference indices."""

        matched = self.matches >= 0

        if mask is not None:
            matched &= mask

        fitted_idx = np.flatnonzero(matched)
        reference_idx = self.matches[matched]

        return fitted_idx, reference_idx

    def analyse(self, guide_star_id=None, scaling=1, qfit_max=0.01, cfit_max=0.05):

        """Apply cuts after matching and bin on the fitted count scale.

        Completeness uses all reference stars in each bin. The spurious
        numerator counts valid unmatched fits, the denominator all fits.
        Finder detections bypass the quality cuts.
        """
        x_fit = 'xcentroid' if self.find else 'x_fit'
        y_fit = 'ycentroid' if self.find else 'y_fit'
        flux_fit = 'flux' if self.find else 'flux_fit'

        if self.find:
            valid = np.ones_like(self.matched)
            fitted_idx, reference_idx = self.select()
        else:
            valid = (self.fitted['qfit'] < qfit_max) & (abs(self.fitted['cfit']) < cfit_max)
            fitted_idx, reference_idx = self.select(mask=valid)

        reference_mags = _magnitudes(scaling * self.reference['flux'])
        fitted_mags = _magnitudes(self.fitted[flux_fit])

        dx = self.fitted[x_fit][fitted_idx] - self.reference['xpos'][reference_idx]
        dy = self.fitted[y_fit][fitted_idx] - self.reference['ypos'][reference_idx]
        dmag = fitted_mags[fitted_idx] - reference_mags[reference_idx]

        if guide_star_id is not None:
            distance = np.sqrt((self.reference['xpos'][reference_idx] - self.reference['xpos'][guide_star_id])**2 + (
                self.reference['ypos'][reference_idx] - self.reference['ypos'][guide_star_id])**2)
        else:
            distance = np.zeros_like(dmag)

        recovered = np.isin(np.arange(len(self.reference)), reference_idx, assume_unique=True)

        mag_bins = np.arange(reference_mags.min()+0.25, reference_mags.max(), 0.5)
        input_counts = np.zeros(len(mag_bins), dtype=int)
        completeness = np.zeros_like(mag_bins)
        spurious = np.zeros_like(mag_bins)
        for i, mag_bin in enumerate(mag_bins):

            slc = abs(reference_mags - mag_bin) < 0.25
            input_counts[i] = slc.sum()
            if input_counts[i]:
                completeness[i] = float((slc & recovered).sum())/float(slc.sum())

            slc = abs(fitted_mags - mag_bin) < 0.25
            if slc.any():
                spurious[i] = float((slc & ~self.matched & valid).sum())/float(slc.sum())

        return DiagnosticResult(
            matching=self,
            input_counts=input_counts,
            fitted_mags=fitted_mags,
            valid=valid,
            fitted_idx=fitted_idx,
            reference_idx=reference_idx,
            magnitude=reference_mags[reference_idx],
            dx=dx,
            dy=dy,
            dmag=dmag,
            distance=distance,
            completeness_mag=mag_bins,
            completeness=completeness,
            spurious=spurious)


@dataclass
class DiagnosticResult:

    matching: MatchingResult

    input_counts: np.ndarray
    fitted_mags: np.ndarray
    valid: np.ndarray
    fitted_idx: np.ndarray
    reference_idx: np.ndarray

    magnitude: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    dmag: np.ndarray

    distance: np.ndarray

    completeness_mag: np.ndarray
    completeness: np.ndarray
    spurious: np.ndarray

    def show_sources(self, image, xlim=None, ylim=None):

        fig, ax = plt.subplots(figsize=(7,7))

        norm_data = ImageNormalize(image, stretch=LogStretch(), interval=PercentileInterval(99.5))
        ax.imshow(image, origin='lower', interpolation='nearest', norm=norm_data)

        if xlim is None:
            xlim = [0, image.shape[1]]
        if ylim is None:
            ylim = [0, image.shape[0]]

        slc = (self.matching.reference['xpos'] > xlim[0]) & (
            self.matching.reference['xpos'] < xlim[1]) & (
            self.matching.reference['ypos'] > ylim[0]) & (
            self.matching.reference['ypos'] < ylim[1])
        positions_true = np.transpose((self.matching.reference['xpos'][slc],
                                       self.matching.reference['ypos'][slc]))
        apertures_true = CircularAperture(positions_true, r=5.0)
        apertures_true.plot(ax=ax, color='red', lw=2.5, alpha=0.3)

        x_fit = 'xcentroid' if self.matching.find else 'x_fit'
        y_fit = 'ycentroid' if self.matching.find else 'y_fit'

        slc = self.valid & (
            self.matching.fitted[x_fit] > xlim[0]) & (
            self.matching.fitted[x_fit] < xlim[1]) & (
            self.matching.fitted[y_fit] > ylim[0]) & (
            self.matching.fitted[y_fit] < ylim[1])
        positions_good = np.transpose((self.matching.fitted[x_fit][slc & self.matching.matched],
                                       self.matching.fitted[y_fit][slc & self.matching.matched]))
        apertures_good = CircularAperture(positions_good, r=10.0)
        apertures_good.plot(ax=ax, color='blue', lw=2.5, alpha=0.5)

        positions_spurious = np.transpose((self.matching.fitted[x_fit][slc & ~self.matching.matched],
                                           self.matching.fitted[y_fit][slc & ~self.matching.matched]))
        apertures_spurious = CircularAperture(positions_spurious, r=10.0)
        apertures_spurious.plot(ax=ax, color='magenta', lw=2.5, alpha=0.5)

        ax.set_xlim(xlim[0], xlim[1])
        ax.set_ylim(ylim[0], ylim[1])

        return fig

    def plot_offsets(self):

        _colorscale = ~np.isclose(self.distance.min(), self.distance.max())

        scatter_kwargs = {'marker': 'o', 'c': 'C0', 's': 4, 'alpha': 0.5}
        if _colorscale:
            scatter_kwargs['cmap'] = plt.cm.plasma
            scatter_kwargs['c'] = self.distance

        fig, axs = plt.subplots(3, sharex=True)

        axs[0].scatter(self.magnitude, self.dx, **scatter_kwargs)
        axs[0].set_ylabel(r'$\Delta x/{\rm pixel}$')

        axs[1].scatter(self.magnitude, self.dy, **scatter_kwargs)
        axs[1].set_ylabel(r'$\Delta y/{\rm pixel}$')

        data = axs[2].scatter(self.magnitude, self.dmag, **scatter_kwargs)
        axs[2].set_ylabel(r'$\Delta\,{\rm mag}$')
        axs[2].set_xlabel(r'$-2.5\log(f)$', fontsize=14)

        for i, delta in enumerate([self.dx, self.dy, self.dmag]):
            axs[i].text(0.05, 0.05,
                        r'$\langle X \rangle = {0:.3f}$, $\sigma ={1:.3f}$'.format(np.mean(delta), np.std(delta)),
                        ha='left', va='baseline', transform=axs[i].transAxes, fontsize=12, color='C3')

        if _colorscale:
            fig.colorbar(mappable=data, ax=axs[0], location='top', label=r'$d_{\rm NGS}/{\rm pixel}$')

        for ax in axs:
            ax.minorticks_on()
            ax.grid()

        fig.tight_layout()

        return fig

    def plot_completeness(self):

        fig, axs = plt.subplots(2, sharex=True)

        axs[0].plot(self.completeness_mag, self.completeness, ls='-', lw=1.5, c='C0', marker='None')
        axs[0].set_ylabel(r'$f_{\rm recovered}$', fontsize=14)

        axs[1].plot(self.completeness_mag, self.spurious, ls='-', lw=1.5, c='C0', marker='None')
        axs[1].set_ylabel(r'$f_{\rm spurious}$', fontsize=14)
        axs[1].set_xlabel(r'$-2.5\log(f)$', fontsize=14)

        return fig

    def plot_distance(self, pixel_scale_arcsec=8e-3):

        distance_bins = np.percentile(self.distance, np.arange(0, 110, 10))
        n_bins = len(distance_bins) - 1

        bin_number = np.digitize(self.distance, distance_bins[1:-1])
        bright = self.magnitude < np.median(self.magnitude)

        median_distances = np.array([np.median(self.distance[bin_number==n]) for n in range(n_bins)])*pixel_scale_arcsec
        median_dmag_bright = [np.median(self.dmag[bright & (bin_number == n)]) for n in range(n_bins)]
        median_dmag_faint = [np.median(self.dmag[~bright & (bin_number == n)]) for n in range(n_bins)]
        std_dmag_bright = [median_abs_deviation(self.dmag[bright & (bin_number == n)], scale='normal') for n in range(n_bins)]
        std_dmag_faint = [median_abs_deviation(self.dmag[~bright & (bin_number == n)], scale='normal') for n in range(n_bins)]

        fig, axs = plt.subplots(nrows=2, sharex=True)

        axs[0].plot(median_distances, median_dmag_bright, ls='-', lw=1.5, c='C0', marker='None')
        axs[0].plot(median_distances, median_dmag_faint, ls='--', lw=1.5, c='C3', marker='None')
        axs[0].axhline(y=0, ls=':', lw=2.5, c='C7')
        axs[0].set_ylabel(r'$\langle{\Delta m}\rangle$', fontsize=16)

        axs[1].plot(median_distances, std_dmag_bright, ls='-', lw=1.5, c='C0', marker='None', label='bright')
        axs[1].plot(median_distances, std_dmag_faint, ls='--', lw=1.5, c='C3', marker='None', label='faint')

        axs[1].legend(loc='lower right')

        axs[1].set_ylabel(r'$\sigma_{\Delta m}$', fontsize=16)
        axs[1].set_xlabel(r'$d_{\rm NGS}\,[{\rm arcsec}]$', fontsize=16)

        fig.tight_layout()
        # fig.savefig('mag_accuracy_vs_distance.png')

        return fig
