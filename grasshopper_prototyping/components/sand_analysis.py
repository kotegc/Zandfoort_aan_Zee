# grasshopper_prototyping/components/sand_analysis.py
"""
Measure ripple statistics from a photograph of real sand.

This is the reality check on the generated patterns: run the same three
measurements over a sandbar photo and over a solver's output, and the numbers
should land in the same neighbourhood if the model is reproducing the
phenomenon rather than just looking vaguely similar.

Three measurements, each independent of the others:

  1. Dominant wavelength  — how far apart the ripples are (2D FFT, radial
     power spectrum). Reported in **pixels**, so it only compares across
     images at the same scale/zoom.
  2. Orientation + anisotropy — which way the ripples run, and how strongly
     they agree on it (structure-tensor analysis). Degrees in [-90, 90], and
     a 0-1 ratio where 0 is isotropic and 1 is perfectly parallel.
  3. Defect density — how often ripple lines end or fork (skeletonization).
     Reported per megapixel, so it is comparable across image sizes.

All three run on a common "measurement image" (see `_measurement_image`)
rather than on raw pixels, so lighting and exposure don't leak into the
numbers.
"""
import numpy as np
from PIL import Image

from scipy.ndimage import gaussian_filter
from numpy.fft import fft2, fftshift
from skimage.feature import structure_tensor
from skimage.morphology import skeletonize
from skimage.filters import threshold_otsu
from skimage.util import img_as_float

import ghhops_server as hs

# Number of lowest-frequency radial bins zeroed before peak-finding — see
# `_dominant_wavelength_px`. Bin 0 is DC; 1-3 are frame-scale features.
_LOW_FREQ_BINS_SUPPRESSED = 4

# Defect counts are reported per megapixel so they compare across image sizes.
_PIXELS_PER_MEGAPIXEL = 1e6


def _load_grayscale(path: str) -> np.ndarray:
    """Load an image as a single-channel float array in [0, 1]."""
    im = Image.open(path).convert("L")
    return img_as_float(np.asarray(im))


def _measurement_image(img: np.ndarray, detrend_sigma=60.0, grad_smooth_sigma=1.2):
    """
    Turn a raw photo into the edge-strength field all three measurements run on.

    A sandbar photo carries two things we don't want: an overall exposure level,
    and a slow brightness gradient across the frame (sun angle, wet sand, the
    camera's own vignetting). Both would show up as spurious low-frequency
    signal in the FFT and bias the orientation estimate. So:

      1. Standardize to zero mean / unit variance, so exposure drops out.
      2. Subtract a heavily-blurred copy of the image — a high-pass filter.
         `detrend_sigma=60` px is chosen to be much larger than a ripple
         wavelength, so it removes the lighting gradient while leaving the
         ripples themselves untouched.
      3. Take the gradient magnitude. Ripple *crests and troughs* are where
         brightness changes fastest, so this converts "bands of light and dark"
         into "bright lines where a ripple edge is" — which is what both the
         FFT and the skeletonization actually want to see.
      4. Lightly smooth (`grad_smooth_sigma=1.2` px, roughly one pixel) to keep
         sensor noise from fragmenting those lines.
    """
    mu = float(np.mean(img))
    sig = float(np.std(img)) + 1e-8   # guard against a perfectly flat image
    z = (img - mu) / sig

    # High-pass: remove lighting/exposure trends far coarser than the ripples.
    bg = gaussian_filter(z, sigma=detrend_sigma)
    z = z - bg

    # Gradient magnitude — ripple edges become bright ridges.
    gy, gx = np.gradient(z)
    g = np.sqrt(gx * gx + gy * gy)

    g = gaussian_filter(g, sigma=grad_smooth_sigma)
    return g


def _dominant_wavelength_px(meas: np.ndarray):
    """
    Dominant ripple spacing, **in pixels**, via the radial power spectrum.

    Ripples are a roughly periodic pattern, so their spacing shows up as a peak
    in the 2D Fourier transform. Because the ripples can run in any direction,
    we collapse the 2D spectrum into a 1D profile of power vs. radius (spatial
    frequency, direction discarded) and take its strongest peak.

    Returns NaN when no peak can be identified.
    """
    H, W = meas.shape

    # Hann window: the FFT assumes the image tiles seamlessly, and a hard edge
    # where it doesn't would smear energy across all frequencies ("spectral
    # leakage"). Tapering to zero at the border prevents that.
    window = np.outer(np.hanning(H), np.hanning(W))
    m = meas * window

    # fftshift puts zero frequency at the array centre, so radius from centre
    # is spatial frequency. P is the power spectrum (magnitude squared).
    F = fftshift(fft2(m))
    P = np.abs(F) ** 2

    # Integer radius of every pixel from the spectrum's centre.
    cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W))
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int32)

    # Mean power at each radius: sum by radius, divide by pixel count at that
    # radius (guarded against empty bins).
    radial_sum = np.bincount(rr.ravel(), weights=P.ravel())
    radial_cnt = np.bincount(rr.ravel())
    radial = radial_sum / np.maximum(radial_cnt, 1)

    # Zero the four lowest-frequency bins. Radius 0 is the DC term (the image
    # mean) and radii 1-3 correspond to features as large as the whole frame —
    # any residual lighting trend the high-pass missed lives here, and it would
    # otherwise dominate argmax and report a "wavelength" the size of the photo.
    radial[:_LOW_FREQ_BINS_SUPPRESSED] = 0.0

    r_peak = int(np.argmax(radial))
    if r_peak <= 0:
        return float("nan")

    # Radius r means "r full cycles across the image", so wavelength in pixels
    # is image size / r. Using min(H, W) keeps this well-defined for non-square
    # images (at the cost of being approximate for very elongated ones).
    size = float(min(H, W))
    return float(size / r_peak)


def _orientation_and_anisotropy(meas: np.ndarray, sigma=3.0):
    """
    Which way the ripples run, and how strongly they agree on it.

    Uses the structure tensor: for each pixel, a 2x2 matrix summarising the
    local gradient directions over a `sigma`-pixel neighbourhood. Its two
    eigenvalues describe the local structure — one large and one small means a
    strongly directional feature (a ripple edge); two similar values mean no
    preferred direction.

    `sigma=3.0` px sets the neighbourhood size: large enough to average over
    sensor noise, small enough to stay inside a single ripple.

    Returns `(orientation_degrees, anisotropy)`:
      - orientation in [-90, 90] degrees
      - anisotropy in [0, 1] — 0 isotropic, 1 perfectly parallel

    Note both are *axial*, not directional: ripples at 10 deg and 190 deg are the
    same pattern. That's why the angles are doubled before averaging and halved
    after (below) — averaging raw angles would cancel 89 deg against -89 deg, which
    are nearly the same orientation.
    """
    Axx, Axy, Ayy = structure_tensor(meas, sigma=sigma)

    # Closed-form principal direction of a symmetric 2x2 matrix. The factor of 2
    # inside and 0.5 outside are the axial-angle convention described above.
    theta = 0.5 * np.arctan2(2.0 * Axy, (Axx - Ayy))

    # Eigenvalues of [[Axx, Axy], [Axy, Ayy]], written out rather than calling
    # an eigensolver per pixel.
    trace = Axx + Ayy
    det = np.sqrt((Axx - Ayy) ** 2 + 4.0 * Axy ** 2)
    lam1 = 0.5 * (trace + det)
    lam2 = 0.5 * (trace - det)

    # Coherence: how much more structure lies along the principal direction than
    # across it. Flat regions give lam1 ~ lam2 -> ~0 and contribute almost
    # nothing to the average below.
    aniso = (lam1 - lam2) / (lam1 + lam2 + 1e-8)
    w = np.clip(aniso, 0.0, 1.0)

    # Coherence-weighted circular mean in doubled-angle space, so confidently
    # oriented pixels dominate and featureless ones are ignored.
    c = np.sum(w * np.cos(2.0 * theta))
    s = np.sum(w * np.sin(2.0 * theta))
    theta_mean = 0.5 * np.arctan2(s, c)

    # Wrap into [-90, 90] — the full range of a distinct axial orientation.
    deg = float(np.degrees(theta_mean))
    if deg < -90: deg += 180
    if deg > 90: deg -= 180

    return deg, float(np.mean(w))


def _defect_density(meas: np.ndarray):
    """
    How often ripple lines terminate or fork, **per megapixel**.

    In a perfect ripple field every line runs unbroken across the frame. Real
    sandbars are full of interruptions — lines that stop dead (endpoints) or
    split in two (branch points). Counting them gives a measure of how ordered
    the pattern is, independent of its wavelength or orientation.

    Method: threshold the edge field to a binary mask (Otsu picks the cut
    automatically), thin it to one-pixel-wide lines, then classify each
    remaining pixel by how many of its 8 neighbours are also line pixels:

      1 neighbour   -> an endpoint (the line stops here)
      2 neighbours  -> ordinary interior point (the common case)
      3+ neighbours -> a branch point (the line forks)

    Returns `(endpoints_per_megapixel, branch_points_per_megapixel)`. Both are
    normalized by image area so a 2 MP and a 12 MP photo of the same sandbar
    give comparable numbers.
    """
    t = threshold_otsu(meas)
    bw = meas > t
    sk = skeletonize(bw).astype(np.uint8)

    # 8-neighbour count for every pixel, via shifted copies of the skeleton.
    # The four `roll`-of-a-`roll` terms are the diagonals.
    nbr = (
        np.roll(sk,1,0)+np.roll(sk,-1,0)+
        np.roll(sk,1,1)+np.roll(sk,-1,1)+
        np.roll(np.roll(sk,1,0),1,1)+
        np.roll(np.roll(sk,1,0),-1,1)+
        np.roll(np.roll(sk,-1,0),1,1)+
        np.roll(np.roll(sk,-1,0),-1,1)
    )

    endpoints = np.sum((sk==1)&(nbr==1))
    branchpts = np.sum((sk==1)&(nbr>=3))

    area = float(sk.size)
    scale = _PIXELS_PER_MEGAPIXEL / area

    return float(endpoints*scale), float(branchpts*scale)


def register_sand_analysis(hops: hs.Hops) -> None:

    @hops.component(
        "/sand_analysis",
        name="Sand Analysis",
        description="Analyze sand ripple wavelength/orientation",
        inputs=[
            hs.HopsString("ImagePath", "P", "Full image path"),
            hs.HopsBoolean("ComputeDefects", "D", "compute defect density", default=False),
        ],
        outputs=[
            hs.HopsNumber("Wavelength_px", "lam", "Dominant ripple wavelength, in pixels"),
            hs.HopsNumber("Orientation_deg", "theta", "Mean ripple orientation, degrees in [-90, 90]"),
            hs.HopsNumber("Anisotropy", "A", "Directional coherence, 0 (isotropic) to 1 (parallel)"),
            hs.HopsNumber("Endpoints", "E", "Line endpoints per megapixel (NaN unless ComputeDefects)"),
            hs.HopsNumber("Branchpoints", "B", "Line branch points per megapixel (NaN unless ComputeDefects)"),
            hs.HopsString("Status", "S", "'ok', or the exception text if the analysis failed"),
        ],
    )
    def sand_analysis(imagepath, computedefects):
        try:
            img = _load_grayscale(str(imagepath))
            meas = _measurement_image(img)

            wl = _dominant_wavelength_px(meas)
            ang, aniso = _orientation_and_anisotropy(meas)

            if computedefects:
                e, b = _defect_density(meas)
            else:
                e, b = float("nan"), float("nan")

            return wl, ang, aniso, e, b, "ok"

        # Deliberately catch everything: this runs inside a long-lived Hops
        # server driven from a live Grasshopper session, and an unreadable file
        # or a degenerate image shouldn't take the server down mid-session. The
        # failure surfaces as NaN outputs plus the exception text on Status.
        except Exception as err:
            msg = f"{type(err).__name__}: {err}"
            return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), msg
