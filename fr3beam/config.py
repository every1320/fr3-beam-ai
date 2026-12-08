"""System-level configuration for the 7 GHz (6G FR3) beam-prediction study.

Everything that defines the physical scenario lives here so that the
simulator, the baselines, the AI models and the dashboard agree on one setup.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

C0 = 299_792_458.0  # speed of light [m/s]


@dataclass(frozen=True)
class ArrayCfg:
    """gNB uniform planar array (y = horizontal, z = vertical, boresight = +x)."""

    fc_hz: float = 7.0e9
    ny: int = 16                 # horizontal elements
    nz: int = 16                 # vertical elements
    spacing_wl: float = 0.5      # element spacing in wavelengths
    downtilt_deg: float = 6.0    # mechanical downtilt of the panel
    elem_gain_dbi: float = 8.0   # 3GPP TR 38.901 element max gain
    elem_hpbw_deg: float = 65.0  # 3GPP TR 38.901 element 3 dB beamwidth
    elem_fb_db: float = 30.0     # front-to-back / max attenuation

    @property
    def wavelength_m(self) -> float:
        return C0 / self.fc_hz

    @property
    def n_elem(self) -> int:
        return self.ny * self.nz


@dataclass(frozen=True)
class CodebookCfg:
    """Set A (narrow, full array) and Set B (wide, sub-array) beam grids.

    Beams are defined on a grid in sine space (u_y = cos(el) sin(az), u_z = sin(el))
    in the panel frame.
    """

    # Set A: 32 x 8 = 256 narrow beams (2x oversampled in az, ~1.3x in el)
    n_az: int = 32
    n_el: int = 8
    uy_max: float = 0.866        # +/- 60 deg sector
    uz_min: float = -0.45        # ~ -27 deg below boresight (cell centre)
    uz_max: float = 0.15         # ~ +9 deg above boresight (horizon + roof-level scatterers)
    # Set B: 8 x 2 = 16 wide beams formed by an 8 x 4 sub-array
    wide_n_az: int = 8
    wide_n_el: int = 2
    wide_sub_y: int = 8
    wide_sub_z: int = 4

    @property
    def n_a(self) -> int:
        return self.n_az * self.n_el

    @property
    def n_b(self) -> int:
        return self.wide_n_az * self.wide_n_el


@dataclass(frozen=True)
class ScenarioCfg:
    """Geometric single-bounce cluster channel (macro / micro variants)."""

    name: str = "UMa"
    h_bs_m: float = 25.0
    h_ue_m: float = 1.5
    d_min_m: float = 35.0
    d_max_m: float = 400.0
    sector_deg: float = 60.0           # UE azimuth range +/- sector_deg
    los_d1_m: float = 18.0             # 38.901 LOS probability parameters
    los_d2_m: float = 63.0
    n_clusters_min: int = 3
    n_clusters_max: int = 6
    rays_per_cluster: int = 5
    scat_r_min_m: float = 5.0          # scatterer distance from the UE
    scat_r_max_m: float = 60.0
    scat_h_max_m: float = 25.0         # scatterer height range [0, h]
    ray_az_spread_deg: float = 2.0     # intra-cluster AoD spread
    ray_el_spread_deg: float = 1.0
    refl_loss_db: tuple = (6.0, 15.0)  # per-cluster reflection loss range
    nlos_exponent: float = 2.6         # path-loss exponent of reflected paths
    shadow_db: float = 3.0             # per-cluster lognormal shadowing
    blockage_db: tuple = (20.0, 35.0)  # LOS-path loss when blocked


UMA = ScenarioCfg()
UMI = replace(
    UMA,
    name="UMi",
    h_bs_m=10.0,
    d_min_m=20.0,
    d_max_m=200.0,
    los_d2_m=36.0,
    scat_r_max_m=40.0,
    scat_h_max_m=15.0,
    n_clusters_min=4,
    n_clusters_max=8,
)


@dataclass(frozen=True)
class LinkCfg:
    """Link budget and L1-RSRP measurement model."""

    p_re_dbm: float = 10.8      # 46 dBm over 3276 sub-carriers (100 MHz @ 30 kHz)
    meas_noise_db: float = 1.0  # L1-RSRP measurement error (std)
    quant_db: float = 1.0       # L1-RSRP report resolution
    floor_dbm: float = -140.0   # L1-RSRP report range lower bound
    ceil_dbm: float = -44.0     # L1-RSRP report range upper bound


@dataclass(frozen=True)
class TimeCfg:
    """Temporal (BM-Case2) set-up: periodic Set B reports, predict future Set A best beam."""

    dt_s: float = 0.080                  # Set B report period (80 ms)
    n_hist: int = 8                      # 640 ms of history
    horizons: tuple = (1, 2, 4, 8)       # 80 / 160 / 320 / 640 ms ahead
    speed_kmh: tuple = (3.0, 60.0)
    p_block: float = 0.02                # per-step LOS -> blocked probability (~0.25 /s);
                                         # unblocking rate is set per UE so the LOS share
                                         # matches the 38.901 LOS probability
    block_ramp_steps: int = 2            # ~100-160 ms diffraction ramp


@dataclass(frozen=True)
class ImpairmentCfg:
    """Hardware non-idealities of the real array (unknown to the models)."""

    phase_bits: int | None = None   # phase-shifter resolution (None = ideal)
    phase_err_deg: float = 0.0      # random static phase error (std)
    gain_err_db: float = 0.0        # random static gain error (std)
    fail_rate: float = 0.0          # fraction of dead elements
    seed: int = 7

    def scaled(self, s: float) -> "ImpairmentCfg":
        """Scale the random error terms (quantisation is kept)."""
        return replace(
            self,
            phase_err_deg=self.phase_err_deg * s,
            gain_err_db=self.gain_err_db * s,
            fail_rate=min(self.fail_rate * s, 0.9),
        )


IDEAL_HW = ImpairmentCfg()
# Typical production array after factory calibration: 5-bit phase shifters,
# residual calibration error (6 deg / 0.6 dB rms) and 3% dead elements.
REAL_HW = ImpairmentCfg(phase_bits=5, phase_err_deg=6.0, gain_err_db=0.6, fail_rate=0.03)

ARRAY = ArrayCfg()
CODEBOOK = CodebookCfg()
LINK = LinkCfg()
TIME = TimeCfg()
