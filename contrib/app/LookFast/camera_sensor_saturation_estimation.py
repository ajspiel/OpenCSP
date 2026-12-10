import re
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.integrate import simpson
import matplotlib.pyplot as plt

import contrib.app.LookFast.lookback_tools as lbt
import opencsp.common.lib.tool.file_tools as ft

import opencsp.common.lib.opencsp_path.opencsp_root_path as opencsp_path

PLANK = 6.62607015e-34  # Planck's constant. Units: J * s  (Joule-seconds)
SPEED_OF_LIGHT = 299792458  # Speed of light.    Units: m / s  (meters per second)
SUN_SIZE = 9.4  # Apparent size of the solar disk. Units: mrad  (miliradians)
SUN_SIZE_RADIANS = SUN_SIZE / 1000  # Apparent size of the solar disk. Units: rad  (radians)


def solar_flux_ground_ASTM(am15_dir, am15_file_name):
    ASTM_15_data = pd.read_excel(ft.join(am15_dir, am15_file_name))
    am15_data = ASTM_15_data.iloc[2:].to_numpy()

    wavelengths = am15_data[:, 0]
    direct_gnd_irrad = am15_data[:, 1]

    total_pfd_ground = simpson(y=direct_gnd_irrad, x=wavelengths)  # Produces a value in W/m^2
    return total_pfd_ground


def solar_photon_flux_ground_ASTM(
    am15_dir, am15_file_name, wavelength_scaling_coeff=1.0, wavelength_range=None, transmission_spectrum=None
):
    """
    Calculate solar photon flux at ground level using ASTM G173 data.

    Parameters:
    - am15_dir: Directory containing the ASTM G173 file
    - am15_file_name: Name of the ASTM G173 Excel file
    - wavelength_scaling_coeff: Flat scaling coefficient (used if transmission_spectrum is None)
    - wavelength_range: Tuple of (min_wavelength, max_wavelength) in nm to integrate over
    - transmission_spectrum: Array of transmission coefficients corresponding to wavelengths

    Returns:
    - Photon flux spectral density in photons/(s*m^2)
    """
    ASTM_15_data = pd.read_excel(ft.join(am15_dir, am15_file_name))
    am15_data = ASTM_15_data.iloc[2:].to_numpy()

    wavelengths = am15_data[:, 0]
    # ASTM G173 Solar Spectral Irradiance.
    # Units: W / (m^2 * nm)  --> Which is fundamentally: Joule / (s * m^2 * nm)
    direct_gnd_irrad = am15_data[:, 1]

    # Apply wavelength range filter if specified
    if wavelength_range is not None:
        min_wl, max_wl = wavelength_range
        mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
        wavelengths = wavelengths[mask]
        direct_gnd_irrad = direct_gnd_irrad[mask]

    # =============================================================================
    # UNIT CONVERSIONS & INTERMEDIATE VARIABLES
    # =============================================================================
    # Convert the wavelength values to meters to match the SI units of 'c' (m/s).
    # New Variable Units: m (meters)
    wavelengths_m = wavelengths * 1e-9

    # Use transmission spectrum if provided, otherwise use flat coefficient
    if transmission_spectrum is not None:
        # Ensure transmission spectrum matches wavelength array length
        if len(transmission_spectrum) != len(wavelengths):
            raise ValueError("Transmission spectrum length must match wavelength array length")
        tau_wave = transmission_spectrum
    else:
        tau_wave = np.ones_like(direct_gnd_irrad) * wavelength_scaling_coeff

    # =============================================================================
    # SPECTRAL PHOTON FLUX DENSITY (The Integrand)
    # =============================================================================
    # This step calculates the photon arrival rate per wavelength bin.
    # Dimensional breakdown of this specific calculation line:
    # Numerator:   [Joule / (s * m^2 * nm)] * [Dimensionless] * [m]  =  [Joule * m / (s * m^2 * nm)]
    # Denominator: [Joule * s] * [m / s]                            =  [Joule * m]
    # Result:      [Joule * m / (s * m^2 * nm)] / [Joule * m]       =  1 / (s * m^2 * nm)
    #
    # New Variable Units: photons / (s * m^2 * nm)
    scaled_irr_wave = (direct_gnd_irrad * tau_wave * wavelengths_m) / (PLANK * SPEED_OF_LIGHT)

    # =============================================================================
    # FINAL INTEGRATION
    # =============================================================================
    # Integrate across the wavelength spectrum using Simpson's rule.
    # This numerically multiplies our 'photon_flux_spectral' array by the step
    # size segments along the 'wavelengths_nm' axis.
    #
    # Dimensional breakdown of integration:
    # [photons / (s * m^2 * nm)] * [nm]  =  photons / (s * m^2)
    #
    # Final Variable Units: photons * s^-1 * m^-2  (Photons per second per meter squared)
    photon_flux_spectral = simpson(y=scaled_irr_wave, x=wavelengths)
    return photon_flux_spectral


def calculate_photon_flux_density(
    pfd_ground, weather_factor, concentration_factor, camera_lens_area, beam_area, camera_sensor_area_um2
):
    field_irr = pfd_ground * weather_factor  # photons / (s * m^2)
    beam_irr = field_irr * concentration_factor  # photons / (s * m^2)
    camera_lens_irr = beam_irr * (camera_lens_area / beam_area)  # photons / (s * m^2)
    camera_lens_irr_converted = camera_lens_irr * 1 / (10**12)  # photons / (s * m^2) * m^2/um^2
    # camera_lens_irr = beam_irr * camera_lens_area  # photons / (s)
    # camera_sensor_flux_density = camera_lens_irr / camera_sensor_area_um2  # photons / (s * um^2)
    return camera_lens_irr_converted  # photons / (s * um^2) @ the start of the camera lens


def concentration_factor_calc(mirror_facet_area, number_of_facets, spot_diameter):
    area_field = mirror_facet_area * number_of_facets  # meters * meters = meters squared
    spot_area = np.pi * (spot_diameter / 2) ** 2  # meters squared
    concentration = area_field / spot_area
    return concentration


def analyze_heliostat_beams(
    distances,
    total_effective_aperture_areas,
    incident_intensity,
    target_radius=0.1,  # meters
    target_center=(0, 0),  # (x, y) in meters
    grid_resolution=500,
    plot_extent=None,
    imperfect_focus=False,
    beam_outlines=False,
    create_plot=True,
):
    """
    Analyze superposition of heliostat beams and calculate power on a target.

    Parameters:
    -----------
    distances : array-like
        Distances from each heliostat to the target (meters)
    total_effective_aperture_areas: array-like
        Total effective aperture areas for heliostats (m^2) with the same array size as distances
    incident_intensity : float
        Incident solar intensity on heliostats photons / (s * m^2)
    target_radius : float
        Radius of the small circular target area (meters)
    target_center : tuple
        (x, y) coordinates of target center (meters)
    grid_resolution : int
        Number of points along each axis for the intensity grid
    plot_extent : float or None
        Half-width of the plot area (meters). If None, auto-calculated
    imperfect_focus : True or False
        Determines if a perfect focus heliostat is assumed for all or if effective heliostat diameter is applied and added to the minimum beam size
    beam_outlines : True or False
        Determines if outlines of individual beams are rendered in a cyan color
    create_plot : True or False
        Determines if a plot is generated at all or just numbers

    Returns:
    --------
    dict with keys:
        'total_power': Total power on the target circle (W)
        'average_intensity': Average intensity on the target (W/m²)
        'peak_intensity': Peak intensity in the entire field (W/m²)
        'fig': matplotlib figure object
        'intensity_grid': 2D array of intensity values
        'x_grid': x-coordinates of grid
        'y_grid': y-coordinates of grid
    """

    # Convert inputs to numpy arrays
    distances = np.asarray(distances)  # meters

    if imperfect_focus:
        created_beam_sizes = beam_superposition_calc(
            distances=distances, total_effective_aperture_areas=total_effective_aperture_areas
        )
    else:
        created_beam_sizes = perfect_beam_superposition_calc(distances=distances)  # meters
    beam_ratios = total_effective_aperture_areas / created_beam_sizes  # area/area -> unitless

    beam_intensities = beam_ratios * incident_intensity  # photons / (s * m^2) per heliostat beam

    n_beams = len(created_beam_sizes)

    # Determine plot extent
    if plot_extent is None:
        max_spot_radius = np.max(created_beam_sizes)
        plot_extent = max(1.25 * max_spot_radius, 1.25 * target_radius)

    # Create coordinate grid
    x = np.linspace(-plot_extent, plot_extent, grid_resolution)
    y = np.linspace(-plot_extent, plot_extent, grid_resolution)
    X, Y = np.meshgrid(x, y)

    # Calculate distance from origin for each grid point
    R = np.sqrt(X**2 + Y**2)

    # Initialize intensity grid
    intensity_grid = np.zeros_like(R)

    # Superpose all beams (assuming uniform circular distribution)
    for i in range(n_beams):
        # Add intensity where distance from center is within spot radius
        mask = R <= created_beam_sizes[i]
        intensity_grid[mask] += beam_intensities[i]

    # Calculate power on target circle using numerical integration
    # Method 1: Simple averaging over grid points within target
    target_x, target_y = target_center
    R_target = np.sqrt((X - target_x) ** 2 + (Y - target_y) ** 2)
    target_mask = R_target <= target_radius

    if np.sum(target_mask) > 0:
        # Average intensity on target (area-weighted average)
        average_intensity_in_rio = np.mean(intensity_grid[target_mask])
        max_in_roi = np.max(intensity_grid[target_mask])

        # Total power = average intensity × target area
        target_area = np.pi * target_radius**2
        total_in_roi = average_intensity_in_rio * target_area
    else:
        average_intensity_in_rio = 0
        total_in_roi = 0
        max_in_roi = 0

    if create_plot:
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Plot 1: Intensity distribution
        im1 = ax1.contourf(X, Y, intensity_grid, levels=50, cmap='hot')
        ax1.set_xlabel('X Position (m)')
        ax1.set_ylabel('Y Position (m)')
        ax1.set_title('Superposition of Heliostat Beams')
        ax1.set_aspect('equal')

        # Add circles showing individual beam boundaries
        if beam_outlines:
            for i, radius in enumerate(created_beam_sizes):
                circle = plt.Circle(
                    (0, 0), radius, fill=False, edgecolor='cyan', linestyle='--', alpha=0.5, linewidth=1
                )
                ax1.add_patch(circle)

        # Add target circle
        target_circle = plt.Circle(
            target_center, target_radius, fill=False, edgecolor='lime', linewidth=2, label='Target'
        )
        ax1.add_patch(target_circle)
        ax1.legend()

        plt.colorbar(im1, ax=ax1, label='Intensity (photons / (s * m^2))')

        # Plot 2: Cross-section through center
        center_idx = grid_resolution // 2
        ax2.plot(x, intensity_grid[center_idx, :], 'b-', linewidth=2, label='Origin Cross Section Horizontal')
        ax2.plot(x, intensity_grid[:, center_idx], 'r--', linewidth=2, label='Origin Cross Secton Vertical')
        ax2.axvline(target_center[0] - target_radius, color='lime', linestyle=':', alpha=0.7, label='Target bounds')
        ax2.axvline(target_center[0] + target_radius, color='lime', linestyle=':', alpha=0.7)
        ax2.set_xlabel('Position (m)')
        ax2.set_ylabel('photons / (s * m^2)')
        ax2.set_title('Intensity Cross-Section')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()
    else:
        fig = None

    # Return results
    return {
        'total_in_target_area': total_in_roi,  # photons/s
        'average_in_target_area': average_intensity_in_rio,  # photons/(s*m^2)
        'peak_in_target_area': max_in_roi,  # photons/(s*m^2)
        'peak_intensity_full_map': np.max(intensity_grid),  # photons/(s*m^2)
        'fig': fig if fig else None,
        'intensity_grid': intensity_grid,
        'x_grid': X,
        'y_grid': Y,
        'beam_info': {'spot_diameters': created_beam_sizes, 'beam_intensities': beam_intensities},
    }


def perfect_beam_superposition_calc(distances):
    """This function returns the smallest possible spot size for a given distance for a perfect point focus concentrating solar reflector assuming that the sun is not a point source, but with discrete angular size.

    This function does not include off-axis optical aberations.

    Parameters
    ----------
    distances : numpy array of floats
        Defult assumption in meters, but output unit will be the same as the input distance unit. This array must describe the distance from a perfect concentrating solar optic to a target.

    Returns
    -------
    numpy array of diameter of circular spot size in the length unit of the input distances.
    """
    return SUN_SIZE_RADIANS * distances


def beam_superposition_calc(distances, total_effective_aperture_areas):
    """This function produces an estimate of spot size assuming imperfect point focus concentrating solar reflector

    Parameters
    ----------
    distances : numpy array of floats
        Defult assumption in meters, but output unit will be the same as the input distance unit. This array must describe the distance from a perfect concentrating solar optic to a target.
    total_effective_aperture_areas : numpy array of floats
        The assumed total effectuve aperture area of a heliostat, with an array size matching that of distances. This array assumes off normal angle (cosine losses) for aperture area adjustment to effective aperture area are already included.

    Returns
    -------
    numpy array of diameter of circular spot size in the length unit of the input distances.
    """
    effective_heliostat_diameter = (4 * total_effective_aperture_areas / np.pi) ** (0.5)  # meters
    spot_sizes = effective_heliostat_diameter + (SUN_SIZE_RADIANS * distances)

    return spot_sizes


def calculate_necessary_filter_factor(
    FWC, S_dark, I_dark, I_photon, QE, pixel_area_um, ISO, ISO_unity, f_num, shutter_speed
):
    # electrons/second - electrons/second
    term_1 = ((FWC - S_dark) / shutter_speed) - I_dark
    # photons/(second*um^2) * electrons/photon * um^2
    term_2 = I_photon * QE * pixel_area_um
    # Unitless gain value for camera settings compared to ISO 100 and f-1.0 aperture baseline
    term_3 = (ISO / ISO_unity) * (1 / f_num**2)
    term_4 = 1 / (term_2 * term_3)

    filter_factor = term_1 * term_4
    return filter_factor


def calculate_optical_density(filter_factor):
    OD = -np.log(filter_factor) / np.log(10)
    return OD


def calculate_dark_current_at_temperature(I_dark_0C, sensor_temp_C, growth_factor=2 / 6):
    """Calculate an estimate of dark current at a given temperature
    Parameters
    ----------
    I_dark_0C : float
        estimate of dark current at 0 degrees Celcius in units of electrons/pixel/second
    sensor_temp_C : float
        estimation of the sensor temperature in degrees Celcius
    growth_factor : float, optional
        estimation of the growth in dark current as a function of temperature, by default 2/6 which means a multiple of 2 growth every 6 degrees Celcius rise over 0 C.

    returns
    I_dark : float
        dark current estimate at sensor temper in units of electron/pixel/second
    """

    I_dark = I_dark_0C + I_dark_0C * (sensor_temp_C * growth_factor)
    return I_dark


def plot_camera_results(
    results, heliostat_multiples, heliostat_facet_aperture_area, facets_per_heliostat, show_plots=False
):
    """
    Generate plots showing filter factors and optical densities for all camera configurations.

    Parameters:
    - results: Dictionary of results from run_camera_analysis
    - heliostat_multiples: Array of heliostat counts
    - heliostat_facet_aperture_area: Area of each heliostat facet aperture in m²
    - facets_per_heliostat: Number of facets per heliostat
    """
    # Create figure with two subplots (one for each metric)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # Define a set of colors and markers for different configurations
    colors = plt.cm.tab20(np.linspace(0, 1, len(results)))
    markers = ['o', 's', 'D', '^', 'v', '>', '<', 'p', '*', 'h', 'H', '+', 'x', 'd', '|', '_']

    # Create a list to store all lines for the legend
    lines = []
    labels = []

    # Calculate total heliostat area for title
    total_heliostat_area = heliostat_facet_aperture_area * facets_per_heliostat

    # Plot filter factors
    for i, (config_key, data) in enumerate(results.items()):
        config = data['config']
        label = (
            f"{config['name']} | "
            f"f/{config['aperture']} | "
            f"ISO {config['ISO']} | "
            f"{config['shutter_speed']*1000:.0f}ms"
        )

        # Use consistent color and marker for this configuration
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]

        (line1,) = ax1.plot(
            heliostat_multiples,
            data['filter_factors'],
            color=color,
            marker=marker,
            linestyle='-',
            markersize=5,
            linewidth=2,
            label=label,
        )

        # Store line and label for legend
        lines.append(line1)
        labels.append(label)

    ax1.set_ylabel('Filter Factor')
    ax1.set_title(
        f'Filter Factor vs Number of Heliostats with {facets_per_heliostat} facets\n'
        f'{total_heliostat_area:.2f} m² total per heliostat'
    )
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Plot optical densities with same color/marker combinations
    for i, (config_key, data) in enumerate(results.items()):
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]

        ax2.plot(
            heliostat_multiples,
            data['optical_densities'],
            color=color,
            marker=marker,
            linestyle='-',
            markersize=5,
            linewidth=2,
        )

    ax2.set_xlabel('Number of Heliostats')
    ax2.set_ylabel('Optical Density')
    ax2.set_title(
        f'Filter Factor vs Number of Heliostats with {facets_per_heliostat} facets\n'
        f'{total_heliostat_area:.2f} m² total per heliostat'
    )
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Plot filter factors
    for i, (config_key, data) in enumerate(results.items()):
        # Use consistent color and marker for this configuration
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]

        ax3.plot(
            heliostat_multiples,
            np.full_like(data['filter_factors'], 1.0)
            - data['filter_factors'] * np.full_like(data['filter_factors'], 100),
            color=color,
            marker=marker,
            linestyle='-',
            markersize=5,
            linewidth=2,
        )

    ax3.set_ylabel('Required Reflectivity (%)')
    ax3.set_title(
        f'Required Reflectivity Derived from Filter Factor vs Number of Heliostats with {facets_per_heliostat} facets\n'
        f'{total_heliostat_area:.2f} m² total per heliostat'
    )
    ax3.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Create a single legend for both plots
    fig.legend(lines, labels, loc='right', fancybox=True, shadow=True, ncol=1)

    plt.tight_layout()
    plt.subplots_adjust(right=0.75)  # Make room for legend
    if show_plots:
        plt.show()
    return fig, (ax1, ax2, ax3)


def run_camera_analysis(
    camera_configs,
    heliostat_multiples,
    facets_per_heliostat,
    facet_area,
    heliostat_distances,
    weather_attn_factor,
    pfd_ground,
    plot_photon_flux=False,
):
    """
    Run analysis for multiple camera configurations and return structured results.

    Parameters:
    - camera_configs: List of camera configuration dictionaries
    - heliostat_multiples: Array of heliostat counts
    - facets_per_heliostat: Array containing the number of facets per heliostat
    - facet_area: area of a heliostat facet aperture in meters squared
    - heliostat_distances: Array of distances from heliostat to target location (one per heliostat count)
    - weather_attn_factor: Weather attenuation factor
    - pfd_ground: Ground photon flux density
    - plot_photon_flux: plotting photon flux option for each set of heliostats

    Returns:
    - Dictionary containing all results organized by camera configuration
    """
    results = {}

    for config in camera_configs:
        # Generate a unique key for this configuration
        config_key = (config['name'], config['aperture'], config['ISO'], config['shutter_speed'])

        filter_factors = []
        optical_densities = []
        photon_fluxes_lens = []
        photon_fluxes_pixel = []

        # heliostats_list = []
        # distances_list = []
        # aperture_area_list = []

        for helios, fac_area, num_fac in zip(heliostat_multiples, facet_area, facets_per_heliostat):
            '''
            concentration_factor = concentration_factor_calc(
                mirror_facet_area=fac_area, number_of_facets=num_fac * helios, spot_diameter=beam
            )
            concentrations.append(concentration_factor)

            I_photon_lens = calculate_photon_flux_density(
                pfd_ground=pfd_ground,
                weather_factor=weather_attn_factor,
                concentration_factor=concentration_factor,
                camera_lens_area=np.pi * (camera_lens_diameter / 2) ** 2,
                beam_area=beam,
                camera_sensor_area_um2=config["sensor_area"],
            )
            # photons / (s * um^2) @ the start of the camera lens * sensor area in square microns / area of the camera lens in square microns
            eta_lens = (config["sensor_area"]) / (np.pi * ((camera_lens_diameter / 2) * 1e6) ** 2)
            I_photon = I_photon_lens * eta_lens  # photon flux at the lens
            photon_fluxes.append(I_photon)

            foo = analyze_heliostat_beams(
                    distances=heliostat_dist,
                    total_effective_aperture_areas=facets_per_heliostat * facet_aperture_area,
                    incident_intensity=pfd_ground,
                    target_radius=camera_lens_diameter / 2,
                    target_center=(0, 0),
                    grid_resolution=1500,
                )

            eta_lens = (config["sensor_area"] * 1e6) / (
                            np.pi * ((camera_lens_diameter / 2) * 1e6) ** 2
                        )  # unitless -> mm^2 converted to micrometers/ lens diameter in meters converted to micrometers
            eta_lens = (config["pixel_area"]) / (
                            np.pi * ((camera_lens_diameter / 2) * 1e6) ** 2
                        )  # unitless -> um^2 / lens area converted to micrometers squared
            I_photon_sensor_full = (
                            photons_in_target_area["total_in_target_area"] * eta_lens
                        )  # photons/(s) at lens * ratiometric for photons per sensor area in meters squared
            '''
            # heliostats_list.append(helios)
            # distances_list.append(helio_dists)
            # aperture_area_list.append(num_fac * fac_area * helios)

            # KEY FIX: Each FACET is an independent beam source
            # Total number of facets = number of heliostats × facets per heliostat
            total_num_facets = int(helios * num_fac)

            # Each facet has the same aperture area
            aperture_area_per_facet = fac_area  # m^2

            # Create arrays for the analyze_heliostat_beams function
            # Each facet from the same heliostat shares the same distance
            # We need to replicate each heliostat's distance num_fac times
            distances_array = np.repeat(
                heliostat_distances[: int(helios)], num_fac
            )  # meters, array of length total_num_facets
            aperture_areas_array = np.full(
                total_num_facets, aperture_area_per_facet
            )  # m^2, array of length total_num_facets

            photons_in_target_area = analyze_heliostat_beams(
                distances=distances_array,
                total_effective_aperture_areas=aperture_areas_array,
                incident_intensity=pfd_ground * weather_attn_factor,
                target_radius=config["Lens_diameter"] / 2,
                target_center=config["Lens_center"],
                grid_resolution=500,
                create_plot=plot_photon_flux,
            )
            photon_fluxes_lens.append(photons_in_target_area)

            I_photon_lens_full = photons_in_target_area["peak_in_target_area"]  # photons/(s*m^2) at lens

            I_photon_lens = I_photon_lens_full * (np.pi * (config["Lens_diameter"] / 2) ** 2)  # photons/s peak at lens

            # I_photon_lens_um = I_photon_lens_full * (1 / (10**12))  # photons/(s*m^2) at pixel * m^2/um^2 conversion

            I_photon = I_photon_lens * (config["pixel_area"] / (config["sensor_area"] * 1e6))

            photon_fluxes_pixel.append(I_photon)

            filter_factor = calculate_necessary_filter_factor(
                FWC=config["FWC"],
                S_dark=config["S_dark"],
                I_dark=calculate_dark_current_at_temperature(config["I_dark"], config["sensor_temperature"]),
                I_photon=I_photon,  # photons/(s*um^2) at pixel
                QE=config["QE"],
                pixel_area_um=config["pixel_area"],
                ISO=config["ISO"],
                ISO_unity=config["ISO_unity"],
                f_num=config["aperture"],
                shutter_speed=config["shutter_speed"],
            )
            filter_factors.append(filter_factor)

            optical_density = calculate_optical_density(filter_factor)
            optical_densities.append(optical_density)

        # Store results for this configuration
        results[config_key] = {
            'config': config,
            'filter_factors': filter_factors,
            'optical_densities': optical_densities,
            'photon_fluxes_lens': photon_fluxes_lens,
            'photon_fluxes_pixel': photon_fluxes_pixel,
        }

    return results


def export_results_to_csv(results, output_filepath, metadata=None):
    """
    Export camera analysis results to a CSV file for easy comparison across model runs.

    Parameters:
    -----------
    results : dict
        Dictionary of results from run_camera_analysis
    output_filepath : str
        Full path where the CSV file should be saved
    metadata : dict, optional
        Additional metadata to include in the CSV (e.g., pfd_ground, weather_attn_factor, etc.)

    Returns:
    --------
    pandas.DataFrame
        The dataframe that was exported to CSV
    """

    # Create a list to hold all rows
    rows = []

    # Extract data from results dictionary
    for config_key, data in results.items():
        config = data['config']

        # Get the number of scenarios (should be same for all arrays)
        n_scenarios = len(data['filter_factors'])

        # Create a row for each scenario
        for i in range(n_scenarios):
            row = {
                # Camera configuration
                'camera_model': config['name'],
                'aperture_f_number': config['aperture'],
                'ISO': config['ISO'],
                'shutter_speed_sec': config['shutter_speed'],
                'shutter_speed_ms': config['shutter_speed'] * 1000,
                # Camera sensor properties
                'FWC_electrons': config['FWC'],
                'S_dark_electrons': config['S_dark'],
                'I_dark_e_per_pix_per_sec': config['I_dark'],
                'pixel_area_um2': config['pixel_area'],
                'QE_electrons_per_photon': config['QE'],
                'ISO_unity': config['ISO_unity'],
                # Scenario index
                'scenario_index': i,
                # Results
                'filter_factor': data['filter_factors'][i],
                'optical_density': data['optical_densities'][i],
                'photon_flux_lens_photons_per_s_m2': data['photon_fluxes_lens'][i]['peak_in_target_area'],
                'photon_flux_pixel_photons_per_s_um2': data['photon_fluxes_pixel'][i],
            }

            # Add metadata if provided
            if metadata is not None:
                for key, value in metadata.items():
                    # Handle array-like metadata (e.g., per-scenario values)
                    if isinstance(value, (list, np.ndarray)) and len(value) == n_scenarios:
                        row[key] = value[i]
                    # Handle scalar metadata (same for all scenarios)
                    else:
                        row[key] = value

            rows.append(row)

    # Create DataFrame
    df = pd.DataFrame(rows)

    # Sort by camera model, then settings, then scenario
    df = df.sort_values(['camera_model', 'aperture_f_number', 'ISO', 'shutter_speed_sec', 'scenario_index'])

    # Export to CSV
    df.to_csv(output_filepath, index=False)

    print(f"Results exported to: {output_filepath}")
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    return df


if __name__ == "__main__":
    run_time_str = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    results_output_directory = (
        r"\\snl\Collaborative\NSTTF_Optics\WorkInProgress\ajspiel\Camera_Sensor_Analysis\Needed_Optical_Density_Plots"
    )
    # Define base camera configurations
    base_configs = {
        "Nikon D3300": {
            "FWC": 34446,  # electrons
            "S_dark": 2,  # electrons
            "I_dark": 0.035,  # electrons/pixel/second @ 0 C doubling for each 6 degree rise in temperature
            "sensor_area": 23.5 * 15.6,  # mm^2
            "pixel_area": 15.13,  # micrometers squared
            "QE": 0.56,  # electrons/photon
            "ISO_unity": 841,  # unity point where iso setting corresponds to a ratio of one electron per digital number
            "Lens_diameter": 0.052,  # meters for reflective ND 4.0 Optic Installed
            "Lens_center": (0, 0),  # location of the camera lens center relative to the superimposed spot center
            "sensor_temperature": 45,  # degrees celcius
        },
        "Nikon D3200": {
            "FWC": 28746,  # electrons
            "S_dark": 3,  # electrons
            "I_dark": 0.035,  # electrons/pixel/second @ 0 C doubling for each 6 degree rise in temperature
            "sensor_area": 23.2 * 15.4,  # mm^2
            "pixel_area": 14.28,  # micrometers squared
            "QE": 0.43,  # electrons/photon
            "ISO_unity": 701.8,  # unity point where iso setting corresponds to a ratio of one electron per digital number
            "Lens_diameter": 0.052,  # meters for reflective ND 4.0 Optic Installed
            "Lens_center": (0, 0),  # location of the camera lens center relative to the superimposed spot center
            "sensor_temperature": 45,  # degrees celcius
        },
        "Nikon D3400": {
            "FWC": 35669,  # electrons
            "S_dark": 1.5,  # electrons
            "I_dark": 0.035,  # electrons/pixel/second @ 0 C doubling for each 6 degree rise in temperature
            "sensor_area": 23.5 * 15.6,  # mm^2
            "pixel_area": 15.275,  # micrometers squared
            "QE": 0.46,  # electrons/photon
            "ISO_unity": 870.8,  # unity point where iso setting corresponds to a ratio of one electron per digital number
            "Lens_diameter": 0.052,  # meters for reflective ND 4.0 Optic Installed
            "Lens_center": (0, 0),  # location of the camera lens center relative to the superimposed spot center
            "sensor_temperature": 45,  # degrees celcius
        },
    }

    cameras_to_test = ["Nikon D3400", "Nikon D3300", "Nikon D3200"]

    simulation_cases = 50

    heliostat_multiples = np.linspace(1, simulation_cases, simulation_cases)
    facets_per_heliostat = np.full(simulation_cases, 1)
    facet_aperture_area = np.full(simulation_cases, 1.2192**2)  # m^2
    # receiver_area = np.full(simulation_cases, 1)  # m^2
    heliostat_dist = np.linspace(100, 300, simulation_cases)  # m

    wavelength_scaling_array = 1
    weather_attn_factor = 1
    # camera_lens_diameter = 0.052  # meters for reflective ND 4.0 Optic Installed
    # sensor_temperature_estimate = 45  # degrees celcius

    pfd_ground = solar_photon_flux_ground_ASTM(
        am15_dir=opencsp_path.opencsp_top_level_dir(),
        am15_file_name="ASTM_G173-23_Direct_Normal_and_Hemispherical_Irradiance_Standard_Air_Mass_1.5.xlsx",
        wavelength_scaling_coeff=wavelength_scaling_array,
        wavelength_range=(280, 4000),
    )  # photons * s^-1 * m^-2  (Photons per second per meter squared)

    foo = analyze_heliostat_beams(
        distances=heliostat_dist,
        total_effective_aperture_areas=facets_per_heliostat * facet_aperture_area,
        incident_intensity=pfd_ground,
        target_radius=0.052 / 2,
        target_center=(0, 0),
        grid_resolution=500,
    )

    # Generate camera configurations with different settings
    camera_configs = []
    # For each camera model
    for model, base in base_configs.items():
        if model not in cameras_to_test:
            continue
        else:
            # Test different apertures
            for aperture in [5.6, 8, 14]:
                # Test different ISOs
                for iso in [100, 400]:
                    # Test different shutter speeds
                    for shutter_speed in [1 / 30, 1 / 300]:
                        config = base.copy()
                        config.update({"name": model, "aperture": aperture, "ISO": iso, "shutter_speed": shutter_speed})
                        camera_configs.append(config)

    # Run analysis
    results = run_camera_analysis(
        camera_configs=camera_configs,
        heliostat_multiples=heliostat_multiples,
        facets_per_heliostat=facets_per_heliostat,
        facet_area=facet_aperture_area,
        heliostat_distances=heliostat_dist,
        weather_attn_factor=weather_attn_factor,
        pfd_ground=pfd_ground,
    )

    # Export results to CSV
    metadata = {
        'num_heliostats': heliostat_multiples,
        'facets_per_heliostat': facets_per_heliostat,
        'facet_aperture_area_m2': facet_aperture_area,
        'pfd_ground_photons_per_s_m2': pfd_ground,
        'weather_attenuation_factor': weather_attn_factor,
    }

    # csv_filepath = ft.join(results_output_directory, f"Camera_Analysis_Results_{run_time_str}.csv")
    csv_filepath = ft.join(results_output_directory, f"Camera_Analysis_Results_test.csv")
    df_results = export_results_to_csv(results, csv_filepath, metadata=metadata)

    # Generate plots
    figure, axes = plot_camera_results(
        results,
        heliostat_multiples,
        heliostat_facet_aperture_area=facet_aperture_area[0],
        facets_per_heliostat=facets_per_heliostat[0],
        show_plots=True,
    )
    print("done")
