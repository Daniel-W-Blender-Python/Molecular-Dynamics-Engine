import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import struct

try:
    import cupy as cp
    GPU_AVAILABLE = True
    print("GPU acceleration enabled via CuPy")
except ImportError:
    cp = np
    GPU_AVAILABLE = False
    print("CuPy not found. Running on CPU. Install with: pip install cupy-cuda12x")

class MDSimulation:
    """Flexible Molecular Dynamics simulation with Langevin dynamics and optional GPU acceleration"""

    def __init__(self, box_size=25.0, timestep=0.001, temperature=300, friction=1.0,
                 use_gpu=True, implicit_solvent=False):

        self.box_size = box_size
        self.dt = timestep
        self.temperature = temperature
        self.friction = friction
        self.implicit_solvent = implicit_solvent

        # Determine compute backend
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        if self.use_gpu:
            print(f"Using GPU: {cp.cuda.Device().name}")
        else:
            print("Using CPU")

        # Solvent model
        if self.implicit_solvent:
            print("Using implicit solvent model (Born approximation, ε=78.5)")
        else:
            print("Using explicit solvent model (ε=1.0 for vacuum)")

        # Physical constants
        self.kb = 0.008314  # Boltzmann constant (kJ/mol/K)

        # Unit conversion factor
        self.ke_conversion = 1.036427e-4
        self.mass_conversion = 0.01

        # Storage for molecules
        self.molecules = []

        # Arrays built from molecules list (on GPU if available)
        self.positions = None
        self.velocities = None
        self.forces = None
        self.masses = None
        self.masses_sim = None
        self.n_atoms = 0

        # Bond information
        self.bonds = []

        # LJ parameters per atom
        self.lj_epsilon = None
        self.lj_sigma = None

        # Charges per atom
        self.charges = None

        # Born radii for implicit solvent (only used if implicit_solvent=True)
        self.born_radii = None

        # Dipole information (only used for explicit water)
        self.dipole_moments = None
        self.dipole_vectors = None

        # Coulomb constant
        self.coulomb_k = 1389.35  # kJ*Angstrom/(mol*e^2)

        # Dielectric constant
        self.dielectric = 78.5 if implicit_solvent else 1.0

        # DCD file tracking
        self.dcd_file = None
        self.dcd_n_frames = 0
        self.pdb_filename = 'trajectory.pdb'
        self.dcd_filename = 'trajectory.dcd'

        # Storage for trajectories and energies
        self.trajectory = []
        self.kinetic_energies = []
        self.potential_energies = []
        self.temperatures = []
        self.solvation_energies = []
        self.membrane_potentials = []
        self.ion_concentrations = []  # Track ion concentrations over time

        self._initialized = False

        # Membrane properties (set by add_membrane)
        self.has_membrane = False
        self.membrane_radius = None
        self.membrane_center = None
        self.membrane_k = 500.0
        
        # Channel properties (set by add_channel)
        self.channels = []  # List of channel dictionaries
        self.channel_events = {}  # Track events per channel type

        # Ion permeabilities for GHK equation
        self.ion_permeabilities = {
            "Na+": 1.0,
            "K+": 1.0,
            "Cl-": 1.0
        }

        # Membrane potential and ion transport parameters
        self.membrane_potential = 0.0
        self.membrane_potential_initial = 0.0
        self.membrane_thickness = 3.0  # Angstroms
        self.ion_diffusion_coeff = 1.33  # Å²/ps (Na+ in water)

    def add_membrane(self, radius=15.0, location=None, force_constant=500.0):
        """
        Add a spherical membrane to the simulation
        
        Parameters:
        -----------
        radius : float
            Radius of the membrane sphere in Angstroms
        location : array-like or None
            Center of the membrane [x, y, z]. If None, uses box center
        force_constant : float
            Force constant for membrane potential (kJ/mol/Å^n)
        """
        if self._initialized:
            raise RuntimeError("Cannot add membrane after simulation is initialized.")
        
        if self.has_membrane:
            raise RuntimeError("Membrane already added. Only one membrane per simulation.")
        
        self.has_membrane = True
        self.membrane_radius = radius
        self.membrane_k = force_constant
        
        if location is None:
            location = [self.box_size/2, self.box_size/2, self.box_size/2]
        
        self.membrane_center = np.array(location, dtype=float)
        
        print(f"\n=== Membrane Added ===")
        print(f"  Radius: {radius} Å")
        print(f"  Center: {location}")
        print(f"  Force constant: {force_constant} kJ/mol/Å^n")

    def add_channel(self, channel_type="Na+", channel_density=0.01, channel_radius=2.0, 
                   channel_permeability=0.5, active_transport=True, pump_direction="out"):
        """
        Add ion channels to the membrane
        
        Parameters:
        -----------
        channel_type : str
            Type of ion that can pass through ("Na+", "K+", "Cl-")
        channel_density : float
            Number of channels per square Angstrom
        channel_radius : float
            Radius of each channel opening in Angstroms
        channel_permeability : float
            Probability (0-1) that ion inside passes through (passive transport)
        active_transport : bool
            Whether to enable active transport (pumping) from outside
        pump_direction : str
            Direction of active pumping: "in" or "out"
        """
        if not self.has_membrane:
            raise RuntimeError("Must add membrane before adding channels.")
        
        if self._initialized:
            raise RuntimeError("Cannot add channels after simulation is initialized.")
        
        channel_info = {
            "type": channel_type,
            "density": channel_density,
            "radius": channel_radius,
            "permeability": channel_permeability,
            "active_transport": active_transport,
            "pump_direction": pump_direction,
            "positions": None,
            "n_channels": 0
        }
        
        self.channels.append(channel_info)
        self.channel_events[channel_type] = 0
        
        print(f"\n=== Channel Added ===")
        print(f"  Ion type: {channel_type}")
        print(f"  Density: {channel_density} channels/Ų")
        print(f"  Channel radius: {channel_radius} Å")
        print(f"  Permeability: {channel_permeability * 100}%")
        print(f"  Active transport: {'Yes' if active_transport else 'No'}")
        if active_transport:
            print(f"  Pump direction: {pump_direction}")

    def _generate_ion_channels(self):
        """Generate uniformly distributed ion channels on the membrane surface for all channel types"""
        if not self.has_membrane:
            return
        
        surface_area = 4 * np.pi * self.membrane_radius**2
        
        for channel_info in self.channels:
            n_channels = int(surface_area * channel_info["density"])
            if n_channels == 0:
                n_channels = 1  # At least one channel
            
            channel_info["n_channels"] = n_channels
            
            # Use Fibonacci sphere algorithm for uniform distribution
            channels = []
            phi = np.pi * (3. - np.sqrt(5.))  # golden angle in radians
            
            for i in range(n_channels):
                y = 1 - (i / float(n_channels - 1)) * 2  # y goes from 1 to -1
                radius_at_y = np.sqrt(1 - y * y)  # radius at y
                
                theta = phi * i  # golden angle increment
                
                x = np.cos(theta) * radius_at_y
                z = np.sin(theta) * radius_at_y
                
                # Scale to membrane radius and add center offset
                channel_pos = np.array([x, y, z]) * self.membrane_radius
                channel_pos += self.membrane_center
                channels.append(channel_pos)
            
            channel_info["positions"] = self.xp.array(channels)
            
            print(f"\nGenerated {n_channels} {channel_info['type']} channels")

    def add_molecule(self, molecule_type, position=None):
        """Add a molecule to the simulation"""
        if self._initialized:
            raise RuntimeError("Cannot add molecules after simulation is initialized.")

        if position is None:
            position = np.random.uniform(0, self.box_size, 3)
        
        position = np.array(position, dtype=float)

        if molecule_type == "N":
            self.molecules.append({
                "name": "Nitrogen", "type": "atom", "mass": 14.007,
                "epsilon": 0.36, "sigma": 3.31, "position": position.copy(),
                "charge": 0.0, "born_radius": 1.824, "ion_type": None
            })

        elif molecule_type == "H":
            self.molecules.append({
                "name": "Hydrogen", "type": "atom", "mass": 1.008,
                "epsilon": 0.07, "sigma": 2.65, "position": position.copy(),
                "charge": 0.0, "born_radius": 1.2, "ion_type": None
            })

        elif molecule_type == "N2":
            nitrogen_mass = 14.007
            bond_length = 1.098
            bond_k = 2000.0
            direction = np.random.randn(3)
            direction /= np.linalg.norm(direction)
            center = position.copy()
            first_atom_idx = len(self.molecules)

            for i in range(2):
                sign = -1 if i == 0 else 1
                self.molecules.append({
                    "name": "Nitrogen", "type": "diatomic", "mass": nitrogen_mass,
                    "epsilon": 0.36, "sigma": 3.31,
                    "position": center + sign * 0.5 * bond_length * direction,
                    "charge": 0.0, "bond_partner": first_atom_idx + 1 - i,
                    "bond_length": bond_length, "bond_k": bond_k,
                    "born_radius": 1.824, "ion_type": None
                })

        elif molecule_type == "O2":
            oxygen_mass = 15.999
            bond_length = 1.208
            bond_k = 1800.0
            direction = np.random.randn(3)
            direction /= np.linalg.norm(direction)
            center = position.copy()
            first_atom_idx = len(self.molecules)

            for i in range(2):
                sign = -1 if i == 0 else 1
                self.molecules.append({
                    "name": "Oxygen", "type": "diatomic", "mass": oxygen_mass,
                    "epsilon": 0.39, "sigma": 3.43,
                    "position": center + sign * 0.5 * bond_length * direction,
                    "charge": 0.0, "bond_partner": first_atom_idx + 1 - i,
                    "bond_length": bond_length, "bond_k": bond_k,
                    "born_radius": 1.52, "ion_type": None
                })

        elif molecule_type == "Na+":
            self.molecules.append({
                "name": "Sodium", "type": "ion", "mass": 22.990,
                "epsilon": 0.13, "sigma": 2.43, "position": position.copy(),
                "charge": 1.0, "born_radius": 1.02, "ion_type": "Na+"
            })

        elif molecule_type == "K+":
            self.molecules.append({
                "name": "Potassium", "type": "ion", "mass": 39.098,
                "epsilon": 0.15, "sigma": 2.66, "position": position.copy(),
                "charge": 1.0, "born_radius": 1.38, "ion_type": "K+"
            })

        elif molecule_type == "Cl-":
            self.molecules.append({
                "name": "Chloride", "type": "ion", "mass": 35.453,
                "epsilon": 0.52, "sigma": 4.04, "position": position.copy(),
                "charge": -1.0, "born_radius": 1.81, "ion_type": "Cl-"
            })

        elif molecule_type == "H2O":
            if self.implicit_solvent:
                raise ValueError("Cannot add explicit water molecules when using implicit solvent model.")

            water_o_mass = 15.999
            water_h_mass = 1.008
            oh_bond_length = 0.9572
            hoh_angle = 104.5 * np.pi / 180

            center = position.copy()
            h1_local = np.array([oh_bond_length * np.cos(hoh_angle/2),
                                oh_bond_length * np.sin(hoh_angle/2), 0])
            h2_local = np.array([oh_bond_length * np.cos(hoh_angle/2),
                                -oh_bond_length * np.sin(hoh_angle/2), 0])

            phi = np.random.uniform(0, 2*np.pi)
            theta = np.random.uniform(0, np.pi)
            psi = np.random.uniform(0, 2*np.pi)

            Rz1 = np.array([[np.cos(phi), -np.sin(phi), 0],
                           [np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
            Ry = np.array([[np.cos(theta), 0, np.sin(theta)],
                          [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
            Rz2 = np.array([[np.cos(psi), -np.sin(psi), 0],
                           [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
            R = Rz2 @ Ry @ Rz1

            o_pos = center + R @ np.array([0, 0, 0])
            h1_pos = center + R @ h1_local
            h2_pos = center + R @ h2_local
            dipole_dir = R @ np.array([1, 0, 0])

            first_atom_idx = len(self.molecules)

            self.molecules.append({
                "name": "Oxygen", "type": "water", "mass": water_o_mass,
                "epsilon": 0.636, "sigma": 3.15061, "position": o_pos.copy(),
                "charge": -0.834, "dipole_moment": 1.85, "dipole_vector": dipole_dir,
                "water_molecule": first_atom_idx, "bond_partners": [first_atom_idx + 1, first_atom_idx + 2],
                "born_radius": 1.52, "ion_type": None
            })

            for h_pos in [h1_pos, h2_pos]:
                self.molecules.append({
                    "name": "Hydrogen", "type": "water", "mass": water_h_mass,
                    "epsilon": 0.0, "sigma": 1.0, "position": h_pos.copy(),
                    "charge": 0.417, "dipole_moment": 0.0, "dipole_vector": np.array([0, 0, 0]),
                    "water_molecule": first_atom_idx, "bond_partners": [first_atom_idx],
                    "born_radius": 1.2, "ion_type": None
                })
        else:
            raise ValueError(f"Unknown molecule type: {molecule_type}")

    def _initialize_simulation(self):
        """Build arrays from molecule list"""
        if self._initialized:
            return

        self.n_atoms = len(self.molecules)
        if self.n_atoms == 0:
            raise RuntimeError("No molecules added!")

        # Initialize arrays on GPU/CPU
        self.positions = self.xp.zeros((self.n_atoms, 3))
        self.velocities = self.xp.zeros((self.n_atoms, 3))
        self.forces = self.xp.zeros((self.n_atoms, 3))
        self.masses = self.xp.zeros(self.n_atoms)
        self.masses_sim = self.xp.zeros(self.n_atoms)
        self.lj_epsilon = self.xp.zeros(self.n_atoms)
        self.lj_sigma = self.xp.zeros(self.n_atoms)
        self.charges = self.xp.zeros(self.n_atoms)
        self.born_radii = self.xp.zeros(self.n_atoms)
        self.dipole_moments = self.xp.zeros(self.n_atoms)
        self.dipole_vectors = self.xp.zeros((self.n_atoms, 3))

        # Extract data from molecules and transfer to GPU
        pos_cpu = np.zeros((self.n_atoms, 3))
        masses_cpu = np.zeros(self.n_atoms)
        charges_cpu = np.zeros(self.n_atoms)
        epsilon_cpu = np.zeros(self.n_atoms)
        sigma_cpu = np.zeros(self.n_atoms)
        born_cpu = np.zeros(self.n_atoms)
        dipole_mom_cpu = np.zeros(self.n_atoms)
        dipole_vec_cpu = np.zeros((self.n_atoms, 3))

        for i, mol in enumerate(self.molecules):
            pos_cpu[i] = mol["position"]
            masses_cpu[i] = mol["mass"]
            charges_cpu[i] = mol["charge"]
            epsilon_cpu[i] = mol["epsilon"]
            sigma_cpu[i] = mol["sigma"]
            born_cpu[i] = mol.get("born_radius", 2.0)
            if "dipole_moment" in mol:
                dipole_mom_cpu[i] = mol["dipole_moment"]
                dipole_vec_cpu[i] = mol["dipole_vector"]

        # Transfer to GPU if using GPU
        self.positions = self.xp.asarray(pos_cpu)
        self.masses = self.xp.asarray(masses_cpu)
        self.masses_sim = self.masses * self.mass_conversion
        self.lj_epsilon = self.xp.asarray(epsilon_cpu)
        self.lj_sigma = self.xp.asarray(sigma_cpu)
        self.charges = self.xp.asarray(charges_cpu)
        self.born_radii = self.xp.asarray(born_cpu)
        self.dipole_moments = self.xp.asarray(dipole_mom_cpu)
        self.dipole_vectors = self.xp.asarray(dipole_vec_cpu)

        # Convert membrane center to GPU if needed
        if self.has_membrane:
            self.membrane_center = self.xp.asarray(self.membrane_center)

        # Build bond list
        self.bonds = []
        processed_bonds = set()
        for i, mol in enumerate(self.molecules):
            if "bond_partner" in mol:
                j = mol["bond_partner"]
                bond_pair = tuple(sorted([i, j]))
                if bond_pair not in processed_bonds:
                    self.bonds.append((i, j, mol["bond_k"], mol["bond_length"]))
                    processed_bonds.add(bond_pair)

            if mol["type"] == "water" and "bond_partners" in mol:
                for j in mol["bond_partners"]:
                    bond_pair = tuple(sorted([i, j]))
                    if bond_pair not in processed_bonds:
                        self.bonds.append((i, j, 4500.0, 0.9572))
                        processed_bonds.add(bond_pair)

        total_charge = float(self.xp.sum(self.charges))
        if abs(total_charge) > 1e-6:
            print(f"WARNING: System has net charge of {total_charge:.3f}e")

        # Generate ion channels
        if self.has_membrane:
            self._generate_ion_channels()

        print(f"\nInitialized: {self.n_atoms} atoms, {len(self.bonds)} bonds")
        if self.implicit_solvent:
            n_charged = int(self.xp.sum(self.xp.abs(self.charges) > 1e-6))
            print(f"Implicit solvent: {n_charged} charged particles, ε={self.dielectric}")
        
        # Calculate initial membrane potential
        if self.has_membrane:
            self.membrane_potential = self._calculate_ghk_potential()
            self.membrane_potential_initial = self.membrane_potential
            print(f"\nInitial membrane potential: {self.membrane_potential:.2f} mV")
        
        self._initialized = True

    def _check_ion_channels(self):
        """Check if any ions are near channels and transport them"""
        if not self.has_membrane or len(self.channels) == 0:
            return
        
        for channel_info in self.channels:
            channel_type = channel_info["type"]
            channel_positions = channel_info["positions"]
            channel_radius = channel_info["radius"]
            permeability = channel_info["permeability"]
            active_transport = channel_info["active_transport"]
            pump_direction = channel_info["pump_direction"]
            
            for i, mol in enumerate(self.molecules):
                # Only process ions of the correct type
                if mol.get("ion_type") != channel_type:
                    continue
                
                pos = self.positions[i]
                r_vec = pos - self.membrane_center
                r_mag = float(self.xp.linalg.norm(r_vec))
                
                # Only check ions close to membrane surface
                distance_from_membrane = abs(r_mag - self.membrane_radius)
                if distance_from_membrane > channel_radius + 1.0:
                    continue
                
                # Check if ion is outside the membrane
                is_outside = r_mag > self.membrane_radius
                
                # Check distance to each channel
                for channel_pos in channel_positions:
                    dist_to_channel = float(self.xp.linalg.norm(pos - channel_pos))
                    
                    # If ion is within channel radius
                    if dist_to_channel < channel_radius:
                        transported = False
                        
                        # Active transport (pumping) - always happens for outside ions
                        if is_outside and active_transport:
                            if pump_direction == "in":
                                self._transport_ion_through_channel(i, channel_pos, "in")
                                transported = True
                            elif pump_direction == "out":
                                # Outside ions trying to go in are blocked
                                pass
                        
                        # Passive transport for inside ions
                        elif not is_outside:
                            if pump_direction == "out" and active_transport:
                                # Active pumping out
                                self._transport_ion_through_channel(i, channel_pos, "out")
                                transported = True
                            elif np.random.random() < permeability:
                                # Passive diffusion out
                                self._transport_ion_through_channel(i, channel_pos, "out")
                                transported = True
                        
                        if transported:
                            self.channel_events[channel_type] += 1
                            break

    def _count_ions_in_regions(self):
        """Count ions by type inside and outside the membrane"""
        ions_inside = {}
        ions_outside = {}
        
        if not self.has_membrane:
            return ions_inside, ions_outside
        
        for i, mol in enumerate(self.molecules):
            ion_type = mol.get("ion_type")
            if ion_type is None:  # Not an ion
                continue
            
            pos = self.positions[i]
            r_vec = pos - self.membrane_center
            r_mag = float(self.xp.linalg.norm(r_vec))
            
            if r_mag < self.membrane_radius:
                ions_inside[ion_type] = ions_inside.get(ion_type, 0) + 1
            else:
                ions_outside[ion_type] = ions_outside.get(ion_type, 0) + 1
        
        return ions_inside, ions_outside

    def _calculate_ghk_potential(self):
        """
        Calculate membrane potential using Goldman-Hodgkin-Katz equation
        Returns potential in mV
        """
        if not self.has_membrane:
            return 0.0
        
        ions_inside, ions_outside = self._count_ions_in_regions()
        
        # Get ion counts (default to 1 to avoid division by zero)
        na_in = ions_inside.get("Na+", 1)
        na_out = ions_outside.get("Na+", 1)
        k_in = ions_inside.get("K+", 1)
        k_out = ions_outside.get("K+", 1)
        cl_in = ions_inside.get("Cl-", 1)
        cl_out = ions_outside.get("Cl-", 1)
        
        # Get permeabilities
        P_Na = self.ion_permeabilities.get("Na+", 1.0)
        P_K = self.ion_permeabilities.get("K+", 1.0)
        P_Cl = self.ion_permeabilities.get("Cl-", 1.0)
        
        # GHK equation
        RT_over_F = (8.314 * self.temperature) / 96485.0 * 1000.0  # in mV
        
        # For anions (Cl-), the concentrations are inverted
        numerator = P_Na * na_out + P_K * k_out + P_Cl * cl_in
        denominator = P_Na * na_in + P_K * k_in + P_Cl * cl_out
        
        if denominator == 0:
            denominator = 1e-10
        
        V_m = RT_over_F * np.log(numerator / denominator)
        
        return V_m

    def _transport_ion_through_channel(self, ion_idx, channel_pos, direction):
        """Transport an ion through the membrane at a channel position"""
        # Get current position
        pos = self.positions[ion_idx]
        
        # Vector from membrane center to channel
        channel_vec = channel_pos - self.membrane_center
        channel_unit = channel_vec / self.xp.linalg.norm(channel_vec)
        
        # Determine new position based on direction
        if direction == "in":
            # Outside -> Inside: place at membrane_radius - 2
            new_r = self.membrane_radius - 2.0
        else:  # direction == "out"
            # Inside -> Outside: place at membrane_radius + 2
            new_r = self.membrane_radius + 2.0
        
        # New position along the channel direction
        new_pos = self.membrane_center + channel_unit * new_r
        
        # Add small random offset perpendicular to channel direction
        perp1 = self.xp.array([channel_unit[1], -channel_unit[0], 0])
        if self.xp.linalg.norm(perp1) < 0.1:
            perp1 = self.xp.array([0, channel_unit[2], -channel_unit[1]])
        perp1 = perp1 / self.xp.linalg.norm(perp1)
        
        perp2 = self.xp.cross(channel_unit, perp1)
        
        offset = (np.random.randn() * perp1 + np.random.randn() * perp2) * 0.5
        if self.use_gpu:
            offset = self.xp.asarray(offset)
        
        self.positions[ion_idx] = new_pos + offset
        
        # Adjust velocity
        vel = self.velocities[ion_idx]
        radial_component = self.xp.dot(vel, channel_unit) * channel_unit
        tangential_component = vel - radial_component
        
        if direction == "in":
            # Active transport inward: add drift velocity
            ions_inside, ions_outside = self._count_ions_in_regions()
            ion_type = self.molecules[ion_idx].get("ion_type")
            n_inside = ions_inside.get(ion_type, 1)
            n_outside = ions_outside.get(ion_type, 1)
            
            if n_inside == 0:
                n_inside = 1
            if n_outside == 0:
                n_outside = 1
            
            q = float(self.charges[ion_idx])
            V_volts = self.membrane_potential / 1000.0
            qV_term = q * V_volts * 96.485
            kBT = self.kb * self.temperature
            
            ln_term = np.log(n_inside / n_outside)
            electro_term = qV_term / kBT
            
            v_drift_magnitude = -(self.ion_diffusion_coeff / self.membrane_thickness) * (ln_term + electro_term)
            drift_velocity = -v_drift_magnitude * channel_unit
            
            if self.use_gpu:
                drift_velocity = self.xp.asarray(drift_velocity)
            
            self.velocities[ion_idx] = 0.5 * tangential_component + drift_velocity
        else:
            # Passive transport outward
            self.velocities[ion_idx] = 0.5 * (-radial_component + tangential_component)

    def _initialize_velocities(self):
        """Initialize velocities from Maxwell-Boltzmann distribution"""
        for i in range(self.n_atoms):
            sigma_v = np.sqrt(self.kb * self.temperature / (float(self.masses[i]) * self.ke_conversion))
            vel = np.random.normal(0, sigma_v, 3)
            if self.use_gpu:
                self.velocities[i] = self.xp.asarray(vel)
            else:
                self.velocities[i] = vel

        total_mass = self.xp.sum(self.masses)
        com_velocity = self.xp.sum(self.velocities * self.masses[:, self.xp.newaxis], axis=0) / total_mass
        self.velocities -= com_velocity

    def _apply_periodic_boundary(self):
        """Apply periodic boundary conditions"""
        self.positions = self.positions % self.box_size

    def _compute_born_solvation_energy(self):
        """Compute Born solvation energy for implicit solvent"""
        if not self.implicit_solvent:
            return 0.0

        born_energy = 0.0
        epsilon_vacuum = 1.0

        for i in range(self.n_atoms):
            q_i = self.charges[i]
            if abs(q_i) > 1e-10:
                R_born = self.born_radii[i]
                born_energy += -0.5 * self.coulomb_k * q_i**2 * (1.0/self.dielectric - 1.0/epsilon_vacuum) / R_born

        return float(born_energy)

    def _compute_forces(self):
        """Compute all forces"""
        self.forces.fill(0)

        # Bonded forces
        for i, j, k_bond, r0 in self.bonds:
            r_vec = self.positions[j] - self.positions[i]
            r_vec = r_vec - self.box_size * self.xp.round(r_vec / self.box_size)
            r = self.xp.linalg.norm(r_vec)

            if r > 0:
                force_mag = -k_bond * (r - r0)
                force_vec = force_mag * r_vec / r
                self.forces[i] -= force_vec
                self.forces[j] += force_vec

        # Non-bonded forces
        bonded_pairs = set()
        for i, j, _, _ in self.bonds:
            bonded_pairs.add((min(i,j), max(i,j)))

        water_molecules = {}
        if not self.implicit_solvent:
            for i, mol in enumerate(self.molecules):
                if mol["type"] == "water" and "water_molecule" in mol:
                    water_idx = mol["water_molecule"]
                    if water_idx not in water_molecules:
                        water_molecules[water_idx] = []
                    water_molecules[water_idx].append(i)

        for i in range(self.n_atoms):
            for j in range(i+1, self.n_atoms):
                if (i, j) in bonded_pairs:
                    continue

                same_water = False
                if not self.implicit_solvent:
                    for water_atoms in water_molecules.values():
                        if i in water_atoms and j in water_atoms:
                            same_water = True
                            break
                if same_water:
                    continue

                r_vec = self.positions[j] - self.positions[i]
                r_vec = r_vec - self.box_size * self.xp.round(r_vec / self.box_size)
                r = self.xp.linalg.norm(r_vec)

                if r < 10.0 and r > 0.1:
                    force_vec = self.xp.zeros(3)

                    # Lennard-Jones
                    epsilon_ij = self.xp.sqrt(self.lj_epsilon[i] * self.lj_epsilon[j])
                    sigma_ij = 0.5 * (self.lj_sigma[i] + self.lj_sigma[j])

                    if epsilon_ij > 0:
                        sr6 = (sigma_ij / r) ** 6
                        lj_force_mag = 24 * epsilon_ij * (2 * sr6**2 - sr6) / r
                        force_vec += lj_force_mag * r_vec / r

                    # Coulomb
                    q_i = self.charges[i]
                    q_j = self.charges[j]

                    if abs(q_i) > 1e-10 and abs(q_j) > 1e-10:
                        coulomb_force_mag = (self.coulomb_k * q_i * q_j) / (self.dielectric * r**2)
                        force_vec += coulomb_force_mag * r_vec / r

                    # Dipole interactions (explicit solvent only)
                    if not self.implicit_solvent:
                        r_min = 2.0
                        r_switch = 3.0
                        switch_factor = 1.0
                        if r < r_switch:
                            if r < r_min:
                                switch_factor = 0.0
                            else:
                                x = (r - r_min) / (r_switch - r_min)
                                switch_factor = x * x * (3.0 - 2.0 * x)

                        debye_to_e_angstrom = 0.2082
                        mu_i = self.dipole_moments[i] * debye_to_e_angstrom
                        mu_j = self.dipole_moments[j] * debye_to_e_angstrom

                        # Ion-dipole
                        if abs(q_i) > 1e-10 and mu_j > 1e-10 and r > r_min:
                            p_j = mu_j * self.dipole_vectors[j]
                            r_dot_p = self.xp.dot(r_vec, p_j)
                            f_ion_dipole = 0.5 * switch_factor * self.coulomb_k * q_i * (3 * r_dot_p * r_vec / r**5 - p_j / r**3) / self.dielectric
                            force_vec += f_ion_dipole

                        if abs(q_j) > 1e-10 and mu_i > 1e-10 and r > r_min:
                            p_i = mu_i * self.dipole_vectors[i]
                            r_dot_p = self.xp.dot(r_vec, p_i)
                            f_ion_dipole = -0.5 * switch_factor * self.coulomb_k * q_j * (3 * r_dot_p * r_vec / r**5 - p_i / r**3) / self.dielectric
                            force_vec -= f_ion_dipole

                        # Dipole-dipole
                        if mu_i > 1e-10 and mu_j > 1e-10 and r > r_min:
                            p_i = mu_i * self.dipole_vectors[i]
                            p_j = mu_j * self.dipole_vectors[j]

                            pi_dot_r = self.xp.dot(p_i, r_vec)
                            pj_dot_r = self.xp.dot(p_j, r_vec)
                            pi_dot_pj = self.xp.dot(p_i, p_j)

                            f_dd = 0.2 * switch_factor * self.coulomb_k / self.dielectric * (
                                3 * pi_dot_r * pj_dot_r * r_vec / r**5
                                - pi_dot_pj * r_vec / r**3
                                - pi_dot_r * p_j / r**3
                                - pj_dot_r * p_i / r**3
                            )
                            force_vec += f_dd

                    self.forces[i] -= force_vec
                    self.forces[j] += force_vec

        # Spherical Membrane Force
        if self.has_membrane:
            r_vecs = self.positions - self.membrane_center
            r_mags = self.xp.linalg.norm(r_vecs, axis=1)[:, self.xp.newaxis]
            delta = r_mags - self.membrane_radius
            epsilon_buffer = 1e-3

            bipolar_force_n = 8
            force_mag = (bipolar_force_n * self.membrane_k) / (self.xp.power(self.xp.abs(delta), (bipolar_force_n + 1)) + epsilon_buffer)
            
            # Cap force magnitude to prevent numerical explosion
            max_force = 5000.0  # kJ/(mol*Angstrom)
            force_mag = self.xp.clip(force_mag, -max_force, max_force)
            
            self.forces += force_mag * (r_vecs / r_mags)

    def _compute_energy(self):
        """Compute kinetic and potential energy"""
        ke = 0.5 * self.xp.sum(self.masses * self.xp.sum(self.velocities**2, axis=1)) * self.ke_conversion

        pe_bond = 0
        for i, j, k_bond, r0 in self.bonds:
            r_vec = self.positions[j] - self.positions[i]
            r_vec = r_vec - self.box_size * self.xp.round(r_vec / self.box_size)
            r = self.xp.linalg.norm(r_vec)
            pe_bond += 0.5 * k_bond * (r - r0)**2

        pe_lj = 0
        pe_coulomb = 0
        pe_ion_dipole = 0
        pe_dipole_dipole = 0

        bonded_pairs = set()
        for i, j, _, _ in self.bonds:
            bonded_pairs.add((min(i,j), max(i,j)))

        water_molecules = {}
        if not self.implicit_solvent:
            for i, mol in enumerate(self.molecules):
                if mol["type"] == "water" and "water_molecule" in mol:
                    water_idx = mol["water_molecule"]
                    if water_idx not in water_molecules:
                        water_molecules[water_idx] = []
                    water_molecules[water_idx].append(i)

        for i in range(self.n_atoms):
            for j in range(i+1, self.n_atoms):
                if (i, j) in bonded_pairs:
                    continue

                same_water = False
                if not self.implicit_solvent:
                    for water_atoms in water_molecules.values():
                        if i in water_atoms and j in water_atoms:
                            same_water = True
                            break
                if same_water:
                    continue

                r_vec = self.positions[j] - self.positions[i]
                r_vec = r_vec - self.box_size * self.xp.round(r_vec / self.box_size)
                r = self.xp.linalg.norm(r_vec)

                if r < 10.0:
                    epsilon_ij = self.xp.sqrt(self.lj_epsilon[i] * self.lj_epsilon[j])
                    sigma_ij = 0.5 * (self.lj_sigma[i] + self.lj_sigma[j])

                    if epsilon_ij > 0:
                        sr6 = (sigma_ij / r) ** 6
                        pe_lj += 4 * epsilon_ij * (sr6**2 - sr6)

                    q_i = self.charges[i]
                    q_j = self.charges[j]
                    if abs(q_i) > 1e-10 and abs(q_j) > 1e-10:
                        pe_coulomb += (self.coulomb_k * q_i * q_j) / (self.dielectric * r)

                    if not self.implicit_solvent:
                        r_min = 2.0
                        r_switch = 3.0
                        switch_factor = 1.0
                        if r < r_switch:
                            if r < r_min:
                                switch_factor = 0.0
                            else:
                                x = (r - r_min) / (r_switch - r_min)
                                switch_factor = x * x * (3.0 - 2.0 * x)

                        debye_to_e_angstrom = 0.2082
                        mu_i = self.dipole_moments[i] * debye_to_e_angstrom
                        mu_j = self.dipole_moments[j] * debye_to_e_angstrom

                        if abs(q_i) > 1e-10 and mu_j > 1e-10 and r > r_min:
                            p_j = mu_j * self.dipole_vectors[j]
                            cos_theta = self.xp.dot(r_vec, p_j) / r
                            pe_ion_dipole += -0.5 * switch_factor * (self.coulomb_k * q_i * cos_theta) / (self.dielectric * r**2)

                        if abs(q_j) > 1e-10 and mu_i > 1e-10 and r > r_min:
                            p_i = mu_i * self.dipole_vectors[i]
                            cos_theta = self.xp.dot(-r_vec, p_i) / r
                            pe_ion_dipole += -0.5 * switch_factor * (self.coulomb_k * q_j * cos_theta) / (self.dielectric * r**2)

                        if mu_i > 1e-10 and mu_j > 1e-10 and r > r_min:
                            p_i = mu_i * self.dipole_vectors[i]
                            p_j = mu_j * self.dipole_vectors[j]

                            pi_dot_pj = self.xp.dot(p_i, p_j)
                            pi_dot_r = self.xp.dot(p_i, r_vec)
                            pj_dot_r = self.xp.dot(p_j, r_vec)

                            pe_dipole_dipole += 0.2 * switch_factor * self.coulomb_k / self.dielectric * (
                                pi_dot_pj / r**3 - 3 * pi_dot_r * pj_dot_r / r**5
                            )

        pe_born = self._compute_born_solvation_energy()

        pe_membrane = 0
        if self.has_membrane:
            r_vecs = self.positions - self.membrane_center
            r_mags = self.xp.linalg.norm(r_vecs, axis=1)
            delta = r_mags - self.membrane_radius
            pe_membrane = self.xp.sum(self.membrane_k / (self.xp.power(delta, 10) + 1e-3))
        
        total_pe = pe_bond + pe_lj + pe_coulomb + pe_ion_dipole + pe_dipole_dipole + pe_born + float(pe_membrane)
        return float(ke), float(total_pe), float(pe_born)

    def minimize_energy(self, max_iter=1000, tolerance=1e-4, step_size=0.001):
        """Perform steepest descent energy minimization"""
        self._initialize_simulation()

        print("\n=== Starting Energy Minimization ===")

        for step in range(max_iter):
            self._compute_forces()
            max_force = float(self.xp.max(self.xp.abs(self.forces)))

            if step % 100 == 0:
                ke, pe, pe_born = self._compute_energy()
                if self.implicit_solvent:
                    print(f"  Step {step}: PE={pe:.2f} kJ/mol (Born={pe_born:.2f}), max_force={max_force:.4f}")
                else:
                    print(f"  Step {step}: PE={pe:.2f} kJ/mol, max_force={max_force:.4f}")

            if max_force < tolerance:
                ke, pe, pe_born = self._compute_energy()
                print(f"Converged after {step} steps. Final PE: {pe:.2f} kJ/mol")
                if self.implicit_solvent:
                    print(f"  Born solvation energy: {pe_born:.2f} kJ/mol")
                break

            force_norm = float(self.xp.linalg.norm(self.forces))
            if force_norm > 0:
                step_scale = min(step_size, step_size * 10.0 / force_norm)
                self.positions += step_scale * self.forces / self.masses_sim[:, self.xp.newaxis]

            self._apply_periodic_boundary()
        else:
            ke, pe, pe_born = self._compute_energy()
            print(f"Max iterations reached. Final PE: {pe:.2f} kJ/mol")
            if self.implicit_solvent:
                print(f"  Born solvation energy: {pe_born:.2f} kJ/mol")

    def step(self):
        """Perform one Langevin dynamics step"""
        gamma_dt = self.friction * self.dt
        c1 = (1 - 0.5 * gamma_dt) / (1 + 0.5 * gamma_dt)
        c2 = self.dt / (1 + 0.5 * gamma_dt)

        if self.use_gpu:
            R1 = cp.random.normal(0, 1, (self.n_atoms, 3))
        else:
            R1 = np.random.normal(0, 1, (self.n_atoms, 3))

        sigma_noise = self.xp.zeros((self.n_atoms, 3))
        for i in range(self.n_atoms):
            sigma = np.sqrt(2 * self.friction * self.kb * self.temperature /
                          (float(self.masses[i]) * self.ke_conversion)) * np.sqrt(self.dt)
            sigma_noise[i] = sigma

        self.velocities = (c1 * self.velocities +
                          c2 * self.forces / self.masses_sim[:, self.xp.newaxis] +
                          sigma_noise * R1)

        self.positions += self.dt * self.velocities
        self._apply_periodic_boundary()

        # Update membrane potential using GHK equation
        if self.has_membrane:
            self.membrane_potential = self._calculate_ghk_potential()

        # Check ion channels
        self._check_ion_channels()

        if not self.implicit_solvent:
            for idx, mol in enumerate(self.molecules):
                if mol["type"] == "water" and "water_molecule" in mol and idx == mol["water_molecule"]:
                    h_indices = mol["bond_partners"]
                    if len(h_indices) == 2:
                        o_pos = self.positions[idx]
                        h1_pos = self.positions[h_indices[0]]
                        h2_pos = self.positions[h_indices[1]]

                        oh1 = h1_pos - o_pos
                        oh2 = h2_pos - o_pos
                        oh1 = oh1 - self.box_size * self.xp.round(oh1 / self.box_size)
                        oh2 = oh2 - self.box_size * self.xp.round(oh2 / self.box_size)

                        bisector = oh1 / self.xp.linalg.norm(oh1) + oh2 / self.xp.linalg.norm(oh2)
                        if self.xp.linalg.norm(bisector) > 1e-10:
                            self.dipole_vectors[idx] = bisector / self.xp.linalg.norm(bisector)

        self._compute_forces()

        if self.use_gpu:
            R2 = cp.random.normal(0, 1, (self.n_atoms, 3))
        else:
            R2 = np.random.normal(0, 1, (self.n_atoms, 3))

        self.velocities = (c1 * self.velocities +
                          c2 * self.forces / self.masses_sim[:, self.xp.newaxis] +
                          sigma_noise * R2)

    def run(self, n_steps=1000, save_interval=10, print_interval=100):
        """Run the simulation"""
        if not self._initialized:
            self._initialize_simulation()

        if self.xp.all(self.velocities == 0):
            self._initialize_velocities()

        self.save_pdb()
        self.open_dcd()

        print(f"\n=== Running Langevin Dynamics ===")
        print(f"γ={self.friction} ps⁻¹, T={self.temperature} K")
        if self.implicit_solvent:
            print(f"Implicit solvent model active (ε={self.dielectric})")

        for step in range(n_steps):
            self.step()

            if step % save_interval == 0:
                pos_cpu = self.positions.get() if self.use_gpu else self.positions
                self.trajectory.append(pos_cpu.copy())

                ke, pe, pe_born = self._compute_energy()
                self.kinetic_energies.append(ke)
                self.potential_energies.append(pe)
                self.solvation_energies.append(pe_born)
                
                if self.has_membrane:
                    self.membrane_potentials.append(self.membrane_potential)
                    
                    # Track ion concentrations
                    ions_inside, ions_outside = self._count_ions_in_regions()
                    self.ion_concentrations.append({
                        'inside': ions_inside.copy(),
                        'outside': ions_outside.copy()
                    })

                temp = 2 * ke / (3 * self.n_atoms * self.kb)
                self.temperatures.append(temp)
                self._write_dcd_frame(pos_cpu)

                if step % print_interval == 0:
                    if self.has_membrane:
                        # Print ion concentrations
                        print(f"\n--- Step {step} ---")
                        print(f"T={temp:.1f}K, KE={ke:.2f}, PE={pe:.2f}, Total={ke+pe:.2f}")
                        print(f"Membrane Potential: {self.membrane_potential:.2f} mV")
                        
                        print("Ion Concentrations:")
                        for ion_type in ['Na+', 'K+', 'Cl-']:
                            n_in = ions_inside.get(ion_type, 0)
                            n_out = ions_outside.get(ion_type, 0)
                            print(f"  {ion_type}: Inside={n_in}, Outside={n_out}")
                        
                        print("Channel Events:")
                        for ion_type, count in self.channel_events.items():
                            print(f"  {ion_type}: {count} transports")
                        
                        if self.implicit_solvent:
                            print(f"Born Energy: {pe_born:.2f} kJ/mol")
                    else:
                        print(f"Step {step}: T={temp:.1f}K, KE={ke:.2f}, PE={pe:.2f}, Total={ke+pe:.2f}")

        self.close_dcd()
        avg_temp = np.mean(self.temperatures[len(self.temperatures)//2:])
        print(f"\n=== Simulation Complete ===")
        print(f"Average temperature (last half): {avg_temp:.1f} K")
        if self.has_membrane:
            print(f"Final membrane potential: {self.membrane_potential:.2f} mV")
            print("\nTotal ion channel transport events:")
            for ion_type, count in self.channel_events.items():
                print(f"  {ion_type}: {count}")
        if self.implicit_solvent:
            avg_born = np.mean(self.solvation_energies[len(self.solvation_energies)//2:])
            print(f"Average Born solvation energy: {avg_born:.2f} kJ/mol")

    def save_pdb(self):
        """Save current positions to PDB file"""
        pos_cpu = self.positions.get() if self.use_gpu else self.positions
        with open(self.pdb_filename, 'w') as f:
            f.write("HEADER    Molecular Dynamics Simulation\n")
            if self.implicit_solvent:
                f.write(f"REMARK   Implicit solvent model (epsilon={self.dielectric})\n")
            if self.has_membrane:
                f.write(f"REMARK   Membrane radius: {self.membrane_radius} Angstroms\n")
                total_channels = sum(ch["n_channels"] for ch in self.channels)
                f.write(f"REMARK   Ion channels: {total_channels}\n")
            f.write("MODEL        1\n")
            for i, mol in enumerate(self.molecules):
                x, y, z = pos_cpu[i]
                elem = mol["name"][0]
                f.write(f"ATOM  {i+1:5d}  {elem}  MOL     1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem}  \n")
            f.write("ENDMDL\n")
            f.write("END\n")
        print(f"Structure saved to {self.pdb_filename}")

    def open_dcd(self):
        """Open DCD trajectory file"""
        self.dcd_file = open(self.dcd_filename, 'wb')
        self.dcd_n_frames = 0

        self.dcd_file.write(struct.pack('<i', 84))
        self.dcd_file.write(b'CORD')
        icntrl = [0] * 20
        self.dcd_file.write(struct.pack('<20i', *icntrl))
        self.dcd_file.write(struct.pack('<i', 84))

        self.dcd_file.write(struct.pack('<i', 84))
        self.dcd_file.write(struct.pack('<i', 1))
        title = b'Python MD Simulation with Langevin Dynamics'
        self.dcd_file.write(title.ljust(80, b' '))
        self.dcd_file.write(struct.pack('<i', 84))

        self.dcd_file.write(struct.pack('<i', 4))
        self.dcd_file.write(struct.pack('<i', self.n_atoms))
        self.dcd_file.write(struct.pack('<i', 4))

        print(f"DCD file '{self.dcd_filename}' opened")

    def _write_dcd_frame(self, positions):
        """Write frame to DCD"""
        if not self.dcd_file:
            return
        self.dcd_n_frames += 1
        for coord_idx in range(3):
            self.dcd_file.write(struct.pack('<i', self.n_atoms * 4))
            self.dcd_file.write(positions[:, coord_idx].astype(np.float32).tobytes())
            self.dcd_file.write(struct.pack('<i', self.n_atoms * 4))

    def close_dcd(self):
        """Close DCD file"""
        if self.dcd_file:
            self.dcd_file.close()
            print(f"DCD closed: {self.dcd_n_frames} frames written")

    def plot_energies(self):
        """Plot energy, temperature, and membrane potential evolution"""
        times = np.arange(len(self.kinetic_energies)) * self.dt * 10
        total_energies = np.array(self.kinetic_energies) + np.array(self.potential_energies)

        if self.has_membrane and self.implicit_solvent:
            fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(16, 16))
        elif self.has_membrane:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        else:
            fig, ((ax1, ax2)) = plt.subplots(1, 2, figsize=(16, 6))

        # Energy plot
        ax1.plot(times, self.kinetic_energies, label='Kinetic', alpha=0.7)
        ax1.plot(times, self.potential_energies, label='Potential', alpha=0.7)
        ax1.plot(times, total_energies, label='Total', linewidth=2, alpha=0.7)
        ax1.set_xlabel('Time (ps)')
        ax1.set_ylabel('Energy (kJ/mol)')
        ax1.set_title('Energy Evolution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Temperature plot
        ax2.plot(times, self.temperatures, label='Temperature', color='red', alpha=0.7)
        ax2.axhline(y=self.temperature, color='k', linestyle='--', label=f'Target: {self.temperature}K')
        ax2.set_xlabel('Time (ps)')
        ax2.set_ylabel('Temperature (K)')
        ax2.set_title('Temperature Evolution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Membrane potential plot
        if self.has_membrane:
            ax3.plot(times, self.membrane_potentials, label='Membrane Potential', color='purple', alpha=0.7, linewidth=2)
            ax3.axhline(y=self.membrane_potential_initial, color='k', linestyle='--', 
                       label=f'Initial: {self.membrane_potential_initial:.1f} mV')
            ax3.set_xlabel('Time (ps)')
            ax3.set_ylabel('Potential (mV)')
            ax3.set_title('Membrane Potential (GHK) Evolution')
            ax3.legend()
            ax3.grid(True, alpha=0.3)

            # Ion concentration plots
            ion_types = ['Na+', 'K+', 'Cl-']
            colors = {'Na+': 'purple', 'K+': 'orange', 'Cl-': 'green'}
            
            inside_data = {ion: [] for ion in ion_types}
            outside_data = {ion: [] for ion in ion_types}
            
            for conc in self.ion_concentrations:
                for ion in ion_types:
                    inside_data[ion].append(conc['inside'].get(ion, 0))
                    outside_data[ion].append(conc['outside'].get(ion, 0))
            
            for ion in ion_types:
                if any(inside_data[ion]) or any(outside_data[ion]):
                    ax4.plot(times, inside_data[ion], label=f'{ion} inside', 
                            color=colors[ion], linestyle='-', linewidth=2, alpha=0.7)
                    ax4.plot(times, outside_data[ion], label=f'{ion} outside', 
                            color=colors[ion], linestyle='--', linewidth=2, alpha=0.7)
            
            ax4.set_xlabel('Time (ps)')
            ax4.set_ylabel('Ion Count')
            ax4.set_title('Ion Concentrations (Inside vs Outside)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        # Solvation energy plot (if implicit solvent)
        if self.has_membrane and self.implicit_solvent:
            ax5.plot(times, self.solvation_energies, label='Born Solvation Energy', color='blue', alpha=0.7)
            ax5.set_xlabel('Time (ps)')
            ax5.set_ylabel('Solvation Energy (kJ/mol)')
            ax5.set_title('Born Solvation Energy Evolution')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            
            # Channel events summary
            ax6.axis('off')
            summary_text = "Channel Transport Events:\n\n"
            for ion_type, count in self.channel_events.items():
                summary_text += f"{ion_type}: {count} transports\n"
            ax6.text(0.1, 0.5, summary_text, fontsize=14, verticalalignment='center',
                    family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.show()

    def visualize(self):
        """Create 3D animation of trajectory"""
        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(111, projection='3d')

        # Get all channel positions for visualization
        all_channel_positions = []
        channel_colors = []
        channel_labels = []
        color_map = {'Na+': 'purple', 'K+': 'orange', 'Cl-': 'green'}
        
        if self.has_membrane:
            for channel_info in self.channels:
                channel_pos_cpu = channel_info["positions"].get() if self.use_gpu else channel_info["positions"]
                n_channels = len(channel_pos_cpu)
                all_channel_positions.extend(channel_pos_cpu)
                channel_colors.extend([color_map.get(channel_info["type"], 'yellow')] * n_channels)
                if not channel_labels:
                    channel_labels.append(f'{channel_info["type"]} channels ({n_channels})')

        def update(frame):
            ax.clear()
            pos = self.trajectory[frame]

            colors = []
            sizes = []
            for mol in self.molecules:
                if mol["name"] == "Nitrogen":
                    colors.append('blue')
                    sizes.append(100)
                elif mol["name"] == "Hydrogen":
                    colors.append('lightgray')
                    sizes.append(50)
                elif mol["name"] == "Oxygen":
                    if mol["type"] == "water":
                        colors.append('red')
                        sizes.append(80)
                    else:
                        colors.append('darkred')
                        sizes.append(100)
                elif mol["name"] == "Sodium":
                    colors.append('purple')
                    sizes.append(120)
                elif mol["name"] == "Potassium":
                    colors.append('orange')
                    sizes.append(130)
                elif mol["name"] == "Chloride":
                    colors.append('green')
                    sizes.append(140)
                else:
                    colors.append('gray')
                    sizes.append(80)

            ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=colors, s=sizes, alpha=0.6)

            for i, j, _, _ in self.bonds:
                ax.plot([pos[i, 0], pos[j, 0]],
                       [pos[i, 1], pos[j, 1]],
                       [pos[i, 2], pos[j, 2]], 'k-', linewidth=2)

            # Draw ion channels
            if all_channel_positions:
                channel_array = np.array(all_channel_positions)
                for channel_info in self.channels:
                    channel_pos_cpu = channel_info["positions"].get() if self.use_gpu else channel_info["positions"]
                    color = color_map.get(channel_info["type"], 'yellow')
                    ax.scatter(channel_pos_cpu[:, 0], channel_pos_cpu[:, 1], channel_pos_cpu[:, 2],
                              c=color, s=200, marker='*', alpha=0.9, edgecolors='black', linewidth=2,
                              label=f'{channel_info["type"]} channels ({len(channel_pos_cpu)})')

            ax.set_xlim(0, self.box_size)
            ax.set_ylim(0, self.box_size)
            ax.set_zlim(0, self.box_size)
            ax.set_xlabel('X (Å)')
            ax.set_ylabel('Y (Å)')
            ax.set_zlabel('Z (Å)')

            title_str = f'MD Simulation - Frame {frame}'
            if self.implicit_solvent:
                title_str += f' (Implicit Solvent, ε={self.dielectric})'
            if self.has_membrane:
                title_str += f'\nV_m = {self.membrane_potentials[min(frame, len(self.membrane_potentials)-1)]:.1f} mV'
            ax.set_title(title_str)
            ax.legend(loc='upper left', fontsize=8)

        anim = FuncAnimation(fig, update, frames=len(self.trajectory), interval=50)
        plt.show()

'''
# Example usage
if __name__ == "__main__":
    print("=" * 70)
    print("Modular Molecular Dynamics Simulation with Ion Channels")
    print("=" * 70)

    # Create simulation with desired parameters
    sim = MDSimulation(
        box_size=55.0,
        timestep=0.0005,
        temperature=300.0,
        friction=10.0,
        use_gpu=True,
        implicit_solvent=True
    )

    # Add a spherical membrane
    sim.add_membrane(
        radius=15.0,
        location=None,  # Uses box center by default
        force_constant=500.0
    )

    # Add ion channels for different ion types
    # Na+ channels: pump OUT (active), allow passive diffusion in
    sim.add_channel(
        channel_type="Na+",
        channel_density=0.01,
        channel_radius=2.0,
        channel_permeability=0.3,
        active_transport=True,
        pump_direction="out"
    )

    # K+ channels: pump IN (active), allow passive diffusion out
    sim.add_channel(
        channel_type="K+",
        channel_density=0.008,
        channel_radius=1.8,
        channel_permeability=0.4,
        active_transport=True,
        pump_direction="in"
    )

    # Cl- channels: pump OUT (active), allow passive diffusion in
    sim.add_channel(
        channel_type="Cl-",
        channel_density=0.005,
        channel_radius=2.2,
        channel_permeability=0.2,
        active_transport=True,
        pump_direction="out"
    )

    # Set random seed for reproducibility
    np.random.seed(42)

    print("\n=== Building System ===")

    # Add Na+ ions
    print("Adding Na+ ions...")
    for i in range(40):
        # Outside membrane
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        distance = np.random.uniform(16, 24)
        pos = sim.box_size/2 + direction * distance
        sim.add_molecule("Na+", position=pos)

    for i in range(60):
        # Inside membrane
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        distance = np.random.uniform(2, 14)
        pos = sim.box_size/2 + direction * distance
        sim.add_molecule("Na+", position=pos)

    # Add K+ ions
    print("Adding K+ ions...")
    for i in range(60):
        # Outside membrane
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        distance = np.random.uniform(16, 24)
        pos = sim.box_size/2 + direction * distance
        sim.add_molecule("K+", position=pos)

    for i in range(40):
        # Inside membrane
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        distance = np.random.uniform(2, 14)
        pos = sim.box_size/2 + direction * distance
        sim.add_molecule("K+", position=pos)

    # Add Cl- ions
    print("Adding Cl- ions...")
    for i in range(50):
        # Outside membrane
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        distance = np.random.uniform(16, 24)
        pos = sim.box_size/2 + direction * distance
        sim.add_molecule("Cl-", position=pos)

    for i in range(50):
        # Inside membrane
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        distance = np.random.uniform(2, 14)
        pos = sim.box_size/2 + direction * distance
        sim.add_molecule("Cl-", position=pos)

    print(f"\nSystem composition:")
    print(f"  Na+ ions: {sum(1 for m in sim.molecules if m.get('ion_type') == 'Na+')}")
    print(f"  K+ ions: {sum(1 for m in sim.molecules if m.get('ion_type') == 'K+')}")
    print(f"  Cl- ions: {sum(1 for m in sim.molecules if m.get('ion_type') == 'Cl-')}")

    # Minimize energy
    sim.minimize_energy(max_iter=2000, tolerance=0.1)

    # Run simulation
    sim.run(n_steps=10000, save_interval=10, print_interval=100)

    # Plot results
    sim.plot_energies()
    sim.visualize()
'''
