
from rocketpy import GenericMotor, Rocket

from rocketpy_aero import apply_aero

rocket = Rocket(
    radius=0.09, mass=25, inertia=(12, 12, 0.1), center_of_mass_without_motor=1.5,
    power_off_drag=0, power_on_drag=0, 
    coordinate_system_orientation="tail_to_nose",
)
rocket.add_motor(GenericMotor(thrust_source=2000, burn_time=5, chamber_radius=0.06,
                              chamber_height=0.6, chamber_position=0.3,
                              propellant_initial_mass=5, nozzle_radius=0.036,
                              dry_mass=3, dry_inertia=(1, 1, 0.01)), position=0)
rocket.add_nose(length=0.6, kind="vonkarman", position=3.0)
rocket.add_trapezoidal_fins(n=4, root_chord=0.3, tip_chord=0.15, span=0.12,
                            sweep_length=0.1, position=0.35)

aero = apply_aero(rocket, fin_thickness=0.004, length=3.0)

print(f"długość kadłuba: {aero.body_length:.2f} m")
print("Ma    Cd")
for mach in (0.3, 0.6, 0.9, 1.2, 1.5, 2.0):
    print(f"{mach:<5} {aero.cd(mach):.3f}")
