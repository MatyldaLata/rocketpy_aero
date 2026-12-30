
import warnings

from rocketpy import GenericMotor, Rocket

from rocketpy_aero import apply_aero

warnings.simplefilter("ignore")


def rocket(extra=0.0, motor=False):
    r = Rocket(radius=0.09, mass=25, inertia=(12, 12, 0.1), center_of_mass_without_motor=1.5,
               power_off_drag=0, power_on_drag=0)
    if motor:
        r.add_motor(GenericMotor(thrust_source=2000, burn_time=5, chamber_radius=0.06,
                                 chamber_height=0.6, chamber_position=0.3, propellant_initial_mass=5,
                                 nozzle_radius=0.036), position=0)
    r.add_nose(length=0.6, kind="vonkarman", position=3.0 + extra)
    r.add_trapezoidal_fins(n=4, root_chord=0.3, tip_chord=0.15, span=0.12,
                           sweep_length=0.1, position=0.35)
    return r


def expect_error(**kwargs):
    try:
        apply_aero(rocket(), fin_thickness=kwargs.pop("fin_thickness", 0.004), **kwargs)
    except ValueError:
        return
    raise AssertionError(f"brak błędu dla {kwargs}")


short, long = rocket(), rocket(extra=0.5)
apply_aero(short, fin_thickness=0.004)
apply_aero(long, fin_thickness=0.004)
assert 0.2 < short.power_off_drag(0.6) < 1.0
assert long.power_off_drag(0.6) > short.power_off_drag(0.6), "dłuższa rakieta, większy opór"

powered = rocket(motor=True)
apply_aero(powered, fin_thickness=0.004)
assert powered.power_on_drag(0.6) < powered.power_off_drag(0.6), "dysza zmniejsza opór denny"

expect_error(fin_thickness=-0.001)
expect_error(fin_thickness=4)
expect_error(length=1.0)
expect_error(nozzle_radius=0.5)
print("OK: wszystkie testy przeszły")


old = rocket(motor=True)
apply_aero(old, fin_thickness=0.004, length=3.0, lift=False)
new = rocket(motor=True)
apply_aero(new, fin_thickness=0.004, length=3.0)
assert abs(float(new.static_margin(0)) - float(old.static_margin(0))) < 0.5, "podobna stateczność"
apply_aero(new, fin_thickness=0.004, length=3.0) 
assert len(new.aerodynamic_surfaces) == 3
print("OK: siła nośna i środek parcia")
