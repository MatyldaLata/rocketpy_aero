

## Instalacja

Sprawdzenie, że działa (w tym folderze):

    python przyklad.py

## Sposób 1: rakieta zbudowana w RocketPy

```python
from rocketpy_aero import apply_aero

# rocket = Rocket(...), potem add_motor, add_nose, add_..._fins, add_tail
apply_aero(rocket, fin_thickness=0.004)
# dopiero teraz Flight(rocket, ...)
```


W `Rocket(...)` wpisz `power_off_drag=0, power_on_drag=0`; zostaną podmienione.

| Argument | Domyślnie | Znaczenie |
|---|---|---|
| `fin_thickness` | wymagany | grubość lotek [m]; przy kilku kompletach lista od nosa |
| `cross_section` | `"rounded"` | profil lotek: `"square"`, `"rounded"`, `"airfoil"` |
| `finish` | `"normal"` | powierzchnia: `"rough"`, `"unfinished"`, `"normal"`, `"smooth"`, `"optimum"` |
| `length` | zgadywana | długość kadłuba od czubka nosa [m]; najlepiej podaj |
| `nozzle_radius` | z silnika | promień wylotu dyszy [m]; zmniejsza opór denny przy pracującym silniku (`0` wyłącza) |
| `button_size` | `(0.011, 0.008, 0.011, 0.004)` | prowadnice: średnica zewn., wewn., wysokość, wysokość przewężenia [m] |
| `lift` | `True` | siłę nośną i środek parcia też licz wzorami OpenRocket (`False`: zostaje model RocketPy) |
| `or_version` | `"26.11"` | wersja OpenRocket, której wzory naśladować (`"24.12"` lub `"26.11"`) |

## Sposób 2: plik .ork z OpenRocket

Dodatkowo potrzebne:

- JDK 17 lub nowszy ,
- plik `.jar` OpenRocket.

```python
apply_aero(rocket, ork="rakieta.ork", jar=r"C:\ścieżka\do\OpenRocket.jar")
```

Sama tabela Cd z terminala (zapisuje też `rakieta_cd.csv`):

    python rocketpy_aero.py rakieta.ork "C:\ścieżka\do\OpenRocket.jar"

Ważne:

- z `.ork` brana jest **tylko aerodynamika**; masę i silnik definiujesz w RocketPy (potrzebny też `add_nose`),
- `rocket.radius` powinien zgadzać się ze średnicą z `.ork`,
- ręczne nadpisania Cd w pliku są pomijane (`keep_overrides=True`, żeby je zachować),
- argumentów geometrii (`fin_thickness` itd.) wtedy nie podajesz.

## Jak to zostało sprawdzone

- Sposób 1 w trybie `"24.12"` kontra OpenRocket 24.12: 80 losowych rakiet,
  Ma 0.1-2.0, największa różnica Cd 0,16%.
- Sposób 2: przykłady OpenRocket i pliki zespołu (24 pliki) z `.jar` 24.12.
- Tryb `"26.11"` (domyślny): sprawdzony na węższym zestawie (rakieta zespołu,
  porównanie z wynikami z OpenRocket 26.11). Sposób 2 nie był uruchamiany z `.jar` 26.11.

## Siła nośna i środek parcia

Domyślnie (`lift=True`) `apply_aero` podmienia także powierzchnie nośne:

- sposób 1: wzory OpenRocket **24.12** (Barrowman, siła nośna kadłuba, lotki zależne od Macha).
  Nowsza interferencja lotki-kadłub z 26.11 nie jest przeniesiona.
  Zgodność z 24.12 na 80 losowych rakietach: typowo poniżej 0,001 cm,
  największa różnica ok. 1,2 cm środka parcia i 2% siły nośnej w okolicy Ma 1,2.
- sposób 2 (`.ork`): wartości prosto z wersji OpenRocket, której `.jar` podasz.





