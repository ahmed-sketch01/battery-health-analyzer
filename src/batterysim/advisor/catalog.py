"""Vehicle presets and plain-language option lists for the input wizard.

Pack sizes are approximate usable capacities from manufacturer/press figures, rounded, and are only
pre-filled defaults: users can and should overwrite them with their exact value.
"""

VEHICLE_CATALOG: dict[str, float] = {
    "Tesla Model 3": 75.0,
    "Tesla Model Y": 75.0,
    "Nissan Leaf (40 kWh)": 39.0,
    "Nissan Leaf e+ (62 kWh)": 59.0,
    "Hyundai Kona Electric (64 kWh)": 64.0,
    "Kia EV6 (77 kWh)": 77.4,
    "Volkswagen ID.3 (58 kWh)": 58.0,
    "Volkswagen ID.4 (77 kWh)": 77.0,
    "Renault Zoe (52 kWh)": 52.0,
    "Chevrolet Bolt EV": 65.0,
    "BMW i3 (42 kWh)": 37.9,
    "Other / not listed": 60.0,
}

CHARGING_HABITS: dict[str, float] = {  # label -> share of energy from DC fast charging
    "Mostly home charging": 0.05,
    "Home and occasional fast charging": 0.2,
    "Mix of home and fast charging": 0.4,
    "Mostly fast charging": 0.75,
}

CHARGE_LIMITS: dict[str, tuple[float, float]] = {
    "Usually charge to about 80%": (0.2, 0.8),
    "Usually charge to about 90%": (0.15, 0.9),
    "Usually charge to 100%": (0.1, 1.0),
    "I don't know": (0.15, 0.9),
}

CLIMATES: dict[str, str] = {
    "Cold (long winters)": "cold",
    "Temperate": "temperate",
    "Hot (long hot summers)": "hot",
}
