"""Vehicle presets and plain-language option lists (French) for the input wizard.

Pack sizes are approximate usable capacities from manufacturer/press figures, rounded, and are only
pre-filled defaults: users can and should overwrite them with their exact value.
"""

VEHICLE_CATALOG: dict[str, float] = {
    "Tesla Model 3": 75.0,
    "Tesla Model Y": 75.0,
    "Renault Zoe (52 kWh)": 52.0,
    "Renault Mégane E-Tech (60 kWh)": 60.0,
    "Peugeot e-208 (50 kWh)": 46.0,
    "Nissan Leaf (40 kWh)": 39.0,
    "Nissan Leaf e+ (62 kWh)": 59.0,
    "Hyundai Kona Electric (64 kWh)": 64.0,
    "Kia EV6 (77 kWh)": 77.4,
    "Volkswagen ID.3 (58 kWh)": 58.0,
    "Volkswagen ID.4 (77 kWh)": 77.0,
    "Chevrolet Bolt EV": 65.0,
    "BMW i3 (42 kWh)": 37.9,
    "Autre / non listé": 60.0,
}

CHARGING_HABITS: dict[str, float] = {  # label -> share of energy from DC fast charging
    "Surtout à domicile": 0.05,
    "Domicile + recharge rapide occasionnelle": 0.2,
    "Mélange domicile / recharge rapide": 0.4,
    "Surtout en recharge rapide": 0.75,
}

CHARGE_LIMITS: dict[str, tuple[float, float]] = {
    "Je charge en général à 80 %": (0.2, 0.8),
    "Je charge en général à 90 %": (0.15, 0.9),
    "Je charge en général à 100 %": (0.1, 1.0),
    "Je ne sais pas": (0.15, 0.9),
}

CLIMATES: dict[str, str] = {
    "Froid (longs hivers)": "cold",
    "Tempéré": "temperate",
    "Chaud (longs étés chauds)": "hot",
}
