import json
import os
from typing import Dict, Optional, Tuple

# Maps common user-facing circuit names/aliases to (circuits_db key, stints.csv Race name, official total laps)
CIRCUIT_ALIASES: Dict[str, Tuple[str, str, int]] = {
    "bahrain": ("bahrain", "Bahrain Grand Prix", 57),
    "sakhir": ("bahrain", "Bahrain Grand Prix", 57),
    "bahrain grand prix": ("bahrain", "Bahrain Grand Prix", 57),
    "saudi arabia": ("jeddah", "Saudi Arabian Grand Prix", 50),
    "jeddah": ("jeddah", "Saudi Arabian Grand Prix", 50),
    "saudi arabian grand prix": ("jeddah", "Saudi Arabian Grand Prix", 50),
    "australia": ("melbourne", "Australian Grand Prix", 58),
    "melbourne": ("melbourne", "Australian Grand Prix", 58),
    "albert park": ("melbourne", "Australian Grand Prix", 58),
    "australian grand prix": ("melbourne", "Australian Grand Prix", 58),
    "imola": ("imola", "Emilia Romagna Grand Prix", 63),
    "emilia romagna": ("imola", "Emilia Romagna Grand Prix", 63),
    "emilia romagna grand prix": ("imola", "Emilia Romagna Grand Prix", 63),
    "miami": ("miami", "Miami Grand Prix", 57),
    "miami grand prix": ("miami", "Miami Grand Prix", 57),
    "spain": ("barcelona", "Spanish Grand Prix", 66),
    "barcelona": ("barcelona", "Spanish Grand Prix", 66),
    "catalunya": ("barcelona", "Spanish Grand Prix", 66),
    "spanish grand prix": ("barcelona", "Spanish Grand Prix", 66),
    "monaco": ("monaco", "Monaco Grand Prix", 78),
    "monte carlo": ("monaco", "Monaco Grand Prix", 78),
    "monaco grand prix": ("monaco", "Monaco Grand Prix", 78),
    "azerbaijan": ("baku", "Azerbaijan Grand Prix", 51),
    "baku": ("baku", "Azerbaijan Grand Prix", 51),
    "azerbaijan grand prix": ("baku", "Azerbaijan Grand Prix", 51),
    "canada": ("montreal", "Canadian Grand Prix", 70),
    "montreal": ("montreal", "Canadian Grand Prix", 70),
    "canadian grand prix": ("montreal", "Canadian Grand Prix", 70),
    "silverstone": ("silverstone", "British Grand Prix", 52),
    "britain": ("silverstone", "British Grand Prix", 52),
    "great britain": ("silverstone", "British Grand Prix", 52),
    "british grand prix": ("silverstone", "British Grand Prix", 52),
    "austria": ("spielberg", "Austrian Grand Prix", 71),
    "spielberg": ("spielberg", "Austrian Grand Prix", 71),
    "red bull ring": ("spielberg", "Austrian Grand Prix", 71),
    "austrian grand prix": ("spielberg", "Austrian Grand Prix", 71),
    "france": ("paul ricard", "French Grand Prix", 53),
    "paul ricard": ("paul ricard", "French Grand Prix", 53),
    "french grand prix": ("paul ricard", "French Grand Prix", 53),
    "hungary": ("hungaroring", "Hungarian Grand Prix", 70),
    "hungaroring": ("hungaroring", "Hungarian Grand Prix", 70),
    "budapest": ("hungaroring", "Hungarian Grand Prix", 70),
    "hungarian grand prix": ("hungaroring", "Hungarian Grand Prix", 70),
    "belgium": ("spa", "Belgian Grand Prix", 44),
    "spa": ("spa", "Belgian Grand Prix", 44),
    "spa-francorchamps": ("spa", "Belgian Grand Prix", 44),
    "belgian grand prix": ("spa", "Belgian Grand Prix", 44),
    "netherlands": ("zandvoort", "Dutch Grand Prix", 72),
    "zandvoort": ("zandvoort", "Dutch Grand Prix", 72),
    "dutch grand prix": ("zandvoort", "Dutch Grand Prix", 72),
    "monza": ("monza", "Italian Grand Prix", 53),
    "italy": ("monza", "Italian Grand Prix", 53),
    "italian grand prix": ("monza", "Italian Grand Prix", 53),
    "singapore": ("singapore", "Singapore Grand Prix", 62),
    "marina bay": ("singapore", "Singapore Grand Prix", 62),
    "singapore grand prix": ("singapore", "Singapore Grand Prix", 62),
    "japan": ("suzuka", "Japanese Grand Prix", 53),
    "suzuka": ("suzuka", "Japanese Grand Prix", 53),
    "japanese grand prix": ("suzuka", "Japanese Grand Prix", 53),
    "qatar": ("lusail", "Qatar Grand Prix", 57),
    "lusail": ("lusail", "Qatar Grand Prix", 57),
    "qatar grand prix": ("lusail", "Qatar Grand Prix", 57),
    "austin": ("cota", "United States Grand Prix", 56),
    "cota": ("cota", "United States Grand Prix", 56),
    "usa": ("cota", "United States Grand Prix", 56),
    "united states grand prix": ("cota", "United States Grand Prix", 56),
    "mexico": ("mexico city", "Mexico City Grand Prix", 71),
    "mexico city": ("mexico city", "Mexico City Grand Prix", 71),
    "mexico city grand prix": ("mexico city", "Mexico City Grand Prix", 71),
    "brazil": ("interlagos", "São Paulo Grand Prix", 71),
    "interlagos": ("interlagos", "São Paulo Grand Prix", 71),
    "sao paulo": ("interlagos", "São Paulo Grand Prix", 71),
    "são paulo": ("interlagos", "São Paulo Grand Prix", 71),
    "são paulo grand prix": ("interlagos", "São Paulo Grand Prix", 71),
    "las vegas": ("las vegas", "Las Vegas Grand Prix", 50),
    "las vegas grand prix": ("las vegas", "Las Vegas Grand Prix", 50),
    "abu dhabi": ("yas marina", "Abu Dhabi Grand Prix", 58),
    "yas marina": ("yas marina", "Abu Dhabi Grand Prix", 58),
    "abu dhabi grand prix": ("yas marina", "Abu Dhabi Grand Prix", 58),
}

RACE_TO_KEY: Dict[str, str] = {race: key for key, race, _ in CIRCUIT_ALIASES.values()}


def resolve_circuit(circuit_name: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """
    Normalizes a user-provided circuit or Grand Prix name.
    Returns (circuit_db_key, historical_race_name, typical_total_laps).
    """
    if not circuit_name:
        return None, None, None

    cleaned = circuit_name.strip().lower()
    if cleaned in CIRCUIT_ALIASES:
        return CIRCUIT_ALIASES[cleaned]

    # Substring fallback for inputs like "Bahrain GP" or "at Silverstone"
    for alias, resolved in CIRCUIT_ALIASES.items():
        if alias in cleaned or cleaned in alias:
            return resolved

    return cleaned, None, None


def load_circuit_metadata(circuit_name: Optional[str], db_path: str = "data/circuits_db.json") -> Optional[dict]:
    """Loads circuit metadata from circuits_db.json using normalized circuit keys."""
    if not circuit_name or not os.path.exists(db_path):
        return None

    key, _, _ = resolve_circuit(circuit_name)
    try:
        with open(db_path, "r", encoding="utf-8") as f:
            db = json.load(f)
        if key and key in db:
            return db[key]
        cleaned = circuit_name.strip().lower()
        if cleaned in db:
            return db[cleaned]
    except (OSError, json.JSONDecodeError):
        return None
    return None

