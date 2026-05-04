import re

PREDEFINED_MAPPINGS = {
    "copy that": "Understood.",
    "roger that": "Understood.",
    "motivate me": "ITS....HAMMER TIME!",
    "is that real sweat": "yes... its real sweat. Im a High Performance athlete. Athletes sweat. SWEAT BABY... KI KI KI RRAAHH... SWEAT SWEAT!... WOO WOO."
}

def check_predefined_responses(user_query: str) -> str | None:
    """
    Normalizes the user query and checks against a deterministic mapping.
    Returns the mapped response if a match is found, otherwise None.
    """
    # Normalize: lowercase, strip whitespace, and remove common trailing punctuation
    normalized = user_query.lower().strip()
    # Remove trailing punctuation (?.!)
    normalized = re.sub(r'[?.!]+$', '', normalized).strip()
    
    if normalized in PREDEFINED_MAPPINGS:
        return PREDEFINED_MAPPINGS[normalized]
        
    return None
