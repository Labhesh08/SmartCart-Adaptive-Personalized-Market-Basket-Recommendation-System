"""
Transparent Category Inference Module for Online Retail Products.

Note: The UCI Online Retail dataset does not contain an official product category.
This module uses a rule-based/keyword extraction method on product descriptions.
All categories generated here have category_source = 'description_keyword'.
If a category cannot be confidently matched, category = 'Unknown'.
"""

import re
from typing import Tuple

KEYWORD_CATEGORY_MAP = [
    (r'\b(BAG|LUNCH BAG|JUMBO BAG|SHOPPER|TOTE|BACKPACK|HANDBAG|PURSE)\b', 'Bags'),
    (r'\b(CAKE|BAKING|PASTRY|CUTTER|TIN|BAKEWARE|CUPCAKE|CAKE STAND)\b', 'Cake & Baking'),
    (r'\b(MUG|TEACUP|TEA|BOTTLE|GLASS|PLATE|BOWL|SPOON|FORK|KITCHEN|PANTRY|JUG|COFFEE|COASTER|CUTLERY)\b', 'Kitchen & Dining'),
    (r'\b(LIGHT|CANDLE|LANTERN|HOLDER|T-LIGHT|LAMP|LIGHTING|NIGHTLIGHT)\b', 'Lighting & Candles'),
    (r'\b(BOX|STORAGE|BASKET|CHEST|ORGANISER|DRAWER|TIN BOX|TRUNKS)\b', 'Storage'),
    (r'\b(HEART|SIGN|HANGING|SLATE|DECORATION|CLOCK|MIRROR|FRAME|WOODEN|HOME|VINTAGE|WALL|GARLAND|BUNTING)\b', 'Home Decor'),
    (r'\b(NECKLACE|BRACELET|RING|EARRING|JEWEL|JEWELLERY|TRINKET)\b', 'Jewelry & Accessories'),
    (r'\b(CARD|PAPER|PENCIL|NOTEBOOK|WRAP|TAG|STICKER|STATIONERY|PEN|JOURNAL|ENVELOPE)\b', 'Stationery & Cards'),
    (r'\b(CHRISTMAS|XMAS|BAUBLE|TREE|ADVENT|SANTA|EASTER|HALLOWEEN|SEASONAL)\b', 'Christmas & Seasonal'),
    (r'\b(TOY|GAME|DOLL|PUZZLE|CRAFT|KIDS|CHILDREN)\b', 'Toys & Crafts'),
    (r'\b(SOAP|BATH|BOTTLE|TOWEL|MIRROR|SHOWER|LAVENDER)\b', 'Bath & Beauty'),
]

def infer_category(description: str) -> Tuple[str, str]:
    """
    Infer transparent category from product description.
    
    Args:
        description (str): Product description string.
        
    Returns:
        Tuple[str, str]: (inferred_category, category_source)
    """
    if not isinstance(description, str) or not description.strip():
        return ("Unknown", "description_keyword")
    
    desc_upper = description.upper()
    for regex_pattern, cat in KEYWORD_CATEGORY_MAP:
        if re.search(regex_pattern, desc_upper):
            return (cat, "description_keyword")
            
    return ("Unknown", "description_keyword")
