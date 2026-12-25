"""
Generates rich, high-quality, realistic sample retail datasets for testing
Market Basket Analysis and the Adaptive Recommendation System.
Stores datasets into 'datasets/' and 'data/datasets/'.
"""

import os
import shutil
import pandas as pd
from pathlib import Path

def generate_datasets():
    # 1. Electronics Store Dataset
    electronics_data = [
        # Gaming Desk Bundle: Mouse + Keyboard + Mousepad
        ("TX1001", "E101", "Wireless Ergonomic Mouse", 2, 24.99, 901, "2024-02-01 10:15:00", "North America"),
        ("TX1001", "E102", "Mechanical Gaming Keyboard", 1, 79.99, 901, "2024-02-01 10:15:00", "North America"),
        ("TX1001", "E103", "RGB Gaming Mousepad", 1, 14.99, 901, "2024-02-01 10:15:00", "North America"),
        ("TX1002", "E101", "Wireless Ergonomic Mouse", 1, 24.99, 902, "2024-02-02 11:30:00", "Europe"),
        ("TX1002", "E103", "RGB Gaming Mousepad", 2, 14.99, 902, "2024-02-02 11:30:00", "Europe"),
        # Audio Bundle: Headphones + Stand + Adapter
        ("TX1003", "E104", "Noise Cancelling Headphones", 1, 129.99, 903, "2024-02-03 14:00:00", "North America"),
        ("TX1003", "E105", "Headphone Desktop Stand", 1, 19.99, 903, "2024-02-03 14:00:00", "North America"),
        ("TX1003", "E106", "Audio Jack Adapter Cable", 2, 8.99, 903, "2024-02-03 14:00:00", "North America"),
        ("TX1004", "E101", "Wireless Ergonomic Mouse", 1, 24.99, 904, "2024-02-04 09:45:00", "Asia"),
        ("TX1004", "E102", "Mechanical Gaming Keyboard", 1, 79.99, 904, "2024-02-04 09:45:00", "Asia"),
        ("TX1005", "E104", "Noise Cancelling Headphones", 1, 129.99, 905, "2024-02-05 16:20:00", "Europe"),
        ("TX1005", "E105", "Headphone Desktop Stand", 1, 19.99, 905, "2024-02-05 16:20:00", "Europe"),
        # Connectivity Bundle: Hub + Cable
        ("TX1006", "E107", "USB-C Multiport Docking Hub", 1, 45.00, 906, "2024-02-06 12:10:00", "North America"),
        ("TX1006", "E108", "Braided 100W USB-C Cable", 2, 12.50, 906, "2024-02-06 12:10:00", "North America"),
        ("TX1006", "E101", "Wireless Ergonomic Mouse", 1, 24.99, 906, "2024-02-06 12:10:00", "North America"),
        ("TX1007", "E107", "USB-C Multiport Docking Hub", 1, 45.00, 901, "2024-02-07 15:30:00", "North America"),
        ("TX1007", "E108", "Braided 100W USB-C Cable", 1, 12.50, 901, "2024-02-07 15:30:00", "North America"),
        ("TX1008", "E102", "Mechanical Gaming Keyboard", 1, 79.99, 907, "2024-02-08 17:00:00", "Europe"),
        ("TX1008", "E103", "RGB Gaming Mousepad", 1, 14.99, 907, "2024-02-08 17:00:00", "Europe"),
        ("TX1009", "E104", "Noise Cancelling Headphones", 1, 129.99, 901, "2024-02-09 11:15:00", "North America"),
        ("TX1009", "E105", "Headphone Desktop Stand", 1, 19.99, 901, "2024-02-09 11:15:00", "North America"),
        ("TX1010", "E101", "Wireless Ergonomic Mouse", 1, 24.99, 908, "2024-02-10 13:40:00", "Asia"),
        ("TX1010", "E102", "Mechanical Gaming Keyboard", 1, 79.99, 908, "2024-02-10 13:40:00", "Asia"),
        ("TX1010", "E103", "RGB Gaming Mousepad", 1, 14.99, 908, "2024-02-10 13:40:00", "Asia"),
        # Streaming Bundle: Webcam + Tripod + Hub
        ("TX1011", "E109", "4K Ultra-HD Webcam", 1, 69.99, 909, "2024-02-11 10:00:00", "North America"),
        ("TX1011", "E110", "Adjustable Webcam Tripod", 1, 15.99, 909, "2024-02-11 10:00:00", "North America"),
        ("TX1011", "E107", "USB-C Multiport Docking Hub", 1, 45.00, 909, "2024-02-11 10:00:00", "North America"),
        ("TX1012", "E109", "4K Ultra-HD Webcam", 1, 69.99, 910, "2024-02-12 14:20:00", "Europe"),
        ("TX1012", "E110", "Adjustable Webcam Tripod", 1, 15.99, 910, "2024-02-12 14:20:00", "Europe"),
        # Ergonomic Workstation Bundle: Mouse + Cooling Pad + Hub
        ("TX1013", "E101", "Wireless Ergonomic Mouse", 1, 24.99, 911, "2024-02-13 16:45:00", "North America"),
        ("TX1013", "E112", "Laptop Cooling Pad", 1, 32.00, 911, "2024-02-13 16:45:00", "North America"),
        ("TX1013", "E107", "USB-C Multiport Docking Hub", 1, 45.00, 911, "2024-02-13 16:45:00", "North America"),
        # Remote Presenter: Webcam + Headphones + Remote
        ("TX1014", "E109", "4K Ultra-HD Webcam", 1, 69.99, 912, "2024-02-14 09:30:00", "Asia"),
        ("TX1014", "E104", "Noise Cancelling Headphones", 1, 129.99, 912, "2024-02-14 09:30:00", "Asia"),
        ("TX1014", "E111", "Bluetooth Presentation Remote", 1, 29.99, 912, "2024-02-14 09:30:00", "Asia"),
        ("TX1015", "E107", "USB-C Multiport Docking Hub", 1, 45.00, 913, "2024-02-15 11:15:00", "Europe"),
        ("TX1015", "E108", "Braided 100W USB-C Cable", 2, 12.50, 913, "2024-02-15 11:15:00", "Europe"),
        ("TX1016", "E101", "Wireless Ergonomic Mouse", 1, 24.99, 903, "2024-02-16 13:00:00", "North America"),
        ("TX1016", "E102", "Mechanical Gaming Keyboard", 1, 79.99, 903, "2024-02-16 13:00:00", "North America"),
        ("TX1016", "E103", "RGB Gaming Mousepad", 1, 14.99, 903, "2024-02-16 13:00:00", "North America"),
        ("TX1017", "E104", "Noise Cancelling Headphones", 1, 129.99, 914, "2024-02-17 15:10:00", "Europe"),
        ("TX1017", "E105", "Headphone Desktop Stand", 1, 19.99, 914, "2024-02-17 15:10:00", "Europe"),
        ("TX1017", "E106", "Audio Jack Adapter Cable", 1, 8.99, 914, "2024-02-17 15:10:00", "Europe"),
        ("TX1018", "E109", "4K Ultra-HD Webcam", 1, 69.99, 915, "2024-02-18 10:45:00", "North America"),
        ("TX1018", "E110", "Adjustable Webcam Tripod", 1, 15.99, 915, "2024-02-18 10:45:00", "North America"),
    ]
    df_elec = pd.DataFrame(
        electronics_data,
        columns=["Transaction_ID", "Item_Code", "Item_Name", "Quantity", "Price", "User_ID", "Date", "Region"],
    )

    # 2. Grocery & Supermarket Dataset
    grocery_data = [
        # Breakfast Bundle: Milk + Eggs + Bread + Butter
        ("INV2001", "G101", "Whole Milk 1 Gallon", 1, 3.89, 501, "2024-02-01 08:30:00", "Store Central"),
        ("INV2001", "G102", "Farm Fresh Eggs 12-Pack", 1, 4.29, 501, "2024-02-01 08:30:00", "Store Central"),
        ("INV2001", "G103", "Sourdough Artisanal Bread", 1, 4.50, 501, "2024-02-01 08:30:00", "Store Central"),
        ("INV2001", "G104", "Salted Creamery Butter", 1, 3.99, 501, "2024-02-01 08:30:00", "Store Central"),
        # Italian Pasta Dinner: Pasta + Sauce + Parmesan + Olive Oil
        ("INV2002", "G105", "Italian Spaghetti Pasta 500g", 2, 1.99, 502, "2024-02-01 17:15:00", "Store West"),
        ("INV2002", "G106", "Traditional Marinara Sauce", 2, 3.49, 502, "2024-02-01 17:15:00", "Store West"),
        ("INV2002", "G107", "Grated Parmesan Cheese", 1, 5.29, 502, "2024-02-01 17:15:00", "Store West"),
        ("INV2002", "G108", "Extra Virgin Olive Oil 750ml", 1, 11.99, 502, "2024-02-01 17:15:00", "Store West"),
        # Healthy Morning Snack: Bananas + Granola + Yogurt + Coffee
        ("INV2003", "G109", "Organic Bananas Bunch", 1, 1.89, 503, "2024-02-02 09:00:00", "Store Central"),
        ("INV2003", "G110", "Crunchy Granola Cereal", 1, 4.99, 503, "2024-02-02 09:00:00", "Store Central"),
        ("INV2003", "G111", "Greek Yogurt Vanilla 32oz", 1, 5.49, 503, "2024-02-02 09:00:00", "Store Central"),
        ("INV2003", "G112", "Ground Dark Roast Coffee 12oz", 1, 8.99, 503, "2024-02-02 09:00:00", "Store Central"),
        ("INV2004", "G101", "Whole Milk 1 Gallon", 2, 3.89, 504, "2024-02-02 12:10:00", "Store North"),
        ("INV2004", "G102", "Farm Fresh Eggs 12-Pack", 1, 4.29, 504, "2024-02-02 12:10:00", "Store North"),
        ("INV2004", "G103", "Sourdough Artisanal Bread", 1, 4.50, 504, "2024-02-02 12:10:00", "Store North"),
        ("INV2005", "G105", "Italian Spaghetti Pasta 500g", 3, 1.99, 505, "2024-02-03 18:40:00", "Store Central"),
        ("INV2005", "G106", "Traditional Marinara Sauce", 2, 3.49, 505, "2024-02-03 18:40:00", "Store Central"),
        ("INV2005", "G107", "Grated Parmesan Cheese", 1, 5.29, 505, "2024-02-03 18:40:00", "Store Central"),
        ("INV2006", "G109", "Organic Bananas Bunch", 2, 1.89, 506, "2024-02-04 10:25:00", "Store West"),
        ("INV2006", "G111", "Greek Yogurt Vanilla 32oz", 1, 5.49, 506, "2024-02-04 10:25:00", "Store West"),
        ("INV2006", "G112", "Ground Dark Roast Coffee 12oz", 1, 8.99, 506, "2024-02-04 10:25:00", "Store West"),
        ("INV2007", "G101", "Whole Milk 1 Gallon", 1, 3.89, 501, "2024-02-05 08:15:00", "Store Central"),
        ("INV2007", "G103", "Sourdough Artisanal Bread", 1, 4.50, 501, "2024-02-05 08:15:00", "Store Central"),
        ("INV2007", "G104", "Salted Creamery Butter", 1, 3.99, 501, "2024-02-05 08:15:00", "Store Central"),
        ("INV2008", "G105", "Italian Spaghetti Pasta 500g", 1, 1.99, 507, "2024-02-06 16:50:00", "Store North"),
        ("INV2008", "G106", "Traditional Marinara Sauce", 1, 3.49, 507, "2024-02-06 16:50:00", "Store North"),
        ("INV2008", "G108", "Extra Virgin Olive Oil 750ml", 1, 11.99, 507, "2024-02-06 16:50:00", "Store North"),
        ("INV2009", "G101", "Whole Milk 1 Gallon", 1, 3.89, 508, "2024-02-07 09:50:00", "Store Central"),
        ("INV2009", "G102", "Farm Fresh Eggs 12-Pack", 2, 4.29, 508, "2024-02-07 09:50:00", "Store Central"),
        ("INV2009", "G104", "Salted Creamery Butter", 1, 3.99, 508, "2024-02-07 09:50:00", "Store Central"),
        ("INV2010", "G109", "Organic Bananas Bunch", 1, 1.89, 509, "2024-02-08 11:20:00", "Store West"),
        ("INV2010", "G110", "Crunchy Granola Cereal", 1, 4.99, 509, "2024-02-08 11:20:00", "Store West"),
        ("INV2010", "G111", "Greek Yogurt Vanilla 32oz", 2, 5.49, 509, "2024-02-08 11:20:00", "Store West"),
        ("INV2011", "G105", "Italian Spaghetti Pasta 500g", 2, 1.99, 510, "2024-02-09 19:10:00", "Store Central"),
        ("INV2011", "G106", "Traditional Marinara Sauce", 1, 3.49, 510, "2024-02-09 19:10:00", "Store Central"),
        ("INV2011", "G107", "Grated Parmesan Cheese", 1, 5.29, 510, "2024-02-09 19:10:00", "Store Central"),
        ("INV2011", "G108", "Extra Virgin Olive Oil 750ml", 1, 11.99, 510, "2024-02-09 19:10:00", "Store Central"),
        ("INV2012", "G101", "Whole Milk 1 Gallon", 1, 3.89, 511, "2024-02-10 14:00:00", "Store North"),
        ("INV2012", "G102", "Farm Fresh Eggs 12-Pack", 1, 4.29, 511, "2024-02-10 14:00:00", "Store North"),
        ("INV2012", "G103", "Sourdough Artisanal Bread", 1, 4.50, 511, "2024-02-10 14:00:00", "Store North"),
    ]
    df_groc = pd.DataFrame(
        grocery_data,
        columns=["Invoice_No", "SKU", "Product_Name", "Qty", "Unit_Price", "Customer_ID", "Order_Date", "Market"],
    )

    # 3. Fashion & Apparel Dataset
    fashion_data = [
        # Formal Business: Blazer + Shirt + Tie + Belt
        ("ORD3001", "F104", "Tailored Wool Navy Blazer", 1, 149.00, 701, "2024-02-01 11:00:00", "United Kingdom"),
        ("ORD3001", "F105", "Classic Oxford Button-Down Shirt", 2, 49.00, 701, "2024-02-01 11:00:00", "United Kingdom"),
        ("ORD3001", "F106", "Silk Patterned Necktie", 1, 24.00, 701, "2024-02-01 11:00:00", "United Kingdom"),
        ("ORD3001", "F102", "Genuine Leather Dress Belt", 1, 29.50, 701, "2024-02-01 11:00:00", "United Kingdom"),
        # Weekend Casual: Jeans + T-Shirt + Sneakers + Socks
        ("ORD3002", "F101", "Slim-Fit Stretch Denim Jeans", 1, 59.00, 702, "2024-02-02 14:30:00", "United States"),
        ("ORD3002", "F103", "Classic Crewneck White T-Shirt", 2, 19.00, 702, "2024-02-02 14:30:00", "United States"),
        ("ORD3002", "F107", "Low-Top Leather Casual Sneakers", 1, 85.00, 702, "2024-02-02 14:30:00", "United States"),
        ("ORD3002", "F108", "Cushioned Cotton Ankle Socks 3-Pack", 1, 12.00, 702, "2024-02-02 14:30:00", "United States"),
        # Smart Casual: Jeans + Shirt + Belt + Sneakers
        ("ORD3003", "F101", "Slim-Fit Stretch Denim Jeans", 1, 59.00, 703, "2024-02-03 16:00:00", "Germany"),
        ("ORD3003", "F105", "Classic Oxford Button-Down Shirt", 1, 49.00, 703, "2024-02-03 16:00:00", "Germany"),
        ("ORD3003", "F102", "Genuine Leather Dress Belt", 1, 29.50, 703, "2024-02-03 16:00:00", "Germany"),
        ("ORD3003", "F107", "Low-Top Leather Casual Sneakers", 1, 85.00, 703, "2024-02-03 16:00:00", "Germany"),
        # Summer Casual: T-Shirt + Sunglasses + Tote Bag + Jeans
        ("ORD3004", "F103", "Classic Crewneck White T-Shirt", 2, 19.00, 704, "2024-02-04 12:45:00", "France"),
        ("ORD3004", "F109", "Polarized Aviator Sunglasses", 1, 35.00, 704, "2024-02-04 12:45:00", "France"),
        ("ORD3004", "F110", "Canvas Minimalist Tote Bag", 1, 22.00, 704, "2024-02-04 12:45:00", "France"),
        ("ORD3004", "F101", "Slim-Fit Stretch Denim Jeans", 1, 59.00, 704, "2024-02-04 12:45:00", "France"),
        ("ORD3005", "F104", "Tailored Wool Navy Blazer", 1, 149.00, 705, "2024-02-05 15:20:00", "United Kingdom"),
        ("ORD3005", "F105", "Classic Oxford Button-Down Shirt", 1, 49.00, 705, "2024-02-05 15:20:00", "United Kingdom"),
        ("ORD3005", "F106", "Silk Patterned Necktie", 1, 24.00, 705, "2024-02-05 15:20:00", "United Kingdom"),
        ("ORD3006", "F101", "Slim-Fit Stretch Denim Jeans", 1, 59.00, 706, "2024-02-06 17:10:00", "United States"),
        ("ORD3006", "F103", "Classic Crewneck White T-Shirt", 3, 19.00, 706, "2024-02-06 17:10:00", "United States"),
        ("ORD3006", "F107", "Low-Top Leather Casual Sneakers", 1, 85.00, 706, "2024-02-06 17:10:00", "United States"),
        ("ORD3007", "F101", "Slim-Fit Stretch Denim Jeans", 1, 59.00, 701, "2024-02-07 10:15:00", "United Kingdom"),
        ("ORD3007", "F102", "Genuine Leather Dress Belt", 1, 29.50, 701, "2024-02-07 10:15:00", "United Kingdom"),
        ("ORD3007", "F105", "Classic Oxford Button-Down Shirt", 1, 49.00, 701, "2024-02-07 10:15:00", "United Kingdom"),
        ("ORD3008", "F103", "Classic Crewneck White T-Shirt", 1, 19.00, 707, "2024-02-08 13:50:00", "Germany"),
        ("ORD3008", "F109", "Polarized Aviator Sunglasses", 1, 35.00, 707, "2024-02-08 13:50:00", "Germany"),
        ("ORD3008", "F110", "Canvas Minimalist Tote Bag", 1, 22.00, 707, "2024-02-08 13:50:00", "Germany"),
        ("ORD3009", "F104", "Tailored Wool Navy Blazer", 1, 149.00, 708, "2024-02-09 16:30:00", "United States"),
        ("ORD3009", "F105", "Classic Oxford Button-Down Shirt", 2, 49.00, 708, "2024-02-09 16:30:00", "United States"),
        ("ORD3009", "F102", "Genuine Leather Dress Belt", 1, 29.50, 708, "2024-02-09 16:30:00", "United States"),
        ("ORD3010", "F101", "Slim-Fit Stretch Denim Jeans", 1, 59.00, 709, "2024-02-10 11:40:00", "Canada"),
        ("ORD3010", "F107", "Low-Top Leather Casual Sneakers", 1, 85.00, 709, "2024-02-10 11:40:00", "Canada"),
        ("ORD3010", "F108", "Cushioned Cotton Ankle Socks 3-Pack", 2, 12.00, 709, "2024-02-10 11:40:00", "Canada"),
    ]
    df_fash = pd.DataFrame(
        fashion_data,
        columns=["Order_ID", "Product_Code", "Product_Title", "Quantity", "Price", "Shopper_ID", "Order_Date", "Country"],
    )

    # 4. Pharmacy & Wellness Dataset
    pharmacy_data = [
        # Daily Vitamin Stack: Multivitamin + Omega-3 + Vitamin D3
        ("REC4001", "W101", "Daily Multivitamin Complex 90ct", 1, 18.50, 301, "2024-02-01 09:30:00", "Downtown"),
        ("REC4001", "W102", "Wild Alaskan Omega-3 Fish Oil", 1, 22.00, 301, "2024-02-01 09:30:00", "Downtown"),
        ("REC4001", "W103", "Vitamin D3 + K2 Bone Support", 1, 15.00, 301, "2024-02-01 09:30:00", "Downtown"),
        # Fitness Workout Stack: Protein + Shaker + Multivitamin
        ("REC4002", "W104", "Whey Protein Powder Vanilla 2lb", 1, 34.99, 302, "2024-02-02 11:15:00", "Uptown"),
        ("REC4002", "W105", "BPA-Free Shaker Bottle 24oz", 1, 8.99, 302, "2024-02-02 11:15:00", "Uptown"),
        ("REC4002", "W101", "Daily Multivitamin Complex 90ct", 1, 18.50, 302, "2024-02-02 11:15:00", "Uptown"),
        # Skincare Routine: Cleanser + Moisturizer + Sunscreen
        ("REC4003", "W106", "Hydrating Facial Cleanser 200ml", 1, 14.50, 303, "2024-02-03 14:00:00", "Suburbs"),
        ("REC4003", "W107", "Daily Moisturizing Face Lotion SPF 30", 1, 18.00, 303, "2024-02-03 14:00:00", "Suburbs"),
        ("REC4003", "W108", "Broad Spectrum Sunscreen SPF 50", 1, 16.00, 303, "2024-02-03 14:00:00", "Suburbs"),
        # Sleep & Calm: Sleep Tea + Melatonin Gummies
        ("REC4004", "W109", "Soothing Lavender Herbal Sleep Tea", 2, 7.50, 304, "2024-02-04 18:20:00", "Downtown"),
        ("REC4004", "W110", "Melatonin 5mg Sleep Gummies", 1, 12.00, 304, "2024-02-04 18:20:00", "Downtown"),
        ("REC4005", "W101", "Daily Multivitamin Complex 90ct", 1, 18.50, 305, "2024-02-05 10:45:00", "Uptown"),
        ("REC4005", "W102", "Wild Alaskan Omega-3 Fish Oil", 1, 22.00, 305, "2024-02-05 10:45:00", "Uptown"),
        ("REC4006", "W106", "Hydrating Facial Cleanser 200ml", 1, 14.50, 306, "2024-02-06 15:30:00", "Downtown"),
        ("REC4006", "W107", "Daily Moisturizing Face Lotion SPF 30", 1, 18.00, 306, "2024-02-06 15:30:00", "Downtown"),
        ("REC4007", "W104", "Whey Protein Powder Vanilla 2lb", 2, 34.99, 307, "2024-02-07 12:10:00", "Suburbs"),
        ("REC4007", "W105", "BPA-Free Shaker Bottle 24oz", 1, 8.99, 307, "2024-02-07 12:10:00", "Suburbs"),
        ("REC4008", "W109", "Soothing Lavender Herbal Sleep Tea", 1, 7.50, 308, "2024-02-08 19:40:00", "Downtown"),
        ("REC4008", "W110", "Melatonin 5mg Sleep Gummies", 2, 12.00, 308, "2024-02-08 19:40:00", "Downtown"),
        ("REC4009", "W101", "Daily Multivitamin Complex 90ct", 1, 18.50, 301, "2024-02-09 11:00:00", "Downtown"),
        ("REC4009", "W103", "Vitamin D3 + K2 Bone Support", 1, 15.00, 301, "2024-02-09 11:00:00", "Downtown"),
        ("REC4010", "W106", "Hydrating Facial Cleanser 200ml", 1, 14.50, 309, "2024-02-10 16:15:00", "Uptown"),
        ("REC4010", "W108", "Broad Spectrum Sunscreen SPF 50", 1, 16.00, 309, "2024-02-10 16:15:00", "Uptown"),
    ]
    df_pharm = pd.DataFrame(
        pharmacy_data,
        columns=["Receipt_ID", "Item_ID", "Item_Name", "Quantity", "Price", "User_ID", "Date", "Region"],
    )

    # 5. Cafe & Bakery Dataset
    cafe_data = [
        # Coffee + Pastry
        ("BILL5001", "C102", "Oat Milk Cappuccino", 1, 4.75, 401, "2024-02-01 08:15:00", "Main Branch"),
        ("BILL5001", "C105", "Butter Croissant", 1, 3.75, 401, "2024-02-01 08:15:00", "Main Branch"),
        # Healthy Brunch
        ("BILL5002", "C103", "Iced Vanilla Latte", 1, 5.25, 402, "2024-02-01 10:30:00", "Westside"),
        ("BILL5002", "C108", "Artisan Avocado Toast", 1, 8.50, 402, "2024-02-01 10:30:00", "Westside"),
        # Afternoon Treat
        ("BILL5003", "C104", "Matcha Green Tea Latte", 1, 5.50, 403, "2024-02-02 15:00:00", "Main Branch"),
        ("BILL5003", "C106", "Almond Cream Croissant", 1, 4.50, 403, "2024-02-02 15:00:00", "Main Branch"),
        # Quick Morning Run
        ("BILL5004", "C101", "Double Espresso", 1, 3.50, 404, "2024-02-02 07:45:00", "Downtown"),
        ("BILL5004", "C107", "Blueberry Streusel Muffin", 1, 3.95, 404, "2024-02-02 07:45:00", "Downtown"),
        # Hearty Brunch
        ("BILL5005", "C110", "Cold Brew Coffee 16oz", 1, 4.50, 405, "2024-02-03 11:15:00", "Westside"),
        ("BILL5005", "C109", "Smoked Salmon Bagel", 1, 10.25, 405, "2024-02-03 11:15:00", "Westside"),
        ("BILL5005", "C105", "Butter Croissant", 1, 3.75, 405, "2024-02-03 11:15:00", "Westside"),
        ("BILL5006", "C102", "Oat Milk Cappuccino", 2, 4.75, 406, "2024-02-04 08:50:00", "Main Branch"),
        ("BILL5006", "C105", "Butter Croissant", 2, 3.75, 406, "2024-02-04 08:50:00", "Main Branch"),
        ("BILL5007", "C103", "Iced Vanilla Latte", 1, 5.25, 407, "2024-02-05 12:00:00", "Downtown"),
        ("BILL5007", "C108", "Artisan Avocado Toast", 1, 8.50, 407, "2024-02-05 12:00:00", "Downtown"),
        ("BILL5008", "C104", "Matcha Green Tea Latte", 1, 5.50, 408, "2024-02-06 14:40:00", "Main Branch"),
        ("BILL5008", "C106", "Almond Cream Croissant", 1, 4.50, 408, "2024-02-06 14:40:00", "Main Branch"),
        ("BILL5009", "C101", "Double Espresso", 2, 3.50, 409, "2024-02-07 08:00:00", "Downtown"),
        ("BILL5009", "C107", "Blueberry Streusel Muffin", 1, 3.95, 409, "2024-02-07 08:00:00", "Downtown"),
        ("BILL5010", "C110", "Cold Brew Coffee 16oz", 1, 4.50, 410, "2024-02-08 10:10:00", "Westside"),
        ("BILL5010", "C109", "Smoked Salmon Bagel", 1, 10.25, 410, "2024-02-08 10:10:00", "Westside"),
    ]
    df_cafe = pd.DataFrame(
        cafe_data,
        columns=["Bill_No", "SKU", "Description", "Quantity", "UnitPrice", "Customer_ID", "Date", "Country"],
    )

    # 6. Bookstore & Stationery Dataset
    book_data = [
        # Fiction Reader Bundle: Novel + Bookmark + Reading Light
        ("INV6001", "B101", "Hardcover Bestseller Fiction Novel", 1, 24.99, 601, "2024-02-01 12:15:00", "London"),
        ("INV6001", "B102", "Engraved Metal Bookmark", 1, 7.50, 601, "2024-02-01 12:15:00", "London"),
        ("INV6001", "B103", "Clip-On LED Book Reading Light", 1, 14.99, 601, "2024-02-01 12:15:00", "London"),
        # Bullet Journaling: Journal + Gel Pens + Highlighters + Sticky Notes
        ("INV6002", "B104", "Dotted Grid Hardcover Journal A5", 1, 16.50, 602, "2024-02-02 14:00:00", "Oxford"),
        ("INV6002", "B105", "Fine Point Gel Ink Pens 5-Pack", 1, 9.99, 602, "2024-02-02 14:00:00", "Oxford"),
        ("INV6002", "B107", "Dual-Tip Pastel Highlighters 6-Pack", 1, 8.99, 602, "2024-02-02 14:00:00", "Oxford"),
        ("INV6002", "B106", "Pastel Aesthetic Sticky Notes Set", 1, 6.25, 602, "2024-02-02 14:00:00", "Oxford"),
        # Study Desk Setup: Journal + Pens + Pen Holder
        ("INV6003", "B104", "Dotted Grid Hardcover Journal A5", 1, 16.50, 603, "2024-02-03 16:30:00", "Cambridge"),
        ("INV6003", "B105", "Fine Point Gel Ink Pens 5-Pack", 2, 9.99, 603, "2024-02-03 16:30:00", "Cambridge"),
        ("INV6003", "B108", "Ceramic Desk Pen Holder", 1, 12.00, 603, "2024-02-03 16:30:00", "Cambridge"),
        ("INV6004", "B101", "Hardcover Bestseller Fiction Novel", 1, 24.99, 604, "2024-02-04 11:20:00", "London"),
        ("INV6004", "B102", "Engraved Metal Bookmark", 2, 7.50, 604, "2024-02-04 11:20:00", "London"),
        ("INV6005", "B104", "Dotted Grid Hardcover Journal A5", 1, 16.50, 605, "2024-02-05 13:45:00", "Oxford"),
        ("INV6005", "B105", "Fine Point Gel Ink Pens 5-Pack", 1, 9.99, 605, "2024-02-05 13:45:00", "Oxford"),
        ("INV6005", "B107", "Dual-Tip Pastel Highlighters 6-Pack", 1, 8.99, 605, "2024-02-05 13:45:00", "Oxford"),
        ("INV6006", "B101", "Hardcover Bestseller Fiction Novel", 1, 24.99, 606, "2024-02-06 17:10:00", "London"),
        ("INV6006", "B103", "Clip-On LED Book Reading Light", 1, 14.99, 606, "2024-02-06 17:10:00", "London"),
        ("INV6007", "B104", "Dotted Grid Hardcover Journal A5", 2, 16.50, 607, "2024-02-07 10:30:00", "Cambridge"),
        ("INV6007", "B108", "Ceramic Desk Pen Holder", 1, 12.00, 607, "2024-02-07 10:30:00", "Cambridge"),
        ("INV6008", "B105", "Fine Point Gel Ink Pens 5-Pack", 1, 9.99, 608, "2024-02-08 15:50:00", "Oxford"),
        ("INV6008", "B106", "Pastel Aesthetic Sticky Notes Set", 2, 6.25, 608, "2024-02-08 15:50:00", "Oxford"),
        ("INV6008", "B107", "Dual-Tip Pastel Highlighters 6-Pack", 1, 8.99, 608, "2024-02-08 15:50:00", "Oxford"),
    ]
    df_book = pd.DataFrame(
        book_data,
        columns=["Invoice_Number", "Product_ID", "Product_Name", "Quantity", "Price", "Shopper_ID", "Date", "Country"],
    )

    dataset_dict = {
        "electronics_store.csv": df_elec,
        "grocery_supermarket.csv": df_groc,
        "fashion_apparel.csv": df_fash,
        "pharmacy_wellness.csv": df_pharm,
        "cafe_bakery.csv": df_cafe,
        "bookstore_stationery.csv": df_book,
    }

    # Target folders: root 'datasets/' and 'data/datasets/'
    root_datasets_dir = Path("datasets")
    data_datasets_dir = Path("data/datasets")

    root_datasets_dir.mkdir(parents=True, exist_ok=True)
    data_datasets_dir.mkdir(parents=True, exist_ok=True)

    for filename, df in dataset_dict.items():
        root_path = root_datasets_dir / filename
        data_path = data_datasets_dir / filename
        df.to_csv(root_path, index=False)
        df.to_csv(data_path, index=False)
        print(f"Generated {filename}: {len(df)} rows across {df.shape[1]} columns")

    # Remove obsolete data/sample folder if exists
    old_sample_dir = Path("data/sample")
    if old_sample_dir.exists():
        shutil.rmtree(old_sample_dir)
        print(f"Removed legacy folder '{old_sample_dir}'.")

if __name__ == "__main__":
    generate_datasets()
