import os

file_path = 'assets/iran_outline.geojson'

# بررسی وجود فایل
if not os.path.exists(file_path):
    print(f"File not found: {file_path}")
else:
    print(f"File found at: {file_path}")

import json
import matplotlib.pyplot as plt

# بارگذاری فایل GeoJSON
with open('assets/iran_outline.geojson', 'r', encoding='utf-8') as f:
    data = json.load(f)

# استخراج مختصات
coordinates = data["features"][0]["geometry"]["coordinates"][0]

# جداسازی طول‌ها و عرض‌ها
longitudes = [coord[0] for coord in coordinates]
latitudes = [coord[1] for coord in coordinates]

# رسم مرز ایران
plt.figure(figsize=(10, 10))
plt.plot(longitudes, latitudes, color='blue', linewidth=1)
plt.fill(longitudes, latitudes, color='lightblue', alpha=0.5)
plt.title('Iran Border (GeoJSON)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(True)
plt.show()
