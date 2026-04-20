import requests
import numpy as np
import io
import base64

def encode_array(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr)
    return base64.b64encode(buf.getvalue()).decode()

# use some dummy noise for a 64x64x8 array
# Real bands order: B2, B3, B4, B8, NDVI, NDWI, NDBI, B11
arr_a = np.random.rand(64, 64, 8).astype(np.float32)

# Make arr_b slightly different
arr_b = arr_a + np.random.normal(0, 0.1, (64, 64, 8)).astype(np.float32)

b64_a = encode_array(arr_a)
b64_b = encode_array(arr_b)

categories = ['vegetation', 'deforestation', 'water', 'urban', 'landuse']

print("Sending mock 64x64 multi-spectral patches to AI service for each use-case...\n")

for cat in categories:
    payload = {
        "array_a": b64_a,
        "array_b": b64_b,
        "year_a": 2016,
        "year_b": 2024,
        "analysis_type": cat
    }
    
    resp = requests.post("http://localhost:8001/detect", json=payload)
    if resp.status_code == 200:
        data = resp.json()
        print(f"[{cat.upper()}]")
        print(f"  -> Threshold Used:  (Internal adaptive)")
        print(f"  -> Changed Area:    {data['changed_pct']:.2f}%")
        print(f"  -> Mean Certainty:  {data['mean_prob']:.4f}")
        print(f"  -> Mean {data['index_label']}:       {data['primary_index']:.4f}\n")
    else:
        print(f"Failed for {cat}: {resp.status_code} {resp.text}")
