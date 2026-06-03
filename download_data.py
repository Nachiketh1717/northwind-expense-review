import os, urllib.request

policies = {
    "policy1.pdf": "1pkeALmqy33tyGfnImc4hKHFwoM-17vq6",
    "policy2.pdf": "1XY73vmHKdD02FBadGgWV8OcaMhs0o_Sj",
    "policy3.pdf": "13T9M9e_YVCZf2esw3sjAk8lW_2_EVO9-",
    "policy4.pdf": "1sYh0sVyxSXEhNMapCX3gBoApltboTNYM",
    "policy5.pdf": "1LQ54HAbgDkMDaNmByhYPKsS7YVEy4kYQ",
    "policy6.pdf": "1Pua4BLpkRGLTW7hW09G7tMlqpTmPNWPx",
    "policy7.pdf": "1IIHyTZI3vAl5EBXGRFQFCdItl-1s0cXK",
    "policy8.pdf": "14_6zu70_wGNA-XpZdI6buaPgAkCnyX2I",
}

os.makedirs("data/policies", exist_ok=True)

for filename, file_id in policies.items():
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    dest = f"data/policies/{filename}"
    print(f"Downloading {filename}...")
    urllib.request.urlretrieve(url, dest)
    size = os.path.getsize(dest)
    print(f"  ✓ {filename} ({size:,} bytes)")

print("\nDone! All policies downloaded.")
