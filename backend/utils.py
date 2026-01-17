import os

def save_uploaded_file(uploaded_file, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)

    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return path
