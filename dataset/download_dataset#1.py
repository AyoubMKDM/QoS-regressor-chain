import urllib.request
import re
import os
import zipfile
import shutil

# The modern URL for the dataset 1 mirror
downloadlink = "https://zenodo.org/record/1133476/files/wsdream_dataset1.zip"
file_name = "wsdream_dataset1.zip"

try:
    # Get file metadata
    with urllib.request.urlopen(downloadlink) as response:
        meta = response.info()
        file_size = int(meta.get("Content-Length", 0))
        print(f"Downloading: {file_name} ({file_size} bytes)")

    # Download the file
    urllib.request.urlretrieve(downloadlink, file_name)

    print('Unzip data files...')
    with zipfile.ZipFile(file_name, 'r') as z:
        for name in z.namelist():
            filename = os.path.basename(name)
            # skip directories
            if not filename:
                continue
            
            print(f"  Extracted: {filename}")
            source = z.open(name)
            # In Python 3, use 'open' instead of 'file'
            target = open(filename, "wb")
            with source, target:
                shutil.copyfileobj(source, target)

    os.remove(file_name)
    print('==============================================')
    print('Downloading data done!\n')

except Exception as e:
    print(f"An error occurred: {e}")
    print("If the link is broken, please manually download from: https://zenodo.org/record/1133476")