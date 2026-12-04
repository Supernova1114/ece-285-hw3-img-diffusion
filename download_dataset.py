import os
import shutil
import zipfile
import argparse

DATASET = "rushilprajapati/data-final"


def load_token():
    if os.environ.get("KAGGLE_API_TOKEN"):
        return
    f = open(".env/kaggle_api")
    token = f.read().strip()
    f.close()
    os.environ["KAGGLE_API_TOKEN"] = token


def match_path(name, collection):
    # returns the path below the collection folder, or None if not in it
    parts = name.split("/")
    for i in range(len(parts) - 1):
        if parts[i].lower() == collection.lower():
            return "/".join(parts[i + 1:])
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=str, default="Histopathology")
    parser.add_argument("--out", type=str, default="data/histopathology")
    parser.add_argument("--zip_dir", type=str, default="data")
    parser.add_argument("--keep_zip", action="store_true")
    args = parser.parse_args()

    load_token()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    os.makedirs(args.zip_dir, exist_ok=True)
    zip_path = os.path.join(args.zip_dir, DATASET.split("/")[1] + ".zip")
    if not os.path.exists(zip_path):
        print("downloading", DATASET, "to", zip_path)
        api.dataset_download_files(DATASET, path=args.zip_dir, quiet=False, unzip=False)

    zf = zipfile.ZipFile(zip_path)
    names = []
    folders = set()
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        folders.add("/".join(name.split("/")[:-1]))
        rel = match_path(name, args.collection)
        if rel is not None:
            names.append((name, rel))
    print("found", len(names), "files in collection", args.collection)
    if len(names) == 0:
        print("available folders:")
        for f in sorted(folders):
            print("  ", f)
        zf.close()
        return

    os.makedirs(args.out, exist_ok=True)
    for i, (name, rel) in enumerate(names):
        dst = os.path.join(args.out, rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            src = zf.open(name)
            f = open(dst, "wb")
            shutil.copyfileobj(src, f)
            f.close()
            src.close()
        if (i + 1) % 1000 == 0:
            print(i + 1, "/", len(names))
    zf.close()

    if not args.keep_zip:
        os.remove(zip_path)
    print("done, extracted", len(names), "files to", args.out)


if __name__ == "__main__":
    main()
