import os
import time
import argparse
from multiprocessing import Pool
from PIL import Image
import torchvision.transforms as T

import config
from dataset import find_images

Image.MAX_IMAGE_PIXELS = None


def out_path(src, src_root, dst_root):
    rel = os.path.relpath(src, src_root)
    return os.path.join(dst_root, os.path.splitext(rel)[0] + ".png")


def resize_one(job):
    src, dst, size = job
    try:
        img = Image.open(src)
        img.draft("RGB", (size * 2, size * 2))
        img = img.convert("RGB")
        img = T.Resize(size, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(img)
        img = T.CenterCrop(size)(img)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        img.save(dst + ".tmp", format="PNG")
        os.replace(dst + ".tmp", dst)
        return True
    except Exception as e:
        print("skipping", src, e, flush=True)
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default=config.RAW_DIR)
    parser.add_argument("--dst", type=str, default=config.DATA_DIR)
    parser.add_argument("--size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    paths = find_images(args.src)
    jobs = []
    for p in paths:
        dst = out_path(p, args.src, args.dst)
        if not os.path.exists(dst):
            jobs.append((p, dst, args.size))
    print("found", len(paths), "images,", len(paths) - len(jobs), "already resized,", len(jobs), "to do", flush=True)

    start = time.time()
    done = 0
    pool = Pool(args.workers)
    for ok in pool.imap_unordered(resize_one, jobs, chunksize=16):
        done += 1
        if done % 500 == 0:
            rate = done / (time.time() - start)
            print(done, "/", len(jobs), "%.0f img/s" % rate, flush=True)
    pool.close()
    pool.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
