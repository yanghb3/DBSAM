import argparse
import os

import numpy as np
import openslide
from PIL import Image
from skimage import transform
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects

from liver_predict import config as cfg


def build_tissue_mask(slide, mask_downsample, min_size, min_hole_size):
    mask_level = slide.get_best_level_for_downsample(mask_downsample)
    dims = slide.level_dimensions[mask_level]
    region = slide.read_region((0, 0), mask_level, dims).convert("RGB")
    img = np.array(region)
    gray = rgb2gray(img)
    try:
        thresh = threshold_otsu(gray)
    except ValueError:
        return np.zeros(gray.shape, dtype=bool), slide.level_downsamples[mask_level]
    mask = gray < thresh
    if min_size > 0:
        mask = remove_small_objects(mask, min_size=min_size)
    if min_hole_size > 0:
        mask = remove_small_holes(mask, area_threshold=min_hole_size)
    return mask, slide.level_downsamples[mask_level]


def tile_has_tissue(mask, mask_downsample, x, y, size, threshold):
    mx = int(x / mask_downsample)
    my = int(y / mask_downsample)
    msize = max(1, int(size / mask_downsample))
    mask_region = mask[my:my + msize, mx:mx + msize]
    if mask_region.size == 0:
        return False
    return np.mean(mask_region) >= threshold


def save_tile(region, output_dir, row, col):
    tile_filename = f"tile_{row}_{col}.png"
    tile_path = os.path.join(output_dir, tile_filename)
    region.save(tile_path)
    print(f"Saved tile to {tile_path}")


def save_tiles(
    slide_path,
    output_dir,
    tile_size,
    overlap,
    tissue_threshold,
    downsamples,
    mask_downsample,
    min_tissue_size,
    min_hole_size,
):
    slide = openslide.OpenSlide(slide_path)
    try:
        tissue_mask, mask_ds = build_tissue_mask(slide, mask_downsample, min_tissue_size, min_hole_size)
        level_dimensions = (slide.dimensions[0], slide.dimensions[1])
        step = (tile_size - overlap) * downsamples
        if step <= 0:
            raise ValueError("overlap must be smaller than tile_size")
        read_size = tile_size * downsamples
        for y in range(0, level_dimensions[1] - read_size + 1, step):
            for x in range(0, level_dimensions[0] - read_size + 1, step):
                if tile_has_tissue(tissue_mask, mask_ds, x, y, read_size, tissue_threshold):
                    region = slide.read_region((x, y), 0, (read_size, read_size))
                    region = np.array(region.convert("RGB"))
                    region = transform.resize(region, (tile_size, tile_size), preserve_range=True)
                    region = Image.fromarray(region.astype(np.uint8))
                    save_tile(region, output_dir, y // step, x // step)
    finally:
        slide.close()


def iter_slide_files(input_path, slide_extensions):
    return [name for name in os.listdir(input_path) if name.endswith(slide_extensions)]


def process_all_slides(input_path, output_path):
    os.makedirs(output_path, exist_ok=True)
    slide_files = iter_slide_files(input_path, cfg.SLIDE_EXTENSIONS)
    for index, file_name in enumerate(slide_files):
        output_dir = os.path.join(output_path, file_name.split(".")[0])
        os.makedirs(output_dir, exist_ok=True)
        slide_path = os.path.join(input_path, file_name)
        save_tiles(
            slide_path,
            output_dir,
            tile_size=cfg.TILE_SIZE,
            overlap=cfg.OVERLAP,
            tissue_threshold=cfg.TISSUE_THRESHOLD,
            downsamples=cfg.PATCH_DOWNSAMPLE,
            mask_downsample=cfg.MASK_DOWNSAMPLE,
            min_tissue_size=cfg.MIN_TISSUE_SIZE,
            min_hole_size=cfg.MIN_HOLE_SIZE,
        )
        print(f"Finished processing {file_name}, {index + 1} / {len(slide_files)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Segment WSI slides into tissue-aware tiles.")
    parser.add_argument("--input", default=cfg.INPUT_PATH, help="Input slide directory.")
    parser.add_argument("--output", default=cfg.OUTPUT_PATH, help="Output tile directory.")
    args = parser.parse_args(argv)
    process_all_slides(args.input, args.output)


if __name__ == "__main__":
    main()

