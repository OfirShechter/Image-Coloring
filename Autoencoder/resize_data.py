import os
from pathlib import Path
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

def _process_image(img_path, src_root, dst_root, image_size):
    """
    Crop the image at 'img_path' around its center, resize it to 'image_size'x'image_size', and save to the appropriate subdirectory of 'dst_root', maintaining directory structure.

    Args:
        img_path (str): Path to the source image.
        src_root (str): Root directory of source images.
        dst_root (str): Destination directory to save the processed image.
        image_size (int): Target size for the output image in each axis (width, height).
    """
    try:
        # Destination path (preserve relative structure)
        rel_path = img_path.relative_to(src_root)
        out_path = dst_root / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Open and auto-orient
        img = Image.open(img_path)
        img = ImageOps.exif_transpose(img)  # Correct orientation based on EXIF

        # Crop around center and resize
        img = ImageOps.fit(img, (image_size, image_size), Image.BILINEAR, centering=(0.5, 0.5))

        if img.mode != "RGB":
            img = img.convert("RGB")

        img.save(out_path, format="JPEG", quality=95)
    except Exception as e:
        pass

def copy_and_downsize_multithreaded(src_root, dst_root, image_size, extensions=(".jpg", ".jpeg")):
    """
    Copy images from 'src_root'  and its subdirectories to 'dst_root', cropped around the center and resized to 'image_size'x'image_size'.
    subdirectory structure is maintained

    Args:
        src_root (str): Source directory containing images.
        dst_root (str): Destination directory to save cropped and resized images.
        image_size (int): Target size for downsized images in each axis (width, height).
        extensions (tuple, optional): File extensions to process.
    """
    src_root = Path(src_root)
    dst_root = Path(dst_root)

    # Step 1: gather all file paths first
    files_to_process = [
        Path(dirpath) / fname
        for dirpath, _, filenames in os.walk(src_root)
        for fname in filenames
        if fname.lower().endswith(extensions)
    ]

    print(f"Found {len(files_to_process)} files to process.")

    # Step 2: multithreaded processing
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(_process_image, img_path, src_root, dst_root, image_size): img_path
            for img_path in files_to_process
        }

        for _ in tqdm(as_completed(futures), total=len(futures), desc="Processing images"):
            pass  # just update progress bar when a task finishes

if __name__ == "__main__":
    images_directory = r".\\data"
    for target_size in [64]:
        output_directory = images_directory + f"_{target_size}_px"
        copy_and_downsize_multithreaded(images_directory, output_directory, image_size=target_size)